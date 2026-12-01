import torch
from torchvision import datasets, transforms
from torchvision.transforms import v2
import matplotlib.pyplot as plt
from tqdm import tqdm
import wandb
import os
import sys
import yaml

from Models import define_network
from Utils import check_config
from Utils.Dataloaders import SurfaceMNIST_V2, ResizedMNIST

MODEL_WEIGHTS_PATH = os.environ.get("MODEL_WEIGHTS_PATH", ".")  # root dir containing ModelsWeights/
ROOT = os.path.dirname(os.path.abspath(__file__))
print("Root path: ", ROOT)

if len(sys.argv) < 2:
    print("Usage: python main_PPO_MNIST.py <Path to config file in root directory>")
    sys.exit(1)

SETUP_PATH = sys.argv[1]
MODEL_NAME = SETUP_PATH.split("/")[-1]

if MODEL_NAME.endswith(".yaml"):
    MODEL_NAME = MODEL_NAME[:-5]
else:
    SETUP_PATH += ".yaml"

if SETUP_PATH[0] == ".":
    SETUP_PATH = SETUP_PATH[1:]
SETUP_PATH = f"{ROOT}/{SETUP_PATH}"

print("Experiment name: ", MODEL_NAME)
print("Loading config file in: ", SETUP_PATH)

# Loading configuration file
with open(SETUP_PATH) as file:
    config = yaml.load(file, Loader=yaml.FullLoader)

if not os.path.exists(f'{MODEL_WEIGHTS_PATH}/ModelsWeights/{MODEL_NAME}'):
    os.makedirs(f'{MODEL_WEIGHTS_PATH}/ModelsWeights/{MODEL_NAME}')

if "seed" in config:
    torch.manual_seed(config["seed"])
else:
    torch.manual_seed(0)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

config["model"]["device"] = device
config = check_config(config)

model = define_network(config["model"])
if ("load_pretrained" in config) and config["load_pretrained"]["use"]:
    model.load_state_dict(torch.load(f"{MODEL_WEIGHTS_PATH}/ModelsWeights/{config['load_pretrained']['run_name']}/{config['load_pretrained']['run_name']}.pth"))

model.to(device)

transform = transforms.Compose([transforms.ToTensor(),
                                transforms.Normalize((0.1307,), (0.3081,))])


if config["dataset"]["surface_v2"]:
    train_dataset = SurfaceMNIST_V2(root=config["dataset"]["root"], name=config["dataset"]["name_data"], size=config["dataset"]["resize_image_size"], partition="train", transform=transform)
    val_dataset = SurfaceMNIST_V2(root=config["dataset"]["root"], name=config["dataset"]["name_data"], size=config["dataset"]["resize_image_size"], partition="val", transform=transform)
    testdataset = SurfaceMNIST_V2(root=config["dataset"]["root"], name=config["dataset"]["name_data"], size=config["dataset"]["resize_image_size"], partition="test", transform=transform)
elif config["dataset"]["resize"]:
        print("Loading ResizedMNIST dataset")
        train_dataset = ResizedMNIST(root=config["dataset"]["root"], size=config["dataset"]["resize_image_size"], partition="train", transform=transform)
        val_dataset = ResizedMNIST(root=config["dataset"]["root"], size=config["dataset"]["resize_image_size"], partition="val", transform=transform)
        testdataset = ResizedMNIST(root=config["dataset"]["root"], size=config["dataset"]["resize_image_size"], partition="test", transform=transform)
else:
    print("Loading MNIST dataset")
    dataset = datasets.MNIST(root=config["dataset"]["root"], train=True, download=True, transform=transform)
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [50000, 10000], generator=torch.Generator().manual_seed(42))
    testdataset = datasets.MNIST(root=config["dataset"]["root"], train=False, download=True, transform=transform)



trainloader = torch.utils.data.DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True)
valloader = torch.utils.data.DataLoader(val_dataset, batch_size=1000, shuffle=False)
testloader = torch.utils.data.DataLoader(testdataset, batch_size=1000, shuffle=False)

wandb.init(project='ScanPath-Attention-Classification-Pretrain', name=MODEL_NAME, config=config)
wandb.watch(model)

optimizer = torch.optim.AdamW(model.parameters(), lr=config["training"]["learning_rate"])
criterion = torch.nn.CrossEntropyLoss()

def distribution_entropy(outputs):
    # To increase the uncertainty of the model in the regions non posible to classify (Shannon entropy)
    outputs = torch.nn.functional.softmax(outputs, dim=1)
    uncertainty = torch.sum(-outputs * torch.log2(outputs), dim=1)
    return torch.mean(uncertainty)


lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=config["training"]["step_size_lr"], gamma=config["training"]["gamma_lr"])

classify_each_step = True if (("classify_each_step" in config) and config["classify_each_step"]) else False


def train_epoch(model, trainloader, optimizer, criterion, config, device, classify_each_step):
    model.train()
    train_loss, correct, total = 0, 0, 0
    for batch in tqdm(trainloader):
        if len(batch) == 2:
            img, label = batch[0].to(device), batch[1].to(device)
            coordinates = torch.zeros((img.size(0), 2)).to(device) + 14
            coordinates = coordinates.long()
        else:
            img, label, coordinates = batch[0].to(device), batch[1].to(device), batch[-1].to(device)

        optimizer.zero_grad()
        if config.get("random_fixations", False):
            pred = model.forward_classifier_pretrain(img, coordinates, random_fixations=True, classificationEachStep=classify_each_step)[1]
        else:
            pred = model.forward_classifier_pretrain(img, coordinates, correct_fixations=True, classificationEachStep=classify_each_step)[1] 
        if classify_each_step:
            y = pred[:, -1, :]
        else:
            y = pred
        
        correct += torch.sum(torch.argmax(y, dim=1) == label).item()
        total += label.size(0)

        if classify_each_step:
            label = label.repeat(pred.size(1))
            pred = pred.transpose(0, 1).contiguous().view(-1, pred.size(2))

        loss_CE = criterion(pred, label)
        loss_CE.backward()
        loss_CE = loss_CE.detach()

        if config["training"].get("lambda_entropy", 0) > 0:
            y_unc = model.forward_classifier_pretrain(img, coordinates, correct_fixations=False, classificationEachStep=False)[1]
            loss_unc = distribution_entropy(y_unc)
            (- loss_unc  * config["training"]["lambda_entropy"]).backward()
            loss_unc = loss_unc.detach()
        else:
            loss_unc = torch.tensor(0.0)

        optimizer.step()

        loss = loss_CE - loss_unc * config["training"]["lambda_entropy"]
        train_loss += loss.item()
        wandb.log({"Train Batch loss (CE)": loss_CE.item(), "Train Batch loss (Entropy)": loss_unc.item()})

    return train_loss / len(trainloader), correct / total


def eval_epoch(model, valloader, criterion, config, device):
    with torch.no_grad():
        model.eval()
        val_loss, correct, total = 0, 0, 0
        for batch in valloader:
            if len(batch) == 2:
                img, label = batch[0].to(device), batch[1].to(device)
                coordinates = torch.zeros((img.size(0), 2)).to(device) + 14
                coordinates = coordinates.long()
            else:
                img, label, coordinates = batch[0].to(device), batch[1].to(device), batch[-1].to(device)

            if config.get("random_fixations", False):
                y = model.forward_classifier_pretrain(img, coordinates, random_fixations=True, classificationEachStep=classify_each_step)[1]
            else:
                y = model.forward_classifier_pretrain(img, coordinates, correct_fixations=True, classificationEachStep=classify_each_step)[1] 

            correct += torch.sum(torch.argmax(y, dim=1) == label).item()
            total += label.size(0)
            loss_CE = criterion(y, label)

            if config["training"]["lambda_entropy"] > 0:
                y_unc = model.forward_classifier_pretrain(img, coordinates, correct_fixations=False)[1]
                loss_unc = distribution_entropy(y_unc)
            else:
                loss_unc = torch.tensor(0.0)

            loss = loss_CE - loss_unc
            val_loss += loss.item()

    return val_loss / len(valloader), correct / total

best_val_loss = float('inf')
counter = 0
for epoch in tqdm(range(config["training"]["num_epochs"])):
    train_loss, train_accuracy = train_epoch(model, trainloader, optimizer, criterion, config, device, classify_each_step)
    wandb.log({"Train loss": train_loss, "Train accuracy": train_accuracy})

    val_loss, val_accuracy = eval_epoch(model, valloader, criterion, config, device)
    wandb.log({"Val loss": val_loss, "Val accuracy": val_accuracy})
    lr_scheduler.step()

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        counter = 0
        torch.save(model.state_dict(), f"{MODEL_WEIGHTS_PATH}/ModelsWeights/{MODEL_NAME}/{MODEL_NAME}.pth")
    else:
        counter += 1

    if counter == config["training"]["patience"]:
        break

model.load_state_dict(torch.load(f"{MODEL_WEIGHTS_PATH}/ModelsWeights/{MODEL_NAME}/{MODEL_NAME}.pth"))
model.eval()
test_loss, test_accuracy = eval_epoch(model, testloader, criterion, config, device)

wandb.log({"Test loss": test_loss, "Test accuracy": test_accuracy})
wandb.finish()
