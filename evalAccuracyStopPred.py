import torch
from torchvision import datasets, transforms
from torchvision.transforms import v2
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import numpy as np
import wandb
import os
import sys
import yaml

from Models import define_network
from Utils import check_config, load_dataset, load_config
from Utils.Dataloaders import ResizedMNIST, NoiseMNIST, SurfaceMNIST_V2

GET_USEFUL_INSTANCES = True
MODEL_WEIGHTS_PATH = os.environ.get("MODEL_WEIGHTS_PATH", ".")  # root dir containing ModelsWeights/
LAST_WEIGHTS_AVAILABLE = True
ROOT = os.path.dirname(os.path.abspath(__file__))
print("Root path: ", ROOT)

MODEL_NAME = sys.argv[1]
SETUP_PATH = MODEL_NAME

if "/" in MODEL_NAME:
    MODEL_NAME = MODEL_NAME.split("/")[-1]
if MODEL_NAME.endswith(".yaml"):
    MODEL_NAME = MODEL_NAME[:-5]

print("Loading config file: ", MODEL_NAME)

# Loading configuration file
if "Setups" in SETUP_PATH:
    ROOT = os.path.dirname(os.path.abspath(__file__))
    SETUP_PATH = SETUP_PATH.replace("./", "")
    SETUP_PATH = f"{ROOT}/{SETUP_PATH}"
    if not SETUP_PATH.endswith(".yaml"):
        SETUP_PATH = f"{SETUP_PATH}.yaml"
    with open(SETUP_PATH) as file:
        config = yaml.load(file, Loader=yaml.FullLoader)
else:
    with open(f'./Setups/{MODEL_NAME}.yaml') as file:
        config = yaml.load(file, Loader=yaml.FullLoader)

if not os.path.exists(f'{MODEL_WEIGHTS_PATH}/ModelsWeights/{MODEL_NAME}'):
    raise ValueError("Model is not trained")

if "seed" in config:
    torch.manual_seed(config["seed"])
else:
    torch.manual_seed(0)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

config["model"]["device"] = device
config = check_config(config)
org_num_windows = config["model"]["num_windows"]
config["model"]["num_windows"] = 10
model = define_network(config["model"]).to(device)
if not LAST_WEIGHTS_AVAILABLE:
    model.load_state_dict(torch.load(f'{MODEL_WEIGHTS_PATH}/ModelsWeights/{MODEL_NAME}/{MODEL_NAME}.pth', map_location=device))
else:
    model.load_state_dict(torch.load(f"{MODEL_WEIGHTS_PATH}/ModelsWeights/{MODEL_NAME}/{MODEL_NAME}_last_epoch_available.pth", map_location=device))

if "Setups" in SETUP_PATH:
    MODEL_NAME = SETUP_PATH.replace(f"{ROOT}/Setups/", "").replace(".yaml", "")
else:
    print("Saving results in general folder ./Results/")

if not os.path.exists(f'./Results/{MODEL_NAME}'):
    os.makedirs(f'./Results/{MODEL_NAME}')

correct = {window: 0 for window in range(config["model"]["num_windows"])}
total = {window: 0 for window in range(config["model"]["num_windows"])}
correct["index_stop"] = 0
total["index_stop"] = 0
idx = 0

list_errors = []
list_low_confidence_errors = []
list_high_confidence_errors = []
list_idx_stop = []


if config["dataset"]["name"] == "MNIST":
    if config["dataset"]["noise"]:
        transform = transforms.Compose([transforms.ToTensor(),
                                transforms.Normalize((0.1307,), (0.3081,)),
                                v2.GaussianNoise(mean=0, sigma=0.8, clip=True),
        ])
    else:
        transform = transforms.Compose([transforms.ToTensor(),
                                        transforms.Normalize((0.1307,), (0.3081,))])

    if (not config["dataset"]["resize"]) and (not config["dataset"]["noise"]) and (not config["dataset"]["surface"]) and (not config["dataset"]["surface_v2"]):
        print("Using original MNIST dataset")
        dataset = datasets.MNIST(root=config["dataset"]["root"], train=True, download=True, transform=transform)

        train_dataset, val_dataset = torch.utils.data.random_split(dataset, [50000, 10000], generator=torch.Generator().manual_seed(42))
        testdataset = datasets.MNIST(root=config["dataset"]["root"], train=False, download=True, transform=transform)

    elif config["dataset"]["noise"]:
        print("Using MNIST dataset with noise")
        dataset = datasets.MNIST(root=config["dataset"]["root"], train=True, download=True, transform=transform)
        train_dataset, _ = torch.utils.data.random_split(dataset, [50000, 10000], generator=torch.Generator().manual_seed(42))
        val_dataset = NoiseMNIST(root=config["dataset"]["root"], partition="val")
        testdataset = NoiseMNIST(root=config["dataset"]["root"], partition="test")
 
    elif config["dataset"]["surface"]:
        print("Using MNIST dataset with surface")
        train_dataset = SurfaceMNIST(root=config["dataset"]["root"], name=config["dataset"]["name_data"], size=config["dataset"]["resize_image_size"], partition="train", transform=transform)
        val_dataset = SurfaceMNIST(root=config["dataset"]["root"], name=config["dataset"]["name_data"], size=config["dataset"]["resize_image_size"], partition="val", transform=transform)
        testdataset = SurfaceMNIST(root=config["dataset"]["root"], name=config["dataset"]["name_data"], size=config["dataset"]["resize_image_size"], partition="test", transform=transform)
    
    elif config["dataset"]["surface_v2"]:
        print("Using SurfaceMNIST V2 dataset")
        train_dataset = SurfaceMNIST_V2(root=config["dataset"]["root"], name=config["dataset"]["name_data"], size=config["dataset"]["resize_image_size"], partition="train", transform=transform)
        val_dataset = SurfaceMNIST_V2(root=config["dataset"]["root"], name=config["dataset"]["name_data"], size=config["dataset"]["resize_image_size"], partition="val", transform=transform)
        testdataset = SurfaceMNIST_V2(root=config["dataset"]["root"], name=config["dataset"]["name_data"], size=config["dataset"]["resize_image_size"], partition="test", transform=transform)

    else:
        print("Using MNIST dataset with resized images")
        train_dataset = ResizedMNIST(root=config["dataset"]["root"], size=config["dataset"]["resize_image_size"], partition="train", transform=transform)
        val_dataset = ResizedMNIST(root=config["dataset"]["root"], size=config["dataset"]["resize_image_size"], partition="val", transform=transform)
        testdataset = ResizedMNIST(root=config["dataset"]["root"], size=config["dataset"]["resize_image_size"], partition="test", transform=transform)

    trainloader = torch.utils.data.DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True)
    valloader = torch.utils.data.DataLoader(val_dataset, batch_size=1000, shuffle=False)
    testloader = torch.utils.data.DataLoader(testdataset, batch_size=1000, shuffle=False)
else:
    raise NotImplementedError(f"Dataset '{config['dataset']['name']}' not implemented")



model.eval()
for batch in tqdm(testloader):
    torch.manual_seed(idx)
    images, labels = batch[0], batch[1]
    images = images.to(device)
    labels = labels.to(device)

    with torch.no_grad():
        # images = torch.rot90(images, 1, [2, 3])
        output = model(images, std=0.0, classificationEachStep=True, softmaxSampling=False)

    idx_stop = output[-1]["index_stop"].tolist()
    list_idx_stop += idx_stop
    output = output[0]

    _, predicted = torch.max(output, 2)


    for window in range(config["model"]["num_windows"]):
        total[window] += labels.size(0)
        correct[window] += (predicted[:, window] == labels).sum().item()

    correct["index_stop"] += (predicted[torch.arange(labels.size(0)), idx_stop] == labels).sum().item()
    total["index_stop"] += labels.size(0)
    
    if GET_USEFUL_INSTANCES:
        idx_error = predicted[:, -1] != labels
        idx_low_confidence = output[:, -1].max(1).values < 0.5
        idx_high_confidence = output[:, -1].max(1).values >= 0.5

        idx_error_low_confidence = idx_error & idx_low_confidence
        idx_error_high_confidence = idx_error & idx_high_confidence

        for i in range(labels.size(0)):
            if idx_error[i]:
                list_errors.append(idx+i)
            if idx_error_low_confidence[i]:
                list_low_confidence_errors.append(idx+i)
            if idx_error_high_confidence[i]:
                list_high_confidence_errors.append(idx+i)

        idx += labels.size(0)


mean_idx_stop = np.mean(list_idx_stop)+1

idx_stop_acc = correct["index_stop"] / total["index_stop"]
print(f"Accuracy for index stop: {idx_stop_acc}")

correct.pop("index_stop")
total.pop("index_stop")

sns.set(style="whitegrid")
plt.figure(figsize=(6, 5))
sns.lineplot(x=np.array(list(correct.keys()))+1, y=[correct[window]/total[window] for window in correct.keys()], marker='o', linestyle='--', color='b')
plt.title("Accuracy for each fixation")
plt.xlabel("Fixation")
plt.ylabel("Accuracy")
plt.ylim(0.5, 1)
plt.xticks(np.array(list(correct.keys()))+1)
plt.yticks(np.arange(0.5, 1.01, 0.05))
plt.grid(True)
if org_num_windows != config["model"]["num_windows"]:
    # Add a vertical line to indicate the number of windows
    plt.axvline(x=org_num_windows, color='darkgreen', linestyle='--', label='Number of Fixations Used in Training')
plt.axvline(x=mean_idx_stop, color='red', linestyle='--', label='Mean Stop Index')
plt.legend()
plt.savefig(f"./Results/{MODEL_NAME}/Accuracy_window.png")

sns.set(style="whitegrid")
plt.figure(figsize=(6, 5))
sns.lineplot(x=np.array(list(correct.keys()))+1, y=[correct[window]/total[window] for window in correct.keys()], marker='o', linestyle='--', color='b')
plt.title("Accuracy for each fixation")
plt.xlabel("Fixation")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.xticks(np.array(list(correct.keys()))+1)
plt.yticks(np.arange(0, 1.01, 0.1))
plt.grid(True)
if org_num_windows != config["model"]["num_windows"]:
    # Add a vertical line to indicate the number of windows
    plt.axvline(x=org_num_windows, color='darkgreen', linestyle='--', label='Number of Fixations Used in Training')
plt.axvline(x=mean_idx_stop, color='red', linestyle='--', label='Mean Stop Index')
plt.legend()
plt.savefig(f"./Results/{MODEL_NAME}/Accuracy_window_0_1.png")




with open(f"./Results/{MODEL_NAME}/Accuracy_per_window.txt", mode="w") as file:
    for window in correct.keys():
        file.write(f"Window {window+1}: {correct[window]/total[window]}\n")

    file.write(f"Mean stop index: {mean_idx_stop}\n")
    file.write(f"Accuracy for index stop: {idx_stop_acc}\n")


if GET_USEFUL_INSTANCES:
    print("Saving useful instances")
    print("Total errors: ", len(list_errors))
    print("Total low confidence errors: ", len(list_low_confidence_errors))
    print("Total high confidence errors: ", len(list_high_confidence_errors))
    print("Total instances: ", len(testdataset))
    with open(f"./Results/{MODEL_NAME}/test_idx_errors.txt", mode="w") as file:
        for idx in list_errors:
            file.write(f"{idx}\n")
    
    with open(f"./Results/{MODEL_NAME}/test_idx_low_confidence_errors.txt", mode="w") as file:
        for idx in list_low_confidence_errors:
            file.write(f"{idx}\n")
        
    with open(f"./Results/{MODEL_NAME}/test_idx_high_confidence_errors.txt", mode="w") as file:
        for idx in list_high_confidence_errors:
            file.write(f"{idx}\n")