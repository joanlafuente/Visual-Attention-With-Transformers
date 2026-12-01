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
import random

from Models import define_network
from Utils.Dataloaders import SurfaceMNIST_V2
from Utils import check_config, load_config

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_WEIGHTS_PATH = os.environ.get("MODEL_WEIGHTS_PATH", ".")  # root dir containing ModelsWeights/
GET_USEFUL_INSTANCES = False

if len(sys.argv) < 2:
    print("Usage: python main_PPO_MNIST.py <config_file_name>")
    sys.exit(1)

if len(sys.argv) < 2:
    print("Usage: python main_PPO_MNIST.py <config_file_name>")
    sys.exit(1)

MODEL_NAME, SETUP_PATH, config = load_config(ROOT, sys.argv[1])


if not os.path.exists(f'{MODEL_WEIGHTS_PATH}/ModelsWeights/{MODEL_NAME}'):
    raise ValueError("Model is not trained")

if not os.path.exists(f'./Results/{MODEL_NAME}'):
    os.makedirs(f'./Results/{MODEL_NAME}')

if "seed" in config:
    torch.manual_seed(config["seed"])
else:
    torch.manual_seed(0)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

config["model"]["device"] = device
org_num_windows = config["model"]["num_windows"]
config["model"]["num_windows"] = 10  
config = check_config(config)
model = define_network(config["model"]).to(device)
model.load_state_dict(torch.load(f'{MODEL_WEIGHTS_PATH}/ModelsWeights/{MODEL_NAME}/{MODEL_NAME}.pth', map_location=device))



if config["dataset"]["name"] == "MNIST":
    if config["dataset"]["noise"]:
        transform = transforms.Compose([transforms.ToTensor(),
                                transforms.Normalize((0.1307,), (0.3081,)),
                                v2.GaussianNoise(mean=0, sigma=0.8, clip=True),
        ])
    else:
        transform = transforms.Compose([transforms.ToTensor(),
                                        transforms.Normalize((0.1307,), (0.3081,))])

    if config["dataset"]["surface_v2"] == True:
        train_dataset = SurfaceMNIST_V2(root=config["dataset"]["root"], name=config["dataset"]["name_data"], size=config["dataset"]["resize_image_size"], partition="train", transform=transform)
        val_dataset = SurfaceMNIST_V2(root=config["dataset"]["root"], name=config["dataset"]["name_data"], size=config["dataset"]["resize_image_size"], partition="val", transform=transform)
        testdataset = SurfaceMNIST_V2(root=config["dataset"]["root"], name=config["dataset"]["name_data"], size=config["dataset"]["resize_image_size"], partition="test", transform=transform)
    else:
        print("Loading MNIST dataset")
        dataset = datasets.MNIST(root=config["dataset"]["root"], train=True, download=True, transform=transform)
        train_dataset, val_dataset = torch.utils.data.random_split(dataset, [50000, 10000], generator=torch.Generator().manual_seed(42))
        testdataset = datasets.MNIST(root=config["dataset"]["root"], train=False, download=True, transform=transform)

    trainloader = torch.utils.data.DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True)
    valloader = torch.utils.data.DataLoader(val_dataset, batch_size=1000, shuffle=False)
    testloader = torch.utils.data.DataLoader(testdataset, batch_size=1000, shuffle=False)
else:
    raise NotImplementedError(f"Dataset '{config['dataset']['name']}' not implemented")



correct = {window: 0 for window in range(config["model"]["num_windows"])}
total = {window: 0 for window in range(config["model"]["num_windows"])}
idx = 0

list_errors = []
list_low_confidence_errors = []
list_high_confidence_errors = []

model.eval()
for batch in tqdm(testloader):
    torch.manual_seed(idx)
    random.seed(idx)
    if len(batch) == 2:
        img, labels = batch[0].to(device), batch[1]
        coordinates = torch.zeros((img.size(0), 2)).to(device) + 14
        coordinates = coordinates.long()
    else:
        img, labels, coordinates = batch[0].to(device), batch[1].to(device), batch[3].to(device)

    with torch.no_grad():
        # images = torch.rot90(images, 1, [2, 3])
        output = pred = model.forward_classifier_pretrain(img, coordinates, classificationEachStep=True, random_fixations=True)[1]# correct_fixations=True)[1]

    _, predicted = torch.max(output, 2)
    
    for i in range(predicted.size(1)):
        correct[i] += (predicted[:, i] == labels).sum().item()
        total[i] += labels.size(0)


    if GET_USEFUL_INSTANCES:
        idx_error = predicted[:, -1] != labels
        idx_low_confidence = output.max(1).values < 0.5
        idx_high_confidence = output.max(1).values >= 0.5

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
    plt.legend()
plt.savefig(f"./Results/{MODEL_NAME}/Accuracy_window_0_1.png")


plt.savefig(f"./Results/{MODEL_NAME}/Rewards_window.png")


with open(f"./Results/{MODEL_NAME}/Accuracy_per_window.txt", mode="w") as file:
    for window in correct.keys():
        file.write(f"Window {window+1}: {correct[window]/total[window]}\n")

    file.write(f"Total errors: {len(list_errors)}\n")
    file.write(f"Total instances: {len(testdataset)}\n")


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