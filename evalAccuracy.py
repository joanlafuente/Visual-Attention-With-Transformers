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
from Utils import check_config, load_dataset
from Utils.RewardFunctions import compute_rewards_gaussian_v2, compute_rewards_images

GET_USEFUL_INSTANCES = True
MODEL_WEIGHTS_PATH = os.environ.get("MODEL_WEIGHTS_PATH", ".")  # root dir containing ModelsWeights/

if len(sys.argv) < 2:
    print("Usage: python main_PPO_MNIST.py <config_file_name>")
    sys.exit(1)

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
model.load_state_dict(torch.load(f'{MODEL_WEIGHTS_PATH}/ModelsWeights/{MODEL_NAME}/{MODEL_NAME}.pth', map_location=device))


if "Setups" in SETUP_PATH:
    MODEL_NAME = SETUP_PATH.replace(f"{ROOT}/Setups/", "").replace(".yaml", "")
else:
    print("Saving results in general folder ./Results/")

if not os.path.exists(f'./Results/{MODEL_NAME}'):
    os.makedirs(f'./Results/{MODEL_NAME}')


# Loading dataset
(train_dataset, val_dataset, testdataset), (trainloader, valloader, testloader) = load_dataset(config)


correct = {window: 0 for window in range(config["model"]["num_windows"])}
total = {window: 0 for window in range(config["model"]["num_windows"])}
rewards_stored = {window: 0 for window in range(config["model"]["num_windows"])}
total_rewards = 0
idx = 0

list_errors = []
list_low_confidence_errors = []
list_high_confidence_errors = []

model.eval()
for batch in tqdm(testloader):
    torch.manual_seed(idx)
    images, labels = batch[0], batch[1]
    images = images.to(device)
    labels = labels.to(device)

    if config["dataset"]["surface_v2"]:
        gaussians = batch[2]
    # images = torch.rot90(images, 1, [2, 3])

    with torch.no_grad():
        info_action_stop = None
        if config["training"]["mse"]["use"] and not config["predict_stop"]:
            y_pred, probs, state_values, actions, locations, pred_loc = model(images, std=0.0, classificationEachStep=True, softmaxSampling=False)
        elif config["training"]["mse"]["use"] and config["predict_stop"] and ("keep_track_first_correct_classification" in config["model"] and config["model"]["keep_track_first_correct_classification"]):
            y_pred, probs, state_values, actions, locations, pred_loc, info_action_stop = model(images, std=0.0, correct_predictions=labels, classificationEachStep=True, softmaxSampling=False)
        elif config["training"]["mse"]["use"] and config["predict_stop"]:
            y_pred, probs, state_values, actions, locations, pred_loc, info_action_stop = model(images, std=0.0, classificationEachStep=True, softmaxSampling=False)
        elif config["predict_stop"] and config["training"]["mse"]["use"]:
            y_pred, probs, state_values, actions, locations, pred_loc, info_action_stop = model(images, std=0.0, classificationEachStep=True, softmaxSampling=False)
        elif config["predict_stop"]:   
            y_pred, probs, state_values, actions, locations, info_action_stop = model(images, std=0.0, classificationEachStep=True, softmaxSampling=False)
        else:
            y_pred, probs, state_values, actions, locations = model(images, std=0.0, classificationEachStep=True, softmaxSampling=False)


    prob_pred = None
    if config["training"]["scaled_rewards"]:
        prob_pred = torch.nn.functional.softmax(y_pred[:, -1], dim=1)
        # Getting the probability of the correct class
        prob_pred = prob_pred[torch.arange(prob_pred.size(0)), labels]

    predictions_each_step = torch.argmax(y_pred, dim=2)

    if config["dataset"]["surface_v2"]:
            rewards, info_action_stop = compute_rewards_gaussian_v2(predictions_each_step[:, -1], labels, locations, gaussians, config, prob_prediction=prob_pred, info_action_stop=info_action_stop, actions=actions, probs=probs)
            # First Step reward do not correspond to any action
            rewards = rewards[:, 1:] # Obtaining the rewards for the actions performed
    elif config["dataset"]["resize"]:
            rewards = compute_rewards_images(predictions_each_step[:, -1], labels, locations, images, config, prob_prediction=prob_pred)
            rewards = rewards[:, 1:] # Obtaining the rewards for the actions performed
    else:
        raise NotImplementedError("Only implemented for Surface v2 and resize datasets (At the moment)")

    for window in range(config["model"]["num_windows"]):
        total[window] += labels.size(0)
        correct[window] += (predictions_each_step[:, window] == labels).sum().item()

        if window < config["model"]["num_windows"] - 1:
            rewards_stored[window] = rewards[:, window].mean().item()
    
    total_rewards += rewards.sum().item()
        
    if GET_USEFUL_INSTANCES:
        prob_pred = torch.nn.functional.softmax(y_pred[:, -1], dim=1)
        idx_error = predictions_each_step[:, -1] != labels
        idx_low_confidence = prob_pred.max() < 0.5
        idx_high_confidence = prob_pred.max() >= 0.5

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


sns.set(style="whitegrid")
plt.figure(figsize=(6, 5))
sns.lineplot(x=np.array(range(2, config["model"]["num_windows"]+1)), y=[rewards_stored[window]for window in range(config["model"]["num_windows"]-1)], marker='o', linestyle='--', color='b')
plt.title("Rewards for each fixation")
plt.xlabel("Fixation")
plt.ylabel("Mean Reward")
plt.xticks(range(2, config["model"]["num_windows"]+1))
plt.grid(True)
if org_num_windows != config["model"]["num_windows"]:
    # Add a vertical line to indicate the number of windows
    plt.axvline(x=org_num_windows, color='darkgreen', linestyle='--', label='Number of Fixations Used in Training')
    plt.legend()

plt.savefig(f"./Results/{MODEL_NAME}/Rewards_window.png")




with open(f"./Results/{MODEL_NAME}/Accuracy_per_window.txt", mode="w") as file:
    for window in correct.keys():
        file.write(f"Window {window+1}: {correct[window]/total[window]}\n")

    file.write(F"Total rewards: {total_rewards}\n")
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