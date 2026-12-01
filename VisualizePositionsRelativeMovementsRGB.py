import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torchvision.transforms import v2
import matplotlib.pyplot as plt
from matplotlib import cm
import numpy as np
import math
import os
import sys
import yaml
import random
import copy
from tqdm import tqdm


from Models import define_network
# from Utils.RewardFunctions import compute_rewards_A2C, compute_rewards_gaussian, compute_rewards_images
from Utils import check_config, load_dataset, load_config

MODEL_WEIGHTS_PATH = os.environ.get("MODEL_WEIGHTS_PATH", ".")  # root dir containing ModelsWeights/
LAST_EPOCH_AVAILABLE = False
TRAIN_DATA = False
NUM_SAMPLES = 5
SHOW_MARGIN = False
ROOT = os.path.dirname(os.path.abspath(__file__))
print("Root path: ", ROOT)

if len(sys.argv) < 2:
    print("Usage: python main_PPO_MNIST.py <config_file_name>")
    sys.exit(1)

MODEL_NAME, SETUP_PATH, config = load_config(ROOT, sys.argv[1])

if "seed" in config:
    torch.manual_seed(config["seed"])
else:
    torch.manual_seed(0)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

config["model"]["device"] = device
config = check_config(config)

if config["predict_stop"]:
    config["model"]["num_windows"] = 10

if "keep_track_first_correct_classification" in config["model"]:
    config["model"]["keep_track_first_correct_classification"] = False

model = define_network(config["model"])
if not LAST_EPOCH_AVAILABLE:
    model.load_state_dict(torch.load(f"{MODEL_WEIGHTS_PATH}/ModelsWeights/{MODEL_NAME}/{MODEL_NAME}.pth", map_location=device))
else:
    model.load_state_dict(torch.load(f"{MODEL_WEIGHTS_PATH}/ModelsWeights/{MODEL_NAME}/{MODEL_NAME}_last_epoch_available.pth", map_location=device))
model.to(device)
model.eval()

if "Setups" in SETUP_PATH:
    MODEL_NAME = SETUP_PATH.replace(f"{ROOT}/Setups/", "").replace(".yaml", "")
else:
    print("Saving results in general folder ./Results/")

if not os.path.exists(f'./Results/{MODEL_NAME}'):
    os.makedirs(f'./Results/{MODEL_NAME}')

if TRAIN_DATA:
    os.makedirs(f'./Results/{MODEL_NAME}/Train',  exist_ok=True)
else:
    os.makedirs(f'./Results/{MODEL_NAME}/Test', exist_ok=True)

(train_dataset, val_dataset, testdataset), (trainloader, valloader, testloader) = load_dataset(config)

if TRAIN_DATA:
    testdataset = train_dataset

NUM_WINDOWS = config["model"]["num_windows"] + 1 # The global window
IMAGE_SIZE = config["model"]["image_size"]


correct = 0
for i in tqdm(range(NUM_SAMPLES)):
    random_index = random.randint(0, len(testdataset))
    # print("Index: ", random_index)
    batch = testdataset[random_index]
    low_res_images = None
    if config["dataset"].get("puzzle", False):
        img, low_res_images, label = batch[0], batch[1], batch[4]+1
        low_res_images = low_res_images.unsqueeze(0).to(device)
    else:
        img, label = batch[0], batch[1]
    # coordinates = batch[3].unsqueeze(0).to(device)

    img = img.unsqueeze(0).to(device)
    global_min = img.min()
    global_max = img.max()

    with torch.no_grad():
        if low_res_images is None:
            model_pred = model(img, std=0, classificationEachStep=True, softmaxSampling=False)
        else:
            model_pred = model(img, low_res_images, std=0, classificationEachStep=True, softmaxSampling=False)
        
        y_pred, predictions, value, actions_done, locations_used = model_pred[0], model_pred[1], model_pred[2], model_pred[3], model_pred[4]
        
        # model_pred = model.forward_classifier_pretrain(img, coordinates, classificationEachStep=True, correct_fixations=True)
        # locations_used, y_pred = model_pred[0], model_pred[1]

    if config["predict_stop"]:
        info_stop = model_pred[-1]
        NUM_WINDOWS = info_stop["index_stop"].item()+1
        prediction = torch.argmax(y_pred[:, info_stop["index_stop"].item(), :], dim=1)
        arg_stop = info_stop["index_stop"].item()
    else:
        prediction = torch.argmax(y_pred[:, -1, :], dim=1)
        arg_stop = -1
    
    confidences = torch.softmax(y_pred, dim=2)
    # print("Confidences: ", confidences)
    # print("Predictions: ", y_pred)
    

    # if config["dataset"]["surface_v2"]:
    #     gaussians = batch[2].unsqueeze(0).to(device)
    #     rewards = compute_rewards_gaussian(prediction, label, gaussians, locations_used, relative_movement_model=True, config=config)
    # elif config["dataset"]["resize"]:
    #     rewards = compute_rewards_images(prediction, label, locations_used, img, config, prob_prediction=None)
    # else:
    #     rewards = compute_rewards_A2C(prediction, label, locations_used[:, 1:], overlap_penalty=config["overlap_penalty"]["use"], overlap_threshold=config["overlap_penalty"]["threshold"], relative_movement_model=True)
    # rewards = compute_rewards_A2C(torch.tensor([prediction]), label, locations_used, overlap_penalty=True, overlap_threshold=0.4)
    prediction = prediction.item()
    if prediction == label:
        correct += 1

    plt.figure(figsize=((16 / 5) *(NUM_WINDOWS+1), 6))
    plt.subplot(2, 1+NUM_WINDOWS, 1)


    img = img.permute(0, 2, 3, 1)  # Change from (B, C, H, W) to (B, H, W, C)

    plt.imshow(img.squeeze().cpu(), cmap='gray')
    plt.title("Input image")
    plt.axis('off')

    img_org = copy.deepcopy(img)

    if SHOW_MARGIN:
        img = nn.functional.pad(img, (model.margin, model.margin, model.margin, model.margin), mode='constant', value=torch.min(img))
    width_after_padding = img.size(3)
    height_after_padding = img.size(2)

    plt.subplot(2, 1+NUM_WINDOWS, NUM_WINDOWS+2)
    plt.text(0.3, 0.6, "True label: " + str(label), fontsize=12)
    plt.text(0.3, 0.45, "Prediction: " + str(y_pred[:, arg_stop, :].argmax().item()), fontsize=12, color='red' if prediction != label else 'green')
    plt.text(0.3, 0.3, "Softmax: " + str(round(confidences[:, arg_stop, :].max().item() * 100, 1)) + "%", fontsize=12)
    plt.axis('off')

    # print("Number of windows: ", NUM_WINDOWS)
    for i in range(NUM_WINDOWS):
        x, y = locations_used[0, i, :].detach().cpu().numpy()

        if not SHOW_MARGIN:
            x -= model.margin
            y -= model.margin

        plt.subplot(2, 1+NUM_WINDOWS, i + 2)
        if i == 0:
            # Show the low res image in the same shape as the original image
            low_res_images = torch.nn.functional.interpolate(low_res_images, size=(IMAGE_SIZE, IMAGE_SIZE), mode='nearest')
            plt.imshow(low_res_images.squeeze().cpu(), cmap='gray')
            plt.title("Low-res image (10x10)")
        else:
            plt.imshow(img.squeeze().cpu(), cmap='gray')
            plt.title("BB step " + str(i))

        plt.axis('off')
        # Plot the cental point
        plt.scatter(x, y, c='blue', s=10)
        if i != (NUM_WINDOWS - 1): # False: #
            tmp = actions_done[0, i, :].detach().cpu()
            angle, distance = tmp[0], tmp[1]
            distance = distance.numpy() * IMAGE_SIZE

            # print(f"Distance (Pixels): {distance}, Angle: {angle/np.pi*180}")

            plt.gca().add_patch(plt.arrow(x, y, distance * torch.cos(angle), distance * torch.sin(angle), width=0.1, head_width=2, head_length=1, fc='blue', ec='blue'))


            # print(f"Distance: {distance}, Angle: {angle}")
        if i != 0:
            plt.gca().add_patch(plt.Rectangle((x - model.glimpse_size // 2, y - model.glimpse_size // 2), model.glimpse_size, model.glimpse_size, fill=False, edgecolor='red', lw=2))

        if model.margin > 0 and SHOW_MARGIN:
            plt.gca().add_patch(plt.Rectangle((width_after_padding//2-IMAGE_SIZE // 2, height_after_padding//2 - IMAGE_SIZE // 2), IMAGE_SIZE, IMAGE_SIZE, fill=False, edgecolor='green', lw=2))


    img_seen = np.ones((IMAGE_SIZE, IMAGE_SIZE, 3)) * 0.1307 * 4 # to show color grey at the background
    for i in range(0, NUM_WINDOWS):
        if i != 0:
            x, y = locations_used[0, i, :].detach().cpu().numpy()
            # print(f"X: {x}, Y: {y}")    
            x -= model.margin
            y -= model.margin

            x_left = x - model.glimpse_size // 2
            x_right = x + model.glimpse_size // 2
            y_top = y - model.glimpse_size // 2
            y_bottom = y + model.glimpse_size // 2
            if (model.glimpse_size % 2) != 0:
                x_right += 1
                y_bottom += 1
            
            y_top = max(y_top, 0)
            y_bottom = min(y_bottom, IMAGE_SIZE) if y_bottom > 0 else 0
            x_left = max(x_left, 0)
            x_right = min(x_right, IMAGE_SIZE) if x_right > 0 else 0

            y_top = int(y_top)
            y_bottom = int(y_bottom)
            x_left = int(x_left)
            x_right = int(x_right)


            patch = img_org.squeeze().cpu().numpy()[y_top:y_bottom, x_left:x_right]

            img_seen[y_top:y_bottom, x_left:x_right] = patch

        plt.subplot(2, 1+NUM_WINDOWS, i + NUM_WINDOWS + 3)
        plt.imshow(img_seen, cmap='gray', vmin=global_min, vmax=global_max)
        plt.title("Seen regions step " + str(i + 1))

        stop_act_str = ""
        if config["predict_stop"] and not config["negative_distance_stop"]:
            stop_act = i >= info_stop["index_stop"].item()
            idx_act = 0 if stop_act else 1
            stop_prob = predictions["action_stop"][0, i, idx_act].item()
            stop_act = "Stop" if stop_act else "Continue"
            stop_act_str = "\nStop action: " + stop_act + f" ({stop_prob * 100:.1f}%)"
        elif config["predict_stop"] and config["negative_distance_stop"]:
            stop_act = i >= info_stop["index_stop"].item()
            idx_act = 0 if stop_act else 1
            stop_act = "Stop" if stop_act else "Continue"
            stop_act_str = "\nStop action: " + stop_act 

        prob = round(confidences[:, i, :].max().item() * 100, 1)
        if i != (NUM_WINDOWS - 1):
            plt.text(15, 63, "Prediction: " + str(y_pred[:, i, :].argmax().item()) + f" ({prob}%)" + "\nValue: " + str(round(value[:, i-1][0].item(), 3)) + stop_act_str, fontsize=12)
        else:
            plt.text(15, 59, "Prediction: " + str(y_pred[:, i, :].argmax().item()) + f" ({prob}%)" + stop_act_str, fontsize=12)
        plt.axis('off')

    plt.tight_layout()
    # Save the plot
    path2save = f"./Results/{MODEL_NAME}/Train" if TRAIN_DATA else f"./Results/{MODEL_NAME}/Test"
    if config["predict_stop"]:
        plt.savefig(f"{path2save}/Example_{random_index}_stop.png")
    elif not SHOW_MARGIN:
        plt.savefig(f"{path2save}/Example_{random_index}.png")
    else:
        plt.savefig(f"{path2save}/Example{random_index}_margin.png")
    plt.close()
    plt.clf()

print(f"Accuracy: {correct / NUM_SAMPLES}")
