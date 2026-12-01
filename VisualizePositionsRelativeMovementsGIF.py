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
import imageio
from PIL import Image
import io



from Models import define_network
# from Utils.RewardFunctions import compute_rewards_A2C, compute_rewards_gaussian, compute_rewards_images
from Utils import check_config, load_dataset, load_config

MODEL_WEIGHTS_PATH = os.environ.get("MODEL_WEIGHTS_PATH", ".")  # root dir containing ModelsWeights/
NUM_SAMPLES = 10
LAST_WEIGHTS_AVAILABLE = True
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
if not LAST_WEIGHTS_AVAILABLE:
    model.load_state_dict(torch.load(f"{MODEL_WEIGHTS_PATH}/ModelsWeights/{MODEL_NAME}/{MODEL_NAME}.pth", map_location=device))
else:
    model.load_state_dict(torch.load(f"{MODEL_WEIGHTS_PATH}/ModelsWeights/{MODEL_NAME}/{MODEL_NAME}_last_epoch_available.pth", map_location=device))
model.to(device)
model.eval()

if "Setups" in SETUP_PATH:
    MODEL_NAME = SETUP_PATH.replace(f"{ROOT}/Setups/", "").replace(".yaml", "")
else:
    print("Saving results in general folder ./Results/")

if not os.path.exists(f'./Results/{MODEL_NAME}/GIF'):
    os.makedirs(f'./Results/{MODEL_NAME}/GIF')

(train_dataset, val_dataset, testdataset), (trainloader, valloader, testloader) = load_dataset(config)

NUM_WINDOWS = config["model"]["num_windows"]
IMAGE_SIZE = config["model"]["image_size"]


correct = 0
for i in tqdm(range(NUM_SAMPLES)):
    random_index = random.randint(0, len(testdataset))
    # print("Index: ", random_index)
    batch = testdataset[random_index]
    img, label = batch[0], batch[1]
    # coordinates = batch[3].unsqueeze(0).to(device)

    img = img.unsqueeze(0).to(device)
    global_min = img.min()
    global_max = img.max()

    with torch.no_grad():
        model_pred = model(img, std=0, classificationEachStep=True, softmaxSampling=False)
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
    
    prediction = prediction.item()
    if prediction == label:
        correct += 1

    plt.figure(figsize=((16 / 5) *(NUM_WINDOWS+1), 6))
    plt.subplot(2, 1+NUM_WINDOWS, 1)

    plt.imshow(img.squeeze().cpu(), cmap='gray')
    plt.title("Input image")
    plt.axis('off')

    img_org = copy.deepcopy(img)

    if SHOW_MARGIN:
        img = nn.functional.pad(img, (model.margin, model.margin, model.margin, model.margin), mode='constant', value=torch.min(img))
    width_after_padding = img.size(3)
    height_after_padding = img.size(2)

    img_seen = np.ones((IMAGE_SIZE, IMAGE_SIZE)) * 0.1307 * 4  # background grey
    frames = []

    for i in range(NUM_WINDOWS):
        fig, axs = plt.subplots(2, 2, figsize=(8, 6))  # 2x2 grid

        # --- Top-left: Input image
        axs[0, 0].imshow(img_org.squeeze().cpu(), cmap='gray', vmin=global_min, vmax=global_max)
        axs[0, 0].set_title("Input Image")
        axs[0, 0].axis('off')

        # --- Bottom-left: Final prediction info
        axs[1, 0].text(0.3, 0.8, f"True Label: {label}", fontsize=14)
        axs[1, 0].text(0.3, 0.6, f"Final Prediction: {prediction}", fontsize=14, color='green' if prediction == label else 'red')
        axs[1, 0].text(0.3, 0.4, f"Confidence: {round(confidences[:, arg_stop, :].max().item() * 100, 1)}%", fontsize=14)
        axs[1, 0].axis('off')

        # --- Top-right: Fixation and bounding box
        x, y = locations_used[0, i, :].detach().cpu().numpy()
        if not SHOW_MARGIN:
            x -= model.margin
            y -= model.margin

        axs[0, 1].imshow(img.squeeze().cpu(), cmap='gray', vmin=global_min, vmax=global_max)
        axs[0, 1].scatter(x, y, c='blue', s=10)
        axs[0, 1].add_patch(plt.Rectangle(
            (x - model.glimpse_size // 2, y - model.glimpse_size // 2),
            model.glimpse_size, model.glimpse_size,
            fill=False, edgecolor='red', lw=2
        ))
        if i != (NUM_WINDOWS - 1): # False: #
            tmp = actions_done[0, i, :].detach().cpu()
            angle, distance = tmp[0], tmp[1]
            distance = distance.numpy() * IMAGE_SIZE

            axs[0, 1].arrow(x, y, distance * torch.cos(angle), distance * torch.sin(angle), width=0.1, head_width=2, head_length=1, fc='blue', ec='blue')
            

        axs[0, 1].set_title(f"Step {i + 1} - Fixation")
        axs[0, 1].axis('off')

        # --- Bottom-right: Seen image + partial prediction info
        x_left = max(int(x - model.glimpse_size // 2), 0)
        x_right = min(int(x + model.glimpse_size // 2 + (model.glimpse_size % 2)), IMAGE_SIZE)
        y_top = max(int(y - model.glimpse_size // 2), 0)
        y_bottom = min(int(y + model.glimpse_size // 2 + (model.glimpse_size % 2)), IMAGE_SIZE)

        img_seen[y_top:y_bottom, x_left:x_right] = img_org.squeeze().cpu().numpy()[y_top:y_bottom, x_left:x_right]

        axs[1, 1].imshow(img_seen, cmap='gray', vmin=global_min, vmax=global_max)
        axs[1, 1].set_title(f"Seen Regions - Step {i+1}")
        axs[1, 1].axis('off')

        stop_act_str = ""
        if config["predict_stop"] and not config["negative_distance_stop"]:
            stop_act = i >= info_stop["index_stop"].item()
            print(info_stop["index_stop"])
            idx_act = 0 if stop_act else 1
            stop_prob = predictions["action_stop"][0, i, idx_act].item()
            stop_act = "Stop" if stop_act else "Continue"
            stop_act_str = "\nStop action: " + stop_act + f" ({stop_prob * 100:.1f}%)"
        elif config["predict_stop"] and config["negative_distance_stop"]:
            stop_act = i >= info_stop["index_stop"].item()
            idx_act = 0 if stop_act else 1
            stop_act = "Stop" if stop_act else "Continue"
            stop_act_str = "\nStop action: " + stop_act 

        axs[1, 1].text(3, -8, f"Step Prediction: {y_pred[:, i, :].argmax().item()} ({round(confidences[:, i, :].max().item() * 100, 1)}%)" + stop_act_str, fontsize=12)

        plt.tight_layout()

        # Convert to image
        buf = io.BytesIO()
        plt.savefig(buf, format='png')
        buf.seek(0)
        frame = Image.open(buf).convert("RGB")#.resize((256, 256))
        frames.append(frame.copy())
        buf.close()
        plt.close(fig)



    # Save GIF
    gif_path = f"./Results/{MODEL_NAME}/GIF/Example_{random_index}.mp4"
    fps = 0.5  # Frames per second
    imageio.mimsave(gif_path, frames, fps=fps)
