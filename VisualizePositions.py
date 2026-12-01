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


from Models import define_network
from Utils.Dataloaders import SurfaceMNIST_V2
from Utils import check_config, load_config

GET_USEFUL_INSTANCES = False
NUM_SAMPLES = 30
ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_WEIGHTS_PATH = os.environ.get("MODEL_WEIGHTS_PATH", ".")  # root dir containing ModelsWeights/

if len(sys.argv) < 2:
    print("Usage: python main_PPO_MNIST.py <config_file_name>")
    sys.exit(1)

if len(sys.argv) < 2:
    print("Usage: python main_PPO_MNIST.py <config_file_name>")
    sys.exit(1)

MODEL_NAME, SETUP_PATH, config = load_config(ROOT, sys.argv[1])

if not os.path.exists(f'./Results/{MODEL_NAME}'):
    os.makedirs(f'./Results/{MODEL_NAME}')

if "seed" in config:
    torch.manual_seed(config["seed"])
else:
    torch.manual_seed(0)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

config["model"]["device"] = device
config = check_config(config)

model = define_network(config["model"])
model.load_state_dict(torch.load(f"{MODEL_WEIGHTS_PATH}/ModelsWeights/{MODEL_NAME}/{MODEL_NAME}.pth", map_location=device))
model.to(device)
model.eval()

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

NUM_WINDOWS = config["model"]["num_windows"]
IMAGE_SIZE = config["model"]["image_size"]

if GET_USEFUL_INSTANCES:
    list_low_confidence_errors = []
    list_high_confidence_errors = []
    list_errors = []
    
    with open(f"./Results/{MODEL_NAME}/test_idx_low_confidence_errors.txt", "r") as file:
        for line in file:
            list_low_confidence_errors.append(int(line.strip()))
    
    with open(f"./Results/{MODEL_NAME}/test_idx_high_confidence_errors.txt", "r") as file:
        for line in file:
            list_high_confidence_errors.append(int(line.strip()))

    with open(f"./Results/{MODEL_NAME}/test_idx_errors.txt", "r") as file:
        for line in file:
            list_errors.append(int(line.strip()))



os.makedirs(f"./Results/{MODEL_NAME}/Random", exist_ok=True)
for i in range(NUM_SAMPLES):
    random_index = random.randint(0, len(testdataset))
    print("Index: ", random_index)
    batch = testdataset[random_index]
    if len(batch) == 2:
        img, label = batch[0].to(device), batch[1]
        coordinates = torch.zeros((img.size(0), 2)).to(device) + 14
        coordinates = coordinates.long()
    else:
        img, label, coordinates = batch[0].to(device), batch[1], batch[3].to(device)

    img = img.unsqueeze(0).to(device)
    coordinates = coordinates.unsqueeze(0).to(device)

    model.margin = config["model"]["margin"]
    with torch.no_grad():
        locations_used, pred = model.forward_classifier_pretrain(img, coordinates, correct_fixations=True if random.random() < 0.5 else False, idx=random_index) # random_fixations=True)#
    model.margin = 0

    locations_used = locations_used - config["model"]["margin"]



    plt.figure(figsize=((16 / 5) *(NUM_WINDOWS+1), 6))
    plt.subplot(2, 1+NUM_WINDOWS, 1)

    plt.imshow(img.squeeze().cpu(), cmap='gray')
    plt.title("Input image")
    plt.axis('off')

    plt.subplot(2, 1+NUM_WINDOWS, 1+NUM_WINDOWS+1)
    plt.text(0.3, 0.2, f"True label: {label}", fontsize=12)
    plt.text(0.3, 0.5, f"Predicted label: {pred.argmax()}", fontsize=12)
    plt.text(0.3, 0.8, f"Confidence: {torch.max(torch.nn.functional.softmax(pred, dim=1)):.2f}", fontsize=12)
    plt.axis('off')


    img_org = copy.deepcopy(img)

    img = nn.functional.pad(img, (model.margin, model.margin, model.margin, model.margin), mode='constant', value=torch.min(img))
    width_after_padding = img.size(3)
    height_after_padding = img.size(2)

    locations_used = locations_used.detach().cpu().numpy()
    print("Number of windows: ", NUM_WINDOWS)
    for i in range(NUM_WINDOWS):
        x, y = locations_used[0, i, :]


        plt.subplot(2, 1+NUM_WINDOWS, i + 2)
        plt.imshow(img.squeeze().cpu(), cmap='gray')
        plt.title("BB step " + str(i + 1))
        plt.axis('off')
        # Plot the cental point
        plt.scatter(x, y, c='blue', s=10)

        plt.gca().add_patch(plt.Rectangle((x - model.glimpse_size // 2, y - model.glimpse_size // 2), model.glimpse_size, model.glimpse_size, fill=False, edgecolor='red', lw=2))
        if model.margin > 0:
            plt.gca().add_patch(plt.Rectangle((width_after_padding//2-IMAGE_SIZE // 2, height_after_padding//2 - IMAGE_SIZE // 2), IMAGE_SIZE, IMAGE_SIZE, fill=False, edgecolor='green', lw=2))


    img_seen = np.ones((IMAGE_SIZE, IMAGE_SIZE)) * 0.1307 * 4 # to show color grey at the background
    for i in range(NUM_WINDOWS):
        x, y = locations_used[0, i, :]

        x -= model.margin
        y -= model.margin
        # print(f"X: {x}, Y: {y}")    

        x_left = x - model.glimpse_size // 2
        x_right = x + model.glimpse_size // 2
        y_top = y - model.glimpse_size // 2
        y_bottom = y + model.glimpse_size // 2
        if (model.glimpse_size % 2) != 0:
            x_right += 1
            y_bottom += 1
        
        y_top = round(max(y_top, 0))
        y_bottom = round(min(y_bottom, IMAGE_SIZE) if y_bottom > 0 else 0)
        x_left = round(max(x_left, 0))
        x_right = round(min(x_right, IMAGE_SIZE) if x_right > 0 else 0)

        # print(f"X_left: {x_left}, X_right: {x_right}, Y_top: {y_top}, Y_bottom: {y_bottom}")

        patch = img_org.squeeze().cpu().numpy()[y_top:y_bottom, x_left:x_right]

        img_seen[y_top:y_bottom, x_left:x_right] = patch

        plt.subplot(2, 1+NUM_WINDOWS, i + NUM_WINDOWS + 3)
        plt.imshow(img_seen, cmap='gray')
        plt.title("Seen regions step " + str(i + 1))
        plt.axis('off')

    plt.tight_layout()
    # Save the plot
    plt.savefig(f"./Results/{MODEL_NAME}/Random/Example{random_index}_test.png")
    plt.close()
    plt.clf()

if GET_USEFUL_INSTANCES:
    for list_errors, name in [(list_errors, "Error"), (list_low_confidence_errors, "LowConfidenceError"), (list_high_confidence_errors, "HighConfidenceError")]:
        os.makedirs(f"./Results/{MODEL_NAME}/{name}", exist_ok=True)
        for i in range(NUM_SAMPLES):
            if len(list_errors) == 0:
                break

            random.seed(i)
            random_index = random.randint(0, len(list_errors))
            random_index = list_errors[random_index]
            print("Index: ", random_index)
            seed = random_index // 1000
            print("Seed: ", seed*1000)
            torch.manual_seed(seed*1000)
            random.seed(seed*1000)
            batch = testdataset[random_index]
            if len(batch) == 2:
                img, label = batch[0].to(device), batch[1]
                coordinates = torch.zeros((img.size(0), 2)).to(device) + 14
                coordinates = coordinates.long()
            else:
                img, label, coordinates = batch[0].to(device), batch[1], batch[3].to(device)

            img = img.unsqueeze(0).to(device)
            coordinates = coordinates.unsqueeze(0).to(device)


            with torch.no_grad():
                locations_used, pred = model.forward_classifier_pretrain(img, coordinates, correct_fixations=True) 



            plt.figure(figsize=((16 / 5) *(NUM_WINDOWS+1), 6))
            plt.subplot(2, 1+NUM_WINDOWS, 1)

            plt.imshow(img.squeeze().cpu(), cmap='gray')
            plt.title("Input image")
            plt.axis('off')

            plt.subplot(2, 1+NUM_WINDOWS, 1+NUM_WINDOWS+1)
            plt.text(0.3, 0.2, f"True label: {label}", fontsize=12)
            plt.text(0.3, 0.5, f"Predicted label: {pred.argmax()}", fontsize=12)
            plt.text(0.3, 0.8, f"Confidence: {torch.max(torch.nn.functional.softmax(pred, dim=1)):.2f}", fontsize=12)
            plt.axis('off')


            img_org = copy.deepcopy(img)

            img = nn.functional.pad(img, (model.margin, model.margin, model.margin, model.margin), mode='constant', value=torch.min(img))
            width_after_padding = img.size(3)
            height_after_padding = img.size(2)

            locations_used = locations_used.detach().cpu().numpy()
            print("Number of windows: ", NUM_WINDOWS)
            for i in range(NUM_WINDOWS):
                x, y = locations_used[0, i, :]


                plt.subplot(2, 1+NUM_WINDOWS, i + 2)
                plt.imshow(img.squeeze().cpu(), cmap='gray')
                plt.title("BB step " + str(i + 1))
                plt.axis('off')
                # Plot the cental point
                plt.scatter(x, y, c='blue', s=10)

                plt.gca().add_patch(plt.Rectangle((x - model.glimpse_size // 2, y - model.glimpse_size // 2), model.glimpse_size, model.glimpse_size, fill=False, edgecolor='red', lw=2))
                if model.margin > 0:
                    plt.gca().add_patch(plt.Rectangle((width_after_padding//2-IMAGE_SIZE // 2, height_after_padding//2 - IMAGE_SIZE // 2), IMAGE_SIZE, IMAGE_SIZE, fill=False, edgecolor='green', lw=2))


            img_seen = np.ones((IMAGE_SIZE, IMAGE_SIZE)) * 0.1307 * 4 # to show color grey at the background
            for i in range(NUM_WINDOWS):
                x, y = locations_used[0, i, :]

                x -= model.margin
                y -= model.margin
                # print(f"X: {x}, Y: {y}")    

                x_left = x - model.glimpse_size // 2
                x_right = x + model.glimpse_size // 2
                y_top = y - model.glimpse_size // 2
                y_bottom = y + model.glimpse_size // 2
                if (model.glimpse_size % 2) != 0:
                    x_right += 1
                    y_bottom += 1
                
                y_top = round(max(y_top, 0))
                y_bottom = round(min(y_bottom, IMAGE_SIZE) if y_bottom > 0 else 0)
                x_left = round(max(x_left, 0))
                x_right = round(min(x_right, IMAGE_SIZE) if x_right > 0 else 0)

                # print(f"X_left: {x_left}, X_right: {x_right}, Y_top: {y_top}, Y_bottom: {y_bottom}")

                patch = img_org.squeeze().cpu().numpy()[y_top:y_bottom, x_left:x_right]

                img_seen[y_top:y_bottom, x_left:x_right] = patch

                plt.subplot(2, 1+NUM_WINDOWS, i + NUM_WINDOWS + 3)
                plt.imshow(img_seen, cmap='gray')
                plt.title("Seen regions step " + str(i + 1))
                plt.axis('off')

            plt.tight_layout()
            # Save the plot
            plt.savefig(f"./Results/{MODEL_NAME}/{name}/Example{random_index}_test.png")
            plt.close()
            plt.clf()
