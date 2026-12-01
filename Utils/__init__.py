import sys

if "Utils" not in sys.path:
    sys.path.append('./Utils')

import os
import yaml

import torch
from torchvision import datasets, transforms
from torchvision.transforms import v2

from Dataloaders import NoiseMNIST, ResizedMNIST, SurfaceMNIST_V2, Puzzle

def check_config(config):
    if "negative_distance_stop" not in config:
        config["negative_distance_stop"] = False
    if "fixed_policy" not in config:
        config["fixed_policy"] = False

    if "scale_cls_reward" not in config:
        config["scale_cls_reward"] = 1

    if "scale_cls_penalty" not in config:
        config["scale_cls_penalty"] = 1

    if "out_of_time_penalty_scale" not in config:
        config["out_of_time_penalty_scale"] = 1
        
    if "early_stopping_criteria" not in config["training"]:
        config["training"]["early_stopping_criteria"] = "loss"

    # if (config["training"]["scaling_factor_a2c"] > 1) and ("use_CE" in config["training"]) and (not config["training"]["use_CE"]):
    #     raise ValueError("Scaling factor for A2C loss must be 1 in this setup (use_CE=True). ")

    if "visualize_accuracy_for_each_window" not in config:
        config["visualize_accuracy_for_each_window"] = False

    if "overlap_penalty" not in config:
        config["overlap_penalty"] = {"use": False, "threshold": 1}

    if "softmax_sampling" not in config["training"]:
        config["training"]["softmax_sampling"] = False

    if "std" not in config["training"]:
        config["training"]["std"] = {"predicting_std": False, "angle_and_distance_fixed": False, "init": 0.0, "min": 0.0, "decay": 0.0}

    if "noise" not in config["dataset"]:
        config["dataset"]["noise"] = False
    if "resize" not in config["dataset"]:
        config["dataset"]["resize"] = False
    if "surface" not in config["dataset"]:
        config["dataset"]["surface"] = False

    # if "cnn_path" not in config["model"]:
    #     config["model"]["cnn_path"] = "ModelsWeights/Pretraining/CNN_MNIST.pth"

    if "mean_advantage" not in config["training"]:
        config["training"]["mean_advantage"] = False

    if "loss_clipping" not in config["training"]:
        config["training"]["loss_clipping"] = {"clipping": False, "clip_value": float("inf")}
    
    if "use_CE" not in config["training"]:
        config["training"]["use_CE"] = True

    if "pretraining" not in config:
        config["pretraining"] = {"use": False}
    
    if "turn_90_degrees" not in config:
        config["turn_90_degrees"] = False

    if "list_combination_positions" not in config:
        config["list_combination_positions"] = False

    if "angle_cls" not in config["training"]:
        config["training"]["angle_cls"] = False
    
    if "mse" not in config["training"]:
        config["mse"]= {"use": False, "weight": 0.0}

    if "use_log_probs" not in config["training"]:
        config["use_log_probs"] = False

    if "predict_stop" not in config:
        config["predict_stop"] = False

    if "ppo_v2" not in config["training"]:
        config["training"]["ppo_v2"] = False

    if "surface_v2" not in config["dataset"]:
        config["dataset"]["surface_v2"] = False

    if "step_penalty" not in config:
        config["step_penalty"] = {"use": False}

    if "gaussian_reward" in config:
        if not isinstance(config["gaussian_reward"], dict):
            config["gaussian_reward"] = {"name": config["gaussian_reward"]}

    if "incremental_step_penalty" not in config:
        config["incremental_step_penalty"] = {"use": False}

    if "use_ce_stop" not in config:
        config["use_ce_stop"] = False

    if "penalty_when_confident" not in config:
        config["penalty_when_confident"] = {"use": False}
    return config


def load_config(root, sys_argv_1):
    model_name = sys_argv_1
    setup_path = model_name

    if "/" in model_name:
        model_name = model_name.split("/")[-1]
    if model_name.endswith(".yaml"):
        model_name = model_name[:-5]

    print("Loading config file: ", model_name)

    # Loading configuration file
    if "Setups" in setup_path:
        setup_path = setup_path.replace("./", "")
        setup_path = f"{root}/{setup_path}"
        if not setup_path.endswith(".yaml"):
            setup_path = f"{setup_path}.yaml"
        with open(setup_path) as file:
            config = yaml.load(file, Loader=yaml.FullLoader)
    else:
        with open(f'./Setups/{model_name}.yaml') as file:
            config = yaml.load(file, Loader=yaml.FullLoader)

    return model_name, setup_path, config


def load_dataset(config):
    if config["dataset"].get("name", None) == "MNIST":
        if config["dataset"]["noise"]:
            transform = transforms.Compose([transforms.ToTensor(),
                                    transforms.Normalize((0.1307,), (0.3081,)),
                                    v2.GaussianNoise(mean=0, sigma=0.8, clip=True),
            ])
        else:
            transform = transforms.Compose([transforms.ToTensor(),
                                            transforms.Normalize((0.1307,), (0.3081,))])

        if config["dataset"]["noise"]:
            print("Loading NoiseMNIST dataset")
            dataset = datasets.MNIST(root=config["dataset"]["root"], train=True, download=True, transform=transform)
            train_dataset, _ = torch.utils.data.random_split(dataset, [50000, 10000], generator=torch.Generator().manual_seed(42))

            val_dataset = NoiseMNIST(root=config["dataset"]["root"], partition="val")
            testdataset = NoiseMNIST(root=config["dataset"]["root"], partition="test")
            
        elif config["dataset"]["resize"]:
            print("Loading ResizedMNIST dataset")
            train_dataset = ResizedMNIST(root=config["dataset"]["root"], size=config["dataset"]["resize_image_size"], partition="train", transform=transform)
            val_dataset = ResizedMNIST(root=config["dataset"]["root"], size=config["dataset"]["resize_image_size"], partition="val", transform=transform)
            testdataset = ResizedMNIST(root=config["dataset"]["root"], size=config["dataset"]["resize_image_size"], partition="test", transform=transform)

        elif config["dataset"]["surface_v2"]:
            print("Loading SurfaceMNIST V2 dataset")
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
    elif config["dataset"].get("puzzle", False):
        transform_rgb = transforms.Compose([transforms.ToTensor(),
                                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                                     std=[0.229, 0.224, 0.225])]                                                     
        )
        transform_low_res = transforms.Compose([transforms.ToTensor(),
                                        transforms.Normalize(mean=[0.5], 
                                                            std=[0.25])]                                                     
        )

        print("Loading Puzzle dataset")
        train_dataset = Puzzle(root=config["dataset"]["root"], name=config["dataset"]["name"], partition="train",
                               transform_rgb=transform_rgb, transform_low_res=transform_low_res)
        val_dataset = Puzzle(root=config["dataset"]["root"], name=config["dataset"]["name"], partition="val", 
                             transform_rgb=transform_rgb, transform_low_res=transform_low_res)
        testdataset = Puzzle(root=config["dataset"]["root"], name=config["dataset"]["name"], partition="test", 
                             transform_rgb=transform_rgb, transform_low_res=transform_low_res)

        trainloader = torch.utils.data.DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True)
        valloader = torch.utils.data.DataLoader(val_dataset, batch_size=1000, shuffle=False)
        testloader = torch.utils.data.DataLoader(testdataset, batch_size=1000, shuffle=False)


    else:
        raise NotImplementedError(f"Dataset '{config['dataset']['name']}' not implemented")
    
    return (train_dataset, val_dataset, testdataset), (trainloader, valloader, testloader)