from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import os
from PIL import Image
import numpy as np
import torch
import json


class ResizedMNIST(Dataset):
    def __init__(self, root="./data", size=75, partition='train', transform=None):
        """
        ResizedMNIST dataset for training, validation, or test partition.   
        Args:
            root (str): Root directory of the dataset.
            size (int): Size of the images.
            partition (str): Partition of the dataset ('train', 'val', 'test').
            transform (callable, optional): Transform to be applied to the images.
        """
        super().__init__()
        self.path = f"{root}/MNIST_resized_{size}/{partition}"
        self.imgs = os.listdir(self.path)
        self.size = size
        self.transform = transform

    def __len__(self):
        return len(self.imgs)
    
    def __getitem__(self, idx):
        img_name = self.imgs[idx]

        characteristics = img_name.split('_')
        # id_img = characteristics[1]
        label = int(characteristics[3])
        x = int(characteristics[5])
        y = int(characteristics[7].split('.')[0])
        coordinates = torch.tensor([x, y])

        img = Image.open(f"{self.path}/{img_name}")
        img = img.convert('L')

        if self.transform is not None:
            img = self.transform(img)

        return img, label, coordinates


class NoiseMNIST(Dataset):
    def __init__(self, root="./data", partition='val'):
        """
        NoiseMNIST dataset for validation or test partition.
        Args:
            root (str): Root directory of the dataset.
            partition (str): Partition of the dataset ('val' or 'test').
        """
        super().__init__()
        assert partition in ['val', 'test'], "Partition should be either 'val' or 'test'"

        self.path = f"{root}/MNIST_Noise/{partition}"
        self.imgs = os.listdir(self.path)
    
    def __len__(self):
        return len(self.imgs)
    
    def __getitem__(self, idx):
        img_name = self.imgs[idx]

        img = np.load(f"{self.path}/{img_name}")
        img = torch.tensor(img).unsqueeze(0)
        label = int(img_name.split('_')[1].split('.')[0])

        return img, label

    
class SurfaceMNIST_V2(Dataset):
    def __init__(self, root="./data", name="MNIST_SimpleSurface", size=100, partition='train', transform=None):
        """
        SurfaceMNIST dataset with additional fixation data.
        Args:
            root (str): Root directory of the dataset.
            name (str): Name of the dataset.
            size (int): Size of the images.
            partition (str): Partition of the dataset ('train', 'val', 'test').
            transform (callable, optional): Transform to be applied to the images.
        """
        super().__init__()
        self.path = f"{root}/{name}_{size}_V2/{partition}"
        self.imgs = os.listdir(os.path.join(self.path, 'ImagesWithGaussians'))
        self.size = size
        self.transform = transform

    def __len__(self):
        return len(self.imgs)
    
    def __getitem__(self, idx):
        img_name = self.imgs[idx]

        characteristics = img_name.split('_')
        # id_img = characteristics[1]
        label = int(characteristics[3])
        x = int(characteristics[5])
        y = int(characteristics[7].split('.')[0])

        coordinates = torch.tensor([x, y])

        img = Image.open(f"{self.path}/ImagesWithGaussians/{img_name}")
        img = img.convert('L')

        gaussian = Image.open(f"{self.path}/Gaussians/{img_name}")
        gaussian = gaussian.convert('L')
        gaussian = np.array(gaussian)
        gaussian = gaussian / gaussian.max()
        gaussian = torch.tensor(gaussian).unsqueeze(0)

        if self.transform is not None:
            img = self.transform(img)

        return img, label, gaussian, coordinates

class SupervisedSurface(Dataset):
    def __init__(self, root="./data", name="MNIST_SimpleSurface", size=100, partition='train', transform=None):
        """
        Supervised Surface dataset for training and evaluation.
        Args:
            root (str): Root directory of the dataset.
            name (str): Name of the dataset.
            size (int): Size of the images.
            partition (str): Partition of the dataset ('train', 'val', 'test').
            transform (callable, optional): Transform to be applied to the images.
        """
        super().__init__()
        self.path = f"{root}/{name}_{size}_V2/{partition}"
        self.imgs = os.listdir(os.path.join(self.path, 'ImagesWithGaussians'))
        self.size = size
        self.transform = transform

    def __len__(self):
        return len(self.imgs)
    
    def __getitem__(self, idx):
        img_name = self.imgs[idx]

        img = Image.open(f"{self.path}/ImagesWithGaussians/{img_name}")
        img = img.convert('L')

        with open(f"{self.path}/SupPaths/{img_name.split('.')[0]}.json", "r") as f:
            data = json.load(f)

        idx_path = np.random.randint(len(data))
        fixations = data[str(idx_path)]["fixations"]

        start_x, start_y = fixations[0]
        fixations = torch.tensor(fixations[1:5])

        if self.transform is not None:
            img = self.transform(img)

        return img, fixations, start_x, start_y


class Puzzle(Dataset):
    def __init__(self, root="./data", name="MNIST_SimpleSurface", partition='train', transform_rgb=None, transform_low_res=None):
        """
        Puzzle dataset for training and evaluation.
        Args:
            root (str): Root directory of the dataset.
            name (str): Name of the dataset.
            partition (str): Partition of the dataset ('train', 'val', 'test').
            transform_rgb (callable, optional): Transform for RGB images.
            transform_low_res (callable, optional): Transform for low resolution images.
        """
        
        super().__init__()
        self.path = f"{root}/{name}/{partition}"
        self.len = len(os.listdir(os.path.join(self.path, 'puzzle_imgs')))
        self.transforms = {
            'rgb': transform_rgb,
            'low_res': transform_low_res
        }
    def __len__(self):
        return self.len
    
    def __getitem__(self, idx):
        img = Image.open(f"{self.path}/puzzle_imgs/puzzle_{idx}.png")
        low_res_img = Image.open(f"{self.path}/low_res_puzzle_imgs/puzzle_{idx}.png")
        saliency_map = Image.open(f"{self.path}/saliency_maps/puzzle_{idx}.png") 

        info = json.load(open(f"{self.path}/puzzle_info/puzzle_{idx}.json"))
        img_size = info['img_size']
        puzzle_loc = torch.tensor(info['puzzle']['location']) / img_size
        puzzle_loc[0] += (info['puzzle']['size'][0]//2) / img_size
        puzzle_loc[1] += (info['puzzle']['size'][1]//2) / img_size

        has_solution = torch.tensor(1 if info['target'].get("location", None) is not None else 0)
        info["target"]["idx"] = info["target"].get("idx", -1)
        info["target"]["location"] = info['target'].get("location", (0, 0))
        info["target"]["color"] = info['target'].get("color", -1)
        color = torch.tensor(info['target']["color"])

        if self.transforms['rgb'] is not None:
            img = self.transforms['rgb'](img)
        if self.transforms['low_res'] is not None:
            low_res_img = self.transforms['low_res'](low_res_img)

        saliency_map = transforms.ToTensor()(saliency_map)

        return img, low_res_img, saliency_map, has_solution, color, puzzle_loc, info