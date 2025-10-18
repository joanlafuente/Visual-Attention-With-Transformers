import torch
from torchvision import datasets, transforms
from torchvision.transforms import v2
import PIL
import numpy as np
from tqdm import tqdm
import os


if not os.path.exists(f'./data/MNIST_Noise'):
    os.mkdir(f'./data/MNIST_Noise')
if not os.path.exists(f'./data/MNIST_Noise/test'):
    os.mkdir(f'./data/MNIST_Noise/test')
if not os.path.exists(f'./data/MNIST_Noise/val'):
    os.mkdir(f'./data/MNIST_Noise/val')

transform = transforms.Compose([transforms.ToTensor(),
                                transforms.Normalize((0.1307,), (0.3081,)),
                                v2.GaussianNoise(mean=0, sigma=0.8, clip=True),
])


dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
train_dataset, val_dataset = torch.utils.data.random_split(dataset, [50000, 10000], generator=torch.Generator().manual_seed(42))
testdataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

valloader = torch.utils.data.DataLoader(val_dataset, batch_size=1000, shuffle=False)
testloader = torch.utils.data.DataLoader(testdataset, batch_size=1000, shuffle=False)
    
counter = 0
for batch in tqdm(valloader):
    for img, label in zip(batch[0], batch[1]):
        img = img.squeeze().numpy()
        counter += 1
        np.save(f'./data/MNIST_Noise/val/{counter}_{label.item()}', img)

for batch in tqdm(testloader):
    for img, label in zip(batch[0], batch[1]):
        img = img.squeeze().numpy()
        # Save numpy array
        counter += 1
        np.save(f'./data/MNIST_Noise/test/{counter}_{label.item()}', img)


