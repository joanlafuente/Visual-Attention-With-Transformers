import torch
from torchvision import datasets, transforms
import PIL
import numpy as np
from tqdm import tqdm
import os

NEW_SIZE = 50 # Size of the generated images (the A2C_NoSurface configs use 50)
HOME_PATH = "." # The dataset will be created in HOME_PATH/data
PATH = os.path.join(HOME_PATH, "data")
os.makedirs(PATH, exist_ok=True)
CENTERED_NUMBERS = False

if not os.path.exists(f'{PATH}/MNIST_resized_{NEW_SIZE}'):
    os.mkdir(f'{PATH}/MNIST_resized_{NEW_SIZE}')
if not os.path.exists(f'{PATH}/MNIST_resized_{NEW_SIZE}/train'):
    os.mkdir(f'{PATH}/MNIST_resized_{NEW_SIZE}/train')
if not os.path.exists(f'{PATH}/MNIST_resized_{NEW_SIZE}/test'):
    os.mkdir(f'{PATH}/MNIST_resized_{NEW_SIZE}/test')
if not os.path.exists(f'{PATH}/MNIST_resized_{NEW_SIZE}/val'):
    os.mkdir(f'{PATH}/MNIST_resized_{NEW_SIZE}/val')

def collate_fn(batch):
    batch_size = len(batch)
    imgs, labels = zip(*batch)
    imgs = torch.tensor(np.array([np.array(img) for img in imgs]))
    labels = torch.tensor(labels)

    if CENTERED_NUMBERS:
        random_x = torch.ones((batch_size,), dtype=torch.int64) * (NEW_SIZE // 2 + 1)
        random_y = torch.ones((batch_size,), dtype=torch.int64) * (NEW_SIZE // 2 + 1)
    else:
        min_loc = 14
        max_loc = NEW_SIZE - 14
        
        random_x = torch.randint(min_loc, max_loc, (batch_size,))
        random_y = torch.randint(min_loc, max_loc, (batch_size,))

    locs = []
    new_imgs = torch.zeros((batch_size, 1, NEW_SIZE, NEW_SIZE))
    for i in range(batch_size):
        new_imgs[i, :, random_y[i]-14:random_y[i]+14, random_x[i]-14:random_x[i]+14] = imgs[i]
        locs.append((random_x[i].item(), random_y[i].item()))

    return new_imgs, labels, locs


dataset = datasets.MNIST(root=PATH, train=True, download=True)
train_dataset, val_dataset = torch.utils.data.random_split(dataset, [50000, 10000], generator=torch.Generator().manual_seed(42))
testdataset = datasets.MNIST(root=PATH, train=False, download=True)

trainloader = torch.utils.data.DataLoader(train_dataset, batch_size=1000, shuffle=True, collate_fn=collate_fn)
valloader = torch.utils.data.DataLoader(val_dataset, batch_size=1000, shuffle=False, collate_fn=collate_fn)
testloader = torch.utils.data.DataLoader(testdataset, batch_size=1000, shuffle=False, collate_fn=collate_fn)

counter = 0
for batch in tqdm(trainloader):
    for img, label, locs in zip(batch[0], batch[1], batch[2]):
        img = img.squeeze().numpy()
        img = PIL.Image.fromarray(img)
        counter += 1
        img.convert('L').save(f'{PATH}/MNIST_resized_{NEW_SIZE}/train/id_{counter}_label_{label.item()}_x_{locs[0]}_y_{locs[1]}.png')

counter = 0   
for batch in tqdm(valloader):
    for img, label, locs in zip(batch[0], batch[1], batch[2]):
        img = img.squeeze().numpy()
        img = PIL.Image.fromarray(img)
        counter += 1
        img.convert('L').save(f'{PATH}/MNIST_resized_{NEW_SIZE}/val/id_{counter}_label_{label.item()}_x_{locs[0]}_y_{locs[1]}.png')

counter = 0
for batch in tqdm(testloader):
    for img, label, locs in zip(batch[0], batch[1], batch[2]):
        img = img.squeeze().numpy()
        img = PIL.Image.fromarray(img)
        counter += 1
        img.convert('L').save(f'{PATH}/MNIST_resized_{NEW_SIZE}/test/id_{counter}_label_{label.item()}_x_{locs[0]}_y_{locs[1]}.png')


