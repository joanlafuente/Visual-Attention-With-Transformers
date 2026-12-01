import torch
from torchvision import datasets, transforms
from scipy.stats import multivariate_normal
import PIL
import numpy as np
from tqdm import tqdm
import copy
import os

RESOLUTION = 50 # Resolution of the generated images
PATH = './data' # Path where the dataset will be stored (matches the default `root` in the configs)
os.makedirs(PATH, exist_ok=True)

if not os.path.exists(f'{PATH}/MNIST_SimpleSurface_{RESOLUTION}_V2'):
    os.mkdir(f'{PATH}/MNIST_SimpleSurface_{RESOLUTION}_V2')
if not os.path.exists(f'{PATH}/MNIST_SimpleSurface_{RESOLUTION}_V2/train'):
    os.mkdir(f'{PATH}/MNIST_SimpleSurface_{RESOLUTION}_V2/train')
    os.mkdir(f'{PATH}/MNIST_SimpleSurface_{RESOLUTION}_V2/train/Gaussians')
    os.mkdir(f'{PATH}/MNIST_SimpleSurface_{RESOLUTION}_V2/train/ImagesWithGaussians')
    os.mkdir(f'{PATH}/MNIST_SimpleSurface_{RESOLUTION}_V2/train/Images')
if not os.path.exists(f'{PATH}/MNIST_SimpleSurface_{RESOLUTION}_V2/test'):
    os.mkdir(f'{PATH}/MNIST_SimpleSurface_{RESOLUTION}_V2/test')
    os.mkdir(f'{PATH}/MNIST_SimpleSurface_{RESOLUTION}_V2/test/Gaussians')
    os.mkdir(f'{PATH}/MNIST_SimpleSurface_{RESOLUTION}_V2/test/ImagesWithGaussians')
    os.mkdir(f'{PATH}/MNIST_SimpleSurface_{RESOLUTION}_V2/test/Images')
if not os.path.exists(f'{PATH}/MNIST_SimpleSurface_{RESOLUTION}_V2/val'):
    os.mkdir(f'{PATH}/MNIST_SimpleSurface_{RESOLUTION}_V2/val')
    os.mkdir(f'{PATH}/MNIST_SimpleSurface_{RESOLUTION}_V2/val/Gaussians')
    os.mkdir(f'{PATH}/MNIST_SimpleSurface_{RESOLUTION}_V2/val/ImagesWithGaussians')
    os.mkdir(f'{PATH}/MNIST_SimpleSurface_{RESOLUTION}_V2/val/Images')

def collate_fn(batch):
    batch_size = len(batch)
    imgs, labels = zip(*batch)
    imgs = np.array([np.array(img) for img in imgs])
    labels = torch.tensor(labels)
    
    min_mean = 14/RESOLUTION
    max_mean = (RESOLUTION-14)/RESOLUTION
    

    new_imgs = []
    new_imgs_no_gaussian = []
    rewards = []
    locs = []
    for img in imgs:
        mean = np.random.uniform(min_mean, max_mean, 2)

        std = np.random.uniform(0.25, 1, 2)
        correlation = np.random.uniform(-0.4, 0.4, 1)
        cov = np.array([[std[0]**2, correlation[0]*std[0]*std[1]],
                        [correlation[0]*std[0]*std[1], std[1]**2]])
        rv = multivariate_normal(mean, cov)

        # Generate random samples 
        x_inidices = np.arange(0, 1, 1/RESOLUTION)
        y_indices = np.arange(0, 1, 1/RESOLUTION)
        x, y = np.meshgrid(x_inidices, y_indices)

        z = np.zeros((RESOLUTION, RESOLUTION))
        new_img_no_gaussian = np.zeros((RESOLUTION, RESOLUTION))

        for i in range(RESOLUTION):
            for j in range(RESOLUTION):
                z[i, j] = -rv.pdf([x[i, j], y[i, j]])

        # Increase contrast
        z = (z - z.min()) / (z.max() - z.min()) * 255

        x, y = mean
        x, y = int(x * RESOLUTION), int(y * RESOLUTION)
        locs.append((x, y))
        # print(locs)

        reward = copy.deepcopy(z)

        z_tmp = z[y-14:y+14, x-14:x+14]
        num_loc = np.zeros(z_tmp.shape, dtype=bool)

        num_loc[img != 0] = True
        z_tmp[num_loc] = img[num_loc]
        new_img_no_gaussian[y-14:y+14, x-14:x+14][num_loc] = img[num_loc]

        new_imgs.append(z)
        new_imgs_no_gaussian.append(new_img_no_gaussian)
        rewards.append(reward)

    return new_imgs, new_imgs_no_gaussian, rewards, labels, locs


dataset = datasets.MNIST(root='./data', train=True, download=True)
train_dataset, val_dataset = torch.utils.data.random_split(dataset, [50000, 10000], generator=torch.Generator().manual_seed(42))
testdataset = datasets.MNIST(root='./data', train=False, download=True)

trainloader = torch.utils.data.DataLoader(train_dataset, batch_size=10, shuffle=True, collate_fn=collate_fn)
valloader = torch.utils.data.DataLoader(val_dataset, batch_size=10, shuffle=False, collate_fn=collate_fn)
testloader = torch.utils.data.DataLoader(testdataset, batch_size=10, shuffle=False, collate_fn=collate_fn)

counter = 0
for batch in tqdm(trainloader):
    for img, img_no_gauss, reward, label, locs in zip(batch[0], batch[1], batch[2], batch[3], batch[4]):
        img = PIL.Image.fromarray(img)
        rewards = PIL.Image.fromarray(reward)
        img_no_gauss = PIL.Image.fromarray(img_no_gauss)
        counter += 1
        img.convert('L').save(f'{PATH}/MNIST_SimpleSurface_{RESOLUTION}_V2/train/ImagesWithGaussians/id_{counter}_label_{label.item()}_x_{locs[0]}_y_{locs[1]}.png')
        rewards.convert('L').save(f'{PATH}/MNIST_SimpleSurface_{RESOLUTION}_V2/train/Gaussians/id_{counter}_label_{label.item()}_x_{locs[0]}_y_{locs[1]}.png')
        img_no_gauss.convert('L').save(f'{PATH}/MNIST_SimpleSurface_{RESOLUTION}_V2/train/Images/id_{counter}_label_{label.item()}_x_{locs[0]}_y_{locs[1]}.png')
    
counter = 0
for batch in tqdm(valloader):
    for img, img_no_gauss, reward, label, locs in zip(batch[0], batch[1], batch[2], batch[3], batch[4]):
        img = PIL.Image.fromarray(img)
        rewards = PIL.Image.fromarray(reward)
        img_no_gauss = PIL.Image.fromarray(img_no_gauss)
        counter += 1
        img.convert('L').save(f'{PATH}/MNIST_SimpleSurface_{RESOLUTION}_V2/val/ImagesWithGaussians/id_{counter}_label_{label.item()}_x_{locs[0]}_y_{locs[1]}.png')
        rewards.convert('L').save(f'{PATH}/MNIST_SimpleSurface_{RESOLUTION}_V2/val/Gaussians/id_{counter}_label_{label.item()}_x_{locs[0]}_y_{locs[1]}.png')
        img_no_gauss.convert('L').save(f'{PATH}/MNIST_SimpleSurface_{RESOLUTION}_V2/val/Images/id_{counter}_label_{label.item()}_x_{locs[0]}_y_{locs[1]}.png')

counter = 0
for batch in tqdm(testloader):
    for img, img_no_gauss, reward, label, locs in zip(batch[0], batch[1], batch[2], batch[3], batch[4]):
        img = PIL.Image.fromarray(img)
        rewards = PIL.Image.fromarray(reward)
        img_no_gauss = PIL.Image.fromarray(img_no_gauss)
        counter += 1
        img.convert('L').save(f'{PATH}/MNIST_SimpleSurface_{RESOLUTION}_V2/test/ImagesWithGaussians/id_{counter}_label_{label.item()}_x_{locs[0]}_y_{locs[1]}.png')
        rewards.convert('L').save(f'{PATH}/MNIST_SimpleSurface_{RESOLUTION}_V2/test/Gaussians/id_{counter}_label_{label.item()}_x_{locs[0]}_y_{locs[1]}.png')
        img_no_gauss.convert('L').save(f'{PATH}/MNIST_SimpleSurface_{RESOLUTION}_V2/test/Images/id_{counter}_label_{label.item()}_x_{locs[0]}_y_{locs[1]}.png')






