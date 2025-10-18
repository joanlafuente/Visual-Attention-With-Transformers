import os
import numpy as np
import json
from PIL import Image
from tqdm import tqdm
import cv2
import random

SEED = 0
# NUM_IMAGES = 100000
# SIZE_VAL_SPLIT = 0.2
# SIZE_TEST_SPLIT = 0.2

# test_images = int(NUM_IMAGES * SIZE_TEST_SPLIT)
# val_images = int(NUM_IMAGES * SIZE_VAL_SPLIT)
# train_images = NUM_IMAGES - test_images - val_images

test_images = 20000
val_images = 20000
train_images = 1000000

NUM_PIECES2CHOOSE_FROM = 2
IMAGE_SIZE = 50
RANGE_PUZZLE_SIZE = (0.45, 0.55)
RANGE_PIECE_SIZE = (0.10, 0.15)
RATIO_PUZZLE_WITHOUT_ANSWER = 0.15  # Ratio of puzzles without the correct piece
LOW_RESOLUTION_SIZE = 10  

ROOT = "/data/users/jlafuente/data"
DATASET_NAME = "10_Possible_Colors_Puzzle_50x50"



np.random.seed(SEED)

def gen_low_resolution_puzzle(low_resolution_size, puzzle_info_dict, color2class, img_size):
    """
    Generates a low resolution puzzle image, and saliency map image, based on the provided puzzle information.
    """
    num_pieces2choose_from = int(puzzle_info_dict["num_pieces2choose_from"])
    # class2color = {v: k for k, v in color2class.items()}

    low_resolution_puzzle = np.zeros((low_resolution_size, low_resolution_size, 1), dtype=np.uint8)
    saliency_map = np.zeros((low_resolution_size, low_resolution_size, 1), dtype=np.uint8)

    for i in range(num_pieces2choose_from):
        # Piece size
        piece_size = puzzle_info_dict["pieces"][i]["size"]
        puzzle_piece_location = (puzzle_info_dict["pieces"][i]["location"][0],# - piece_size[0] // 2,
                                puzzle_info_dict["pieces"][i]["location"][1])# - piece_size[1] // 2)
        # puzzle_piece_color = puzzle_info_dict["pieces"][i]["color"]
        # color = class2color[puzzle_piece_color]

        piece_x = round(puzzle_piece_location[0] * low_resolution_size / img_size)
        piece_y = round(puzzle_piece_location[1] * low_resolution_size / img_size)
        piece_y = min(piece_y, low_resolution_size - 1)
        piece_x = min(piece_x, low_resolution_size - 1)
        # low_resolution_puzzle[piece_y, piece_x, :] = np.array(color, dtype=np.uint8) * 255  # Convert to RGB color
        low_resolution_puzzle[piece_y, piece_x, :] = 255  # Set the piece area to white
        saliency_map[piece_y, piece_x, :] = 255  # Set the saliency map area to white

    puzzle_location = puzzle_info_dict["puzzle"]["location"]
    puzzle_size = puzzle_info_dict["puzzle"]["size"]

    top_left_x = round(puzzle_location[0] * low_resolution_size / img_size)
    top_left_y = round(puzzle_location[1] * low_resolution_size / img_size)
    bottom_right_x = round((puzzle_location[0] + puzzle_size[0]) * low_resolution_size / img_size)
    bottom_right_y = round((puzzle_location[1] + puzzle_size[1]) * low_resolution_size / img_size)

    low_resolution_puzzle[top_left_y:bottom_right_y, top_left_x:bottom_right_x, :] = 255  # Set the puzzle area to white
    
    target_in_puzzle = puzzle_info_dict["target"]["global_location"]
    target_in_puzzle = (round((target_in_puzzle[0] / img_size) * low_resolution_size),
                        round((target_in_puzzle[1] / img_size) * low_resolution_size))

    low_resolution_puzzle[target_in_puzzle[1], target_in_puzzle[0]] = 0  # Set the target area to Black

    saliency_map[target_in_puzzle[1], target_in_puzzle[0]] = 255  # Set the target area in the saliency map to white


    # Apply a gaussian at each target location marked in the saliency map
    idxs = np.argwhere(saliency_map == 255)
    # print(f"Number of target locations in saliency map: {len(idxs)}")
    # i = 0
    saliency_map = np.zeros((low_resolution_size, low_resolution_size, 1), dtype=np.float32)  # Use float32 for better precision
    for idx in idxs:
        y, x, _ = idx
        # Create a gaussian kernel
        sigma = 1.0
        kernel_size = 5
        gaussian_kernel = cv2.getGaussianKernel(kernel_size, sigma)
        gaussian_kernel = gaussian_kernel * gaussian_kernel.T
        gaussian_kernel *= (255/np.max(gaussian_kernel)) # Normalize to [0, 255]
        gaussian_kernel = gaussian_kernel.astype(np.uint8)

        # Apply the gaussian kernel to the saliency map
        y_start = y - (kernel_size // 2)
        y_end = y + (kernel_size // 2) + 1
        x_start = x - (kernel_size // 2)
        x_end = x + (kernel_size // 2) + 1

        updated_y_start = max(y_start, 0)
        updated_y_end = min(y_end, low_resolution_size)
        updated_x_start = max(x_start, 0)
        updated_x_end = min(x_end, low_resolution_size)

        diff_x_start = updated_x_start - x_start
        diff_y_start = updated_y_start - y_start
        diff_x_end = x_end - updated_x_end
        diff_y_end = y_end - updated_y_end

        # Adjust the gaussian kernel to fit the saliency map
        gaussian_kernel = gaussian_kernel[diff_y_start:kernel_size - diff_y_end, diff_x_start:kernel_size - diff_x_end]

        saliency_map[updated_y_start:updated_y_end, updated_x_start:updated_x_end, 0] += gaussian_kernel 

        
    # Normalize the saliency map to [0, 255]
    saliency_map = (saliency_map - np.min(saliency_map)) / (np.max(saliency_map) - np.min(saliency_map)) * 255

    return low_resolution_puzzle, saliency_map


def get_piece(i, piece_size_x, piece_size_y):
    """
    Generates a piece of the puzzle based on the index and size.
    """
    piece = np.zeros((3, piece_size_y, piece_size_x), dtype=np.uint8) 

    if i == 0:
        # Triangle
        y, x = np.ogrid[:piece_size_y, :piece_size_x]
        cx = piece_size_x / 2
        # as y increases from 0 to piece_size_y, half‐base grows linearly
        half_base = (cx * (y / (piece_size_y - 1)))
        mask = np.abs(x - cx) <= half_base
        # Replicate the mask for all 3 channels
        piece[0, mask] = 255  # Red channel
        piece[1, mask] = 255    # Green channel
        piece[2, mask] = 255    # Blue channel

        # print("piece.shape:", piece.shape)
        # Randomly rotate the triangle
        angle = np.random.randint(0, 360)
        piece = np.rot90(piece, k=angle // 90, axes=(1, 2))
        piece_size_x, piece_size_y = piece.shape[2], piece.shape[1]  # Update size after rotation
        # print(f"Rotated piece shape: {piece.shape}, angle: {angle}")
    elif i == 1:
        # Square
        piece = np.ones((3, piece_size_y, piece_size_x), dtype=np.uint8) * 255  
    elif i == 2:
        # Circle
        y, x = np.ogrid[:piece_size_y, :piece_size_x]
        mask = (x - piece_size_x//2)**2 + (y - piece_size_y//2)**2 <= (piece_size_x//2)**2
        piece[0, mask] = 255  # Red channel
        piece[1, mask] = 255    # Green channel
        piece[2, mask] = 255    # Blue channel
    else:
        raise ValueError("Only 3 pieces are supported")
    
    return piece, piece_size_x, piece_size_y

def get_random_location(mask_puzzle, img_size, piece_size_x, piece_size_y):
    """
    Returns a random location in the puzzle mask where a piece can be placed.
    """
    tmp_mask_puzzle = mask_puzzle[0, :, :].copy()
    tmp_mask_puzzle[img_size-(piece_size_y//2):, :] = 0
    tmp_mask_puzzle[:, img_size-(piece_size_x//2):] = 0
    tmp_mask_puzzle[:(piece_size_y//2), :] = 0
    tmp_mask_puzzle[:, :(piece_size_x//2)] = 0
    # Sample x and y cordinates where the mask is 1
    indices = np.argwhere(tmp_mask_puzzle == 1)
    pice_y_img, pice_x_img = indices[np.random.randint(0, len(indices))]
    pice_x_img -= piece_size_x // 2
    pice_y_img -= piece_size_y // 2

    return pice_y_img, pice_x_img

def apply_piece_color(piece, color):
    piece_color = piece.copy()
    piece_color[0] = piece_color[0] * color[0]
    piece_color[1] = piece_color[1] * color[1]
    piece_color[2] = piece_color[2] * color[2]

    return piece_color


def generate_puzzle_image(img_size , range_puzzle_size, num_pieces2choose_from, range_piece_size, ratio_puzzle_without_answer):
    """
    Generates a random puzzle image and its corresponding information.
    """
    info_dict = {
        "img_size": img_size,
        "range_puzzle_size": range_puzzle_size,
        "num_pieces2choose_from": num_pieces2choose_from,
        "range_piece_size": range_piece_size,
        "pieces": []
    }

    img = np.zeros((3, img_size, img_size), dtype=np.uint8)

    puzzle_width = int(img_size * np.random.uniform(*range_puzzle_size))
    puzzle_height = int(img_size * np.random.uniform(*range_puzzle_size))
    puzzle_x = np.random.randint(0, img_size - puzzle_width)
    puzzle_y = np.random.randint(0, img_size - puzzle_height)
    puzzle = np.ones((3, puzzle_height, puzzle_width), dtype=np.uint8)*255

    # Puzzle mask
    mask_puzzle = np.ones((3, img_size, img_size), dtype=np.uint8)

    max_piece_size = img_size * range_piece_size[1]
    min_y, min_x = int(max(puzzle_y - max_piece_size, 0)), int(max(puzzle_x - max_piece_size, 0))
    max_y, max_x = int(min(puzzle_y + puzzle_height + max_piece_size, img_size)), int(min(puzzle_x + puzzle_width + max_piece_size, img_size))
    mask_puzzle[:, min_y:max_y, min_x:max_x] = 0


    # Red, Green, Blue, Yellow, Cyan, Magenta, Purple, Orange, Pink, Gray
    color2class = {(1, 0, 0): 0, (0, 1, 0): 1, (0, 0, 1): 2, (1, 1, 0): 3, 
                   (0, 1, 1): 4, (1, 0, 1): 5, (0.5, 0, 0.5): 6, (1, 0.5, 0): 7,
                    (1, 0.75, 0.8): 8, (0.5, 0.5, 0.5): 9}
    colors = list(color2class.keys())

    # Random permutation of colors
    np.random.shuffle(colors)

    posible_answer = np.random.uniform(0, 1) > ratio_puzzle_without_answer
    pice2locate = np.random.randint(0, num_pieces2choose_from)


    for i in range(num_pieces2choose_from):
        idx, old_idx = i, i
        correct = False
        piece_size_x = int(img_size * np.random.uniform(*range_piece_size))
        if idx == 0:
            piece_size_y = piece_size_x
        else:
            piece_size_y = int(img_size * np.random.uniform(*range_piece_size))

        

        if (idx == pice2locate) and not posible_answer:
            old_idx, old_piece_size_x, old_piece_size_y = idx, piece_size_x, piece_size_y
            # Get a random idx different from pice2locate
            list_idx = list(range(num_pieces2choose_from))
            list_idx.remove(pice2locate)
            idx = np.random.choice(list_idx)


        # Generate the piece and its location
        piece, piece_size_x, piece_size_y = get_piece(idx, piece_size_x, piece_size_y)
        pice_y_img, pice_x_img = get_random_location(mask_puzzle, img_size, piece_size_x, piece_size_y)
        # Update the mask_puzzle to avoid overlapping with the piece (It adds a margin around the piece as not all pieces are the same size)
        mask_puzzle[:, pice_y_img-(piece_size_y//2):pice_y_img + (piece_size_y*3)//2,
                     pice_x_img-(piece_size_x//2):pice_x_img + (piece_size_x*3)//2] = 0


        img_at_piece = img[:, pice_y_img:pice_y_img + piece_size_y, pice_x_img:pice_x_img + piece_size_x]  

        piece_color = apply_piece_color(piece, colors[i])  # Apply color to the piece
        # print(f"piece_color.shape: {piece_color.shape}, piece.shape: {piece.shape} , img_at_piece.shape: {img_at_piece.shape}")
        img_at_piece[piece == 255] = piece_color[piece == 255] 
        img[:, pice_y_img:pice_y_img + piece_size_y, pice_x_img:pice_x_img + piece_size_x] = img_at_piece

        if (idx == pice2locate) or (not posible_answer and pice2locate == old_idx):
            if not posible_answer:
                piece, piece_size_x, piece_size_y = get_piece(old_idx, old_piece_size_x, old_piece_size_y)

            piece_x = np.random.randint(1, puzzle_width - piece_size_x-1)
            piece_y = np.random.randint(1, puzzle_height - piece_size_y-1)

            puzzle_at_piece = puzzle[:, piece_y:piece_y + piece_size_y, piece_x:piece_x + piece_size_x]
            # print(f"puzzle_at_piece.shape: {puzzle_at_piece.shape}")
            # print(f"piece.shape: {piece.shape}")
            puzzle_at_piece[piece == 255] = piece[piece == 255] * 0.0
            puzzle[:, piece_y:piece_y + piece_size_y, piece_x:piece_x + piece_size_x] = puzzle_at_piece

            info_dict["target"] = {
                "location_in_puzzle": (int(piece_x+piece_size_x//2), int(piece_y+piece_size_y//2)),
                "size": (int(piece_size_x), int(piece_size_y)),
                "global_location": (int(puzzle_x + piece_x + piece_size_x//2), int(puzzle_y + piece_y + piece_size_y//2)),
            } 

            if posible_answer:
                info_dict["target"].update({
                    "idx": int(idx) ,
                    "location": (int(pice_x_img+piece_size_x//2), int(pice_y_img+piece_size_y//2)),
                    "color":int(color2class[colors[idx]]),
                })        
                correct = True

        info_dict["pieces"].append({
            "location": (int(pice_x_img+piece_size_x//2), int(pice_y_img+piece_size_y//2)),
            "size": (int(piece_size_x), int(piece_size_y)),
            "idx": int(i),
            "color": int(color2class[colors[i]]),
            "correct": correct,
        })


        min_x, min_y = int(max(pice_x_img - (max_piece_size//2) + piece_size_x // 2, 0)), int(max(pice_y_img - (max_piece_size//2) + piece_size_y // 2, 0))
        max_x, max_y = int(min(pice_x_img + piece_size_x + (max_piece_size//2), img_size)), int(min(pice_y_img + piece_size_y + (max_piece_size//2), img_size))
        mask_puzzle[min_y:max_y, min_x:max_x] = 0


    img[:, puzzle_y:puzzle_y + puzzle_height, puzzle_x:puzzle_x + puzzle_width] = puzzle

    info_dict["puzzle"]= {
        "location": (puzzle_x, puzzle_y),
        "size": (puzzle_width, puzzle_height),
        "top_left": (puzzle_x, puzzle_y),
        "bottom_right": (puzzle_x + puzzle_width, puzzle_y + puzzle_height),
    }

    return img, info_dict, color2class


def gen_partition_puzzle_dataset(root="./data", name="Puzzle", img_size=100, 
                                 range_puzzle_size=(0.25, 0.5), num_pieces2choose_from=2,
                                 range_pice_size=(0.05, 0.1), dataset_size=100, ratio_puzzle_without_answer=0.1,
                                 partition='train', low_resolution_size=10):
    """
    Generates a partition of the puzzle dataset.
    """
    try:
        os.makedirs(f"{root}/{name}/{partition}/puzzle_imgs", exist_ok=False)
        os.makedirs(f"{root}/{name}/{partition}/puzzle_info", exist_ok=False)
        os.makedirs(f"{root}/{name}/{partition}/low_res_puzzle_imgs", exist_ok=False)
        os.makedirs(f"{root}/{name}/{partition}/saliency_maps", exist_ok=False)
    except FileExistsError:
        print(f"Directory {root}/{name}/{partition}/puzzle_imgs already exists. Skipping creation.")
        exit(0)

    with open(f"{root}/{name}/general_data_info_{partition}.json", 'w') as f:
        general_info = {
            "img_size": img_size,
            "range_puzzle_size": range_puzzle_size,
            "num_pieces2choose_from": num_pieces2choose_from,
            "range_piece_size": range_pice_size,
            "dataset_size": dataset_size,
            "partition": partition,
            "ratio_puzzle_without_answer": ratio_puzzle_without_answer
        }
        json.dump(general_info, f)

    for i in tqdm(range(dataset_size)):
        # Generate a random puzzle image and save it
        puzzle, puzzle_info_dict, color2class = generate_puzzle_image(img_size, range_puzzle_size, num_pieces2choose_from, range_pice_size, ratio_puzzle_without_answer)

        puzzle = np.transpose(puzzle, (1, 2, 0))  # Convert to HWC format
        image = Image.fromarray(puzzle)
        image.save(f"{root}/{name}/{partition}/puzzle_imgs/puzzle_{i}.png")

        low_resolution_puzzle, saliency_map = gen_low_resolution_puzzle(low_resolution_size, puzzle_info_dict, color2class, img_size)
        puzzle_low_res = Image.fromarray(low_resolution_puzzle.squeeze(), mode='L')  # Convert to grayscale
        puzzle_low_res.save(f"{root}/{name}/{partition}/low_res_puzzle_imgs/puzzle_{i}.png")

        saliency_map = saliency_map.astype(np.uint8)
        cv2.imwrite(f"{root}/{name}/{partition}/saliency_maps/puzzle_{i}.png", saliency_map.squeeze())

        # print(puzzle_info_dict)
        with open(f"{root}/{name}/{partition}/puzzle_info/puzzle_{i}.json", 'w') as f:
            json.dump(puzzle_info_dict, f)


print(f"Generating {train_images} train images")
print(f"Generating {val_images} val images")
print(f"Generating {test_images} test images")


gen_partition_puzzle_dataset(root=ROOT, name=DATASET_NAME, img_size=IMAGE_SIZE, range_pice_size=RANGE_PIECE_SIZE,
                             range_puzzle_size=RANGE_PUZZLE_SIZE, num_pieces2choose_from=NUM_PIECES2CHOOSE_FROM,
                             dataset_size=train_images, ratio_puzzle_without_answer=RATIO_PUZZLE_WITHOUT_ANSWER,
                             low_resolution_size=LOW_RESOLUTION_SIZE, partition='train')
gen_partition_puzzle_dataset(root=ROOT, name=DATASET_NAME, img_size=IMAGE_SIZE, range_pice_size=RANGE_PIECE_SIZE,
                             range_puzzle_size=RANGE_PUZZLE_SIZE, num_pieces2choose_from=NUM_PIECES2CHOOSE_FROM,
                             dataset_size=val_images, ratio_puzzle_without_answer=RATIO_PUZZLE_WITHOUT_ANSWER,
                             low_resolution_size=LOW_RESOLUTION_SIZE, partition='val')
gen_partition_puzzle_dataset(root=ROOT, name=DATASET_NAME, img_size=IMAGE_SIZE, range_pice_size=RANGE_PIECE_SIZE,
                             range_puzzle_size=RANGE_PUZZLE_SIZE, num_pieces2choose_from=NUM_PIECES2CHOOSE_FROM,
                             dataset_size=test_images, ratio_puzzle_without_answer=RATIO_PUZZLE_WITHOUT_ANSWER,
                             low_resolution_size=LOW_RESOLUTION_SIZE, partition='test')