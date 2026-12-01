import os
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns

class PositionalEncoding2d(nn.Module):
    """
    Positional Encoding for 2D position, such as position in images or spatial data.
    This class generates sinusoidal positional encodings for 2D coordinates (x, y).
    The encoding is designed to be added to input tensors to provide positional information.
    The dimensions of the encoding must be even, and it computes sine and cosine functions
    for each dimension based on the provided frequency.
    """
    def __init__(self, dimensions, max_x, max_y, device, freq=10000):
        """
        Initializes the PositionalEncoding2d with the specified parameters.
        Args:
            dimensions (int): The number of dimensions for the encoding. Must be even.
            max_x (int): The maximum x-coordinate for the encoding.
            max_y (int): The maximum y-coordinate for the encoding.
            device (torch.device): The device to which the encoding tensors will be moved.
            freq (int): Frequency for the encoding. Default is 10000.
        """
        super().__init__()
        if dimensions % 2 != 0:
            raise ValueError("The dimensions must be even")
        
        self.dimensions = dimensions//2

        self.max_x = max_x
        self.max_y = max_y


        self.encodingx = torch.zeros((self.dimensions, max_x)).to(device)
        self.encodingy = torch.zeros((self.dimensions, max_y)).to(device)

        for i in range(self.dimensions):
            for j in range(max_x):
                if i % 2 == 0:
                    self.encodingx[i, j] = torch.sin(torch.tensor(j / freq ** (2 * i / self.dimensions)))
                else:
                    self.encodingx[i, j] = torch.cos(torch.tensor(j / freq ** (2 * i / self.dimensions)))

            for j in range(max_y):
                if i % 2 == 0:
                    self.encodingy[i, j] = torch.sin(torch.tensor(j / freq ** (2 * i / self.dimensions)))
                else:
                    self.encodingy[i, j] = torch.cos(torch.tensor(j / freq ** (2 * i / self.dimensions)))

    def forward(self, inp, x, y):
        encode_x = self.encodingx[:, x]
        encode_y = self.encodingy[:, y]
        encode = torch.cat([encode_x, encode_y], dim=0)
        encode = encode.permute(2, 1, 0)
        return inp + encode

    
class PositionalEncoding3d(nn.Module):
    """
    Positional Encoding for 3D position, such as position in spatial data with an additional sequence dimension.
    This class generates sinusoidal positional encodings for 2D coordinates (x, y) and a sequence position.
    The encoding is designed to be added to input tensors to provide positional information.
    The dimensions of the encoding must be even, and it computes sine and cosine functions
    for each dimension based on the provided frequency.
    """
    def __init__(self, dimensions, max_pos, max_seq, device, freq_pos=50, freq_seq=2, shift_seq_enc=False, rot_seq_enc=False):
        """
        Initializes the PositionalEncoding3d with the specified parameters.
        Args:
            dimensions (int): The number of dimensions for the encoding. Must be even.
            max_pos (int): The maximum position for the encoding.
            max_seq (int): The maximum sequence position for the encoding.
            device (torch.device): The device to which the encoding tensors will be moved.
            freq_pos (int): Frequency for the positional encoding. Default is 50.
            freq_seq (int): Frequency for the sequence encoding. Default is 2.
            shift_seq_enc (bool): If True, shifts the sequence encoding by one position. Default is False.
            rot_seq_enc (bool): If True, flips the sequence encoding. Default is False.
        """
        super().__init__()
        if dimensions % 2 != 0:
            raise ValueError("The dimensions must be even")
        
        self.dimensions_pos = dimensions//2
        self.dimensions_seq = dimensions

        self.max_pos = max_pos
        self.max_seq = max_seq

        self.encoding_pos = torch.zeros((self.dimensions_pos, max_pos)).to(device)
        self.encoding_seq = torch.zeros((self.dimensions_seq, max_seq)).to(device)
        
        for i in range(self.dimensions_pos):
            for j in range(max_pos):
                if i % 2 == 0:
                    self.encoding_pos[i, j] = torch.sin(torch.tensor(j / freq_pos ** (2 * i / self.dimensions_pos)))
                else:
                    self.encoding_pos[i, j] = torch.cos(torch.tensor(j / freq_pos ** (2 * i / self.dimensions_pos)))


        for i in range(self.dimensions_seq):
            for j in range(max_seq):
                if i % 2 == 0:
                    self.encoding_seq[i, j] = torch.sin(torch.tensor(j / freq_seq ** (2 * i / self.dimensions_seq)))
                else:
                    self.encoding_seq[i, j] = torch.cos(torch.tensor(j / freq_seq ** (2 * i / self.dimensions_seq)))

        if shift_seq_enc:
            self.encoding_seq = torch.roll(self.encoding_seq, 1, 0)

        if rot_seq_enc:
            self.encoding_seq = self.encoding_seq.flip(0)

    def forward(self, inp, x, y, seq_pos, seq_pos_tensor=False):
        encode_x = self.encoding_pos[:, x]
        encode_y = self.encoding_pos[:, y]
        encode_seq = self.encoding_seq[:, seq_pos]
        if not seq_pos_tensor:
            encode_seq = encode_seq.unsqueeze(1).unsqueeze(1).repeat(1, inp.size(1), 1)

        # print(encode_x.shape, encode_y.shape, encode_seq.shape) 
        encode = torch.cat([encode_x, encode_y], dim=0) + encode_seq
        encode = encode.permute(2, 1, 0)
        return inp + encode



def extract_patches(img, all_locations, glimpse_size):
    """
    Extracts patches from an image based on specified locations.
    It uses parallelizattion to efficiently perom the extraction of patches 
    when using a batch of images and multiple locations.
    Args:
        img (torch.Tensor): The input image tensor of shape (B, C, H, W),
                            where B is the batch size, C is the number of channels,
                            H is the height, and W is the width.
        all_locations (torch.Tensor): A tensor of shape (B, n, 2)
                                      containing the (x, y) coordinates of the patches to extract.
        glimpse_size (int): The size of the patches to extract. The patches will be of shape (glimpse_size, glimpse_size).  
    """
    x, y = all_locations[:, :, 0], all_locations[:, :, 1]
    num_windows = x.size(1)
    half_glimpse = glimpse_size // 2

    # Get the patch for each window (shape: [B, n, 1, glimpse_size, glimpse_size])
    # Get image dimensions
    B, C, H, W = img.shape
    # print(f"Image shape: {img.shape}")

    # Create a base grid for a patch of size glimpse_size x glimpse_size
    coords = torch.arange(0, glimpse_size, device=img.device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(coords, coords, indexing="ij")  # grid_y: rows, grid_x: cols
    base_grid = torch.stack((grid_x, grid_y), dim=-1)  # shape: (glimpse_size, glimpse_size, 2)
    # print(base_grid.shape)
    # print(grid_y)

    # Compute top-left corner for each patch for each image (x are rows, y are columns)
    # x and y have shape (B, num_windows)
    start_row = x.float() - half_glimpse  # top row coordinate for each patch
    start_col = y.float() - half_glimpse  # left col coordinate for each patch
    # Stack and reorder to (row, col) for grid_sample
    start_coords = torch.stack((start_row, start_col), dim=-1)  # shape: (B, num_windows, 2)
    # print(start_coords.shape)
    # print(start_coords)

    # Create a grid for each patch by adding the base grid offsets
    # Expand base_grid to match (B, num_windows,glimpse_size,glimpse_size,2)
    grid = base_grid.unsqueeze(0).unsqueeze(0) + start_coords.unsqueeze(2).unsqueeze(2)
    # print(grid.shape)
    # print(grid[:, 0, :, :, 0])
    # print(grid[:, 0, :, :, 1])

    # Normalize grid to [-1, 1]. grid_sample expects normalized coordinates in the order: (x, y)
    grid_x_norm = (grid[..., 0] / (W - 1)) * 2 - 1
    grid_y_norm = (grid[..., 1] / (H - 1)) * 2 - 1
    grid_norm = torch.stack((grid_x_norm, grid_y_norm), dim=-1)  # (B, num_windows, glimpse_size, glimpse_size, 2)
    # print(grid_norm[:, 0, :, :, 0])
    # print(grid_norm[:, 0, :, :, 1])

    # Reshape image to (B*4, C, H, W) so that each patch samples from the corresponding image
    image_exp = img.unsqueeze(1).repeat(1, num_windows, 1, 1, 1).reshape(B * num_windows, C, H, W)
    grid_norm = grid_norm.reshape(B * num_windows, glimpse_size, glimpse_size, 2)

    # Sample patches using grid_sample and reshape to (B, 4, C, glimpse_size, glimpse_size)
    patches = torch.nn.functional.grid_sample(image_exp, grid_norm, mode='bilinear', align_corners=False)
    patches = patches.view(B, all_locations.size(1), C, glimpse_size, glimpse_size)

    return patches





def resolve_weights_path(path):
    """
    Resolves a relative weights path against the MODEL_WEIGHTS_PATH environment variable
    (defaults to the current working directory), so that pretrained weights referenced in the
    configs live next to the weights saved during training. Absolute paths are returned unchanged.
    """
    if os.path.isabs(path):
        return path
    return os.path.join(os.environ.get("MODEL_WEIGHTS_PATH", "."), path)
