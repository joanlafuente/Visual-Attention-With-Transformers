import torch
import torch.nn as nn
import math
import random

from Models.CNN_MNIST import CNN_MNIST  
from Models.Modules import PositionalEncoding3d, extract_patches, resolve_weights_path

# from CNN_MNIST import CNN_MNIST  
# from Modules import PositionalEncoding3d
        
class ActionModule(nn.Module):
    def __init__(self, hidden_size, image_size=50, margin=0):
        """
        Initializes the ActionModule for predicting relative movements in a fixed fixation setting.
        Args:
            hidden_size (int): The size of the hidden layer.
            image_size (int): The size of the input image. Default is 50.
            margin (int): The margin to be added to the image size. Default is 0
        """
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.LeakyReLU(),
            nn.Linear(hidden_size, hidden_size//2),
            nn.LeakyReLU(),
        )
        self.mu = nn.Linear(hidden_size//2, 2)
        self.hidden_layer_pos = nn.Linear(hidden_size//2, hidden_size//4)
        self.activation = nn.LeakyReLU()
        self.position_layer = nn.Sequential(nn.Linear(hidden_size//4+2, 2),
                                            nn.Sigmoid())
        self.image_size = image_size
        self.margin = margin

    def position(self, x, used_angle, used_distance):
        """
        Computes the mu of the actions performed and the positions of the 
        fixations based on the hidden layer output and the used angle and distance.
        Args:
            x (torch.Tensor): The hidden layer output of shape (batch_size, seq_len, hidden_size).
            used_angle (torch.Tensor): The used angle of shape (batch_size, seq_len).
            used_distance (torch.Tensor): The used distance of shape (batch_size, seq_len).
        Returns:
            tuple: A tuple containing the mean (mu) and the position (pos).
        """
        x = self.embed(x)
        mu = self.mu(x)
        x = self.activation(self.hidden_layer_pos(x))
        pos = self.position_layer(torch.cat([x, used_distance.unsqueeze(-1), used_angle.unsqueeze(-1)], dim=-1))
        return (mu, pos)
    
    
    def forward(self, embedding):
        embedding = self.embed(embedding)
        mu = self.mu(embedding)
        return mu
    
class Transformer_RelativeMovements_FixedFixations(nn.Module):
    def __init__(self, device, num_layers=1, num_windows=4, hidden_size=128, num_heads=2, num_categories=10, image_size=50, freq_PosEnc=50, freq_SeqEnc=2, cnn_path=None, margin=0, shift_pos_enc_seq=False, rot_seq_enc=False, finetune_cnn=False, keep_track_confidence=False):
        """
        Initializes the Transformer model for predicting relative movements in a fixed fixation setting.
        Args:
            device (torch.device): The device to run the model on.
            num_layers (int): The number of layers in the transformer encoder. Default is 1
            num_windows (int): The number of windows (fixations) to consider. Default is 4
            hidden_size (int): The size of the hidden layer. Default is 128
            num_heads (int): The number of attention heads in the transformer encoder. Default is 2
            num_categories (int): The number of categories for classification. Default is 10
            image_size (int): The size of the input image. Default is 50
            freq_PosEnc (int): The frequency for positional encoding in the x and y dimensions. Default is 50
            freq_SeqEnc (int): The frequency for positional encoding in the sequence dimension. Default is 2
            cnn_path (str): The path to the pre-trained CNN model. Default is None
            margin (int): The margin to be added to the image size. Default is 0
            shift_pos_enc_seq (bool): If True, shifts the sequence encoding by one position. Default is False
            rot_seq_enc (bool): If True, flips the sequence encoding. Default is False
            finetune_cnn (bool): If True, the CNN will be finetuned during training. Default is False
            keep_track_confidence (bool): If True, the model will keep track of the confidence of the classification head. Default is False
        """
        
        super().__init__()
        self.NumLayers = num_layers
        self.num_windows = num_windows
        self.glimpse_size = 10
        self.finetune_cnn = finetune_cnn
        #self.margin = self.glimpse_size * 2
        self.margin = margin
        self.keep_track_confidence = keep_track_confidence

        assert self.glimpse_size % 2 == 0, "Glimpse size must be even"

        self.context = CNN_MNIST()
        if cnn_path.lower() != "none":
            self.context.load_state_dict(torch.load(resolve_weights_path(cnn_path), map_location=device))
        self.context.eval()
        self.context = self.context.FeatureExtractor10

        self.context_projection = nn.Sequential(
            nn.Linear(64, hidden_size),
            nn.LeakyReLU(),
        )

        self.loc = ActionModule(hidden_size, image_size=image_size, margin=margin)

        self.value_pred = nn.Sequential(
            nn.Linear(hidden_size, hidden_size//2),
            nn.LeakyReLU(),
            nn.Linear(hidden_size//2, hidden_size//2),
            nn.LeakyReLU(),
            nn.Linear(hidden_size//2, 1)
        )

        self.positional_encoding = PositionalEncoding3d(hidden_size, image_size+self.margin*2, self.num_windows, device, freq_pos=freq_PosEnc, freq_seq=freq_SeqEnc, shift_seq_enc=shift_pos_enc_seq, rot_seq_enc=rot_seq_enc)

        self.transformer = nn.TransformerEncoder(nn.TransformerEncoderLayer(d_model=hidden_size, nhead=num_heads), num_layers=self.NumLayers)
    
        self.cls_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size//2),
            nn.LeakyReLU(),
            nn.Linear(hidden_size//2, num_categories)
        )

        self.device = device

        self.softplus = nn.Softplus()
        self.sigmoid = nn.Sigmoid()
        self.tanh = nn.Tanh()
        self.softmax = nn.Softmax(dim=2)

    def forward(self, image, std=0.1, classificationEachStep=False, softmaxSampling=False, correct_predictions=None):
        """
        Forward pass of the model.
        Args:
            image (torch.Tensor): The input image of shape (batch_size, channels, height, width).
            std (float or dict): The standard deviation for the angle and distance predictions. If a float, it is used for both angle and distance. If a dict, it should contain "angle" and "distance" keys with corresponding values.
            classificationEachStep (bool): If True, the classification head will be applied at each step. Default is False.
            softmaxSampling (bool): If True, the model will use softmax sampling for the angle and distance predictions. Default is False.
            correct_predictions (torch.Tensor): Optional tensor containing the correct predictions for the angle and distance. If provided, it will be used to compute the loss during training.
        Returns:
            tuple: A tuple containing the following elements:
                - out (torch.Tensor): The output of the classification head.
                - probs (tuple): A tuple containing the angle, standard deviation for angle, distance, and standard deviation for distance predictions.
                - values (torch.Tensor): The predicted values from the value prediction head.
                - actionsDone (torch.Tensor): The actions performed at each step, containing the angle and distance.
                - allLocations (torch.Tensor): The locations of the fixations at each step, containing the x and y coordinates.
                - pos (torch.Tensor): The positions of the fixations based on the hidden layer output and the used angle and distance.              
        """
        if isinstance(std, float) or isinstance(std, int):
            std = {"angle": torch.tensor(std).to(self.device), "distance": torch.tensor(std).to(self.device)}

        assert not softmaxSampling, "SoftmaxSampling is not possible for this model"
        inp = None

        width_image = image.size(2)
        height_image = image.size(3)
        half_glimpse = self.glimpse_size // 2 

        # Adding black padding for the patch extraction
        image = nn.functional.pad(image, (self.margin, self.margin, self.margin, self.margin), mode='constant', value=torch.min(image))

        for i in range(self.num_windows):
            if i != 0:
                with torch.no_grad():
                    RelativeMovement = self.loc(out[-1:, :, :]).squeeze(0)

                angle = self.tanh(RelativeMovement[:, 0]) * math.pi  # [-1, 1] -> [-pi, pi]

                distance = self.sigmoid(RelativeMovement[:, 1])

                # Sampling from the predicted distributions
                angle = angle + torch.randn_like(angle) * std["angle"]
                distance = distance + torch.randn_like(distance) * std["distance"]

                # Clipping the values to the valid range
                angle = torch.clamp(angle, -math.pi, math.pi)  # [-pi, +pi]
                distance = torch.clamp(distance, 0, 1) # [0, 1]

                # print(distance.mean())

                if i == 1:
                    actionsDone = torch.cat([angle.unsqueeze(1), distance.unsqueeze(1)], dim=1).unsqueeze(1)
                else:
                    actionsDone = torch.cat([actionsDone, torch.cat([angle.unsqueeze(1), distance.unsqueeze(1)], dim=1).unsqueeze(1)], dim=1)

                # New positions
                delta_x = distance * torch.cos(angle) * width_image
                delta_y = distance * torch.sin(angle) * height_image

                x = torch.round(x + delta_x.unsqueeze(1)).long()
                y = torch.round(y + delta_y.unsqueeze(1)).long()

                x = torch.clamp(x, half_glimpse, width_image+self.margin*2-half_glimpse) 
                y = torch.clamp(y, half_glimpse, height_image+self.margin*2-half_glimpse)

                # print(width_image+self.margin*2-half_glimpse)
                # print(width_image, self.margin, half_glimpse)
                # print(x.max())
                
                # print(x.size(), y.size(), allLocations.size())
                allLocations = torch.cat([allLocations, torch.cat([x.unsqueeze(1), y.unsqueeze(1)], dim=2)], dim=1)
            else: 
                # At the first step, a location is sampled from a uniform distribution
                x = torch.randint(0+half_glimpse, width_image-half_glimpse, (image.size(0), 1)).to(self.device) + self.margin
                y = torch.randint(0+half_glimpse, height_image-half_glimpse, (image.size(0), 1)).to(self.device) + self.margin

                allLocations = torch.cat([x.unsqueeze(-1), y.unsqueeze(-1)], dim=2)


            patch = extract_patches(image, allLocations[:, -1:, :], self.glimpse_size)
            patch = patch.view(image.size(0), image.size(1), self.glimpse_size, self.glimpse_size) # [batch_size, channels, glimpse_size, glimpse_size]

            if self.finetune_cnn:
                context = self.context(patch.to(self.device)).view(image.size(0), -1)
            else:
                with torch.no_grad():
                    context = self.context(patch.to(self.device)).view(image.size(0), -1)

            if inp is None:
                inp = self.context_projection(context).unsqueeze(0)
                inp = self.positional_encoding(inp, x, y, i)
            else:
                context = self.context_projection(context).unsqueeze(0)
                context = self.positional_encoding(context, x, y, i)
                inp = torch.cat([inp, context], dim=0)

            mask = nn.Transformer.generate_square_subsequent_mask(inp.size(0)).to(self.device)
            if i < (self.num_windows - 1):
                with torch.no_grad():
                    out = self.transformer(inp, mask=mask, is_causal=True)
            else:
                out = self.transformer(inp, mask=mask, is_causal=True)


        out = out.permute(1, 0, 2)
        logits, pos = self.loc.position(out[:, :-1, :], actionsDone[:, :, 0], actionsDone[:, :, 1])
        angle = self.tanh(logits[:, :, 0]) * math.pi  # [-1, 1] -> [-pi, pi]
        
        distance = self.sigmoid(logits[:, :, 1])

        probs = (angle, std["angle"].to(self.device), distance, std["distance"].to(self.device))

        values = self.value_pred(out[:, :-1, :]).squeeze(2)
        
        if self.keep_track_confidence:
            probs = (angle, std["angle"].to(self.device), distance, std["distance"].to(self.device), self.softmax(self.cls_head(out)))
        else:
            probs = (angle, std["angle"].to(self.device), distance, std["distance"].to(self.device))
        
        if classificationEachStep:
            out = self.cls_head(out)
        else:
            out = self.cls_head(out[:, -1, :]).squeeze(1)

        return out, probs, values, actionsDone, allLocations, pos
    
    def forward_classifier_pretrain(self, image, coordinates, correct_fixations=True, classificationEachStep=False, idx=None):
        """
        Forward pass of the model for pretraining the classification head.
        Args:
            image (torch.Tensor): The input image of shape (batch_size, channels, height, width).
            coordinates (torch.Tensor): The coordinates of the fixations of shape (batch_size, num_windows, 2).
            correct_fixations (bool): If True, the fixations will be corrected to be in a square shape. Default is True.
            classificationEachStep (bool): If True, the classification head will be applied at each step. Default is False.
            idx (int): The index of the image in the batch, used for debugging purposes. Default is None.
        Returns:
            tuple: A tuple containing the following elements:
                - all_locations (torch.Tensor): The locations of the fixations at each step, containing the x and y coordinates.
                - out (torch.Tensor): The output of the classification head.    
        """
        assert self.num_windows == 4, "The pretraining step is only available for 4 fixations"

        inp = None
        half_glimpse = self.glimpse_size // 2 

        width_image = image.size(2)
        height_image = image.size(3)

        # Number coordinates
        central_x = coordinates[:, 0].unsqueeze(1)
        central_y = coordinates[:, 1].unsqueeze(1) 

        if correct_fixations:
            central_x += self.margin
            central_y += self.margin

            fixations_shape = random.choice(["square", "diagonal_l", "diagonal_r", "horizontal", "vertical"])

            if fixations_shape == "square":
                x = torch.stack([central_x-half_glimpse, central_x-half_glimpse, central_x+half_glimpse, central_x+half_glimpse], dim=1)
                y = torch.stack([central_y-half_glimpse, central_y+half_glimpse, central_y-half_glimpse, central_y+half_glimpse], dim=1)
                all_locations = torch.cat([x, y], dim=2)

            elif fixations_shape == "diagonal_l":
                x = torch.stack([central_x-2*half_glimpse//2, central_x-half_glimpse//2, central_x+half_glimpse//2, central_x+2*half_glimpse//2], dim=1)
                y = torch.stack([central_y-2*half_glimpse//2, central_y-half_glimpse//2, central_y+half_glimpse//2, central_y+2*half_glimpse//2], dim=1)
                all_locations = torch.cat([x, y], dim=2)
            elif fixations_shape == "diagonal_r":
                x = torch.stack([central_x-2*half_glimpse//2, central_x-half_glimpse//2, central_x+half_glimpse//2, central_x+2*half_glimpse//2], dim=1)
                y = torch.stack([central_y+2*half_glimpse//2, central_y+half_glimpse//2, central_y-half_glimpse//2, central_y-2*half_glimpse//2], dim=1)
                all_locations = torch.cat([x, y], dim=2)
            elif fixations_shape == "horizontal":
                x = torch.stack([central_x-2*half_glimpse, central_x-half_glimpse, central_x+half_glimpse, central_x+2*half_glimpse], dim=1)
                y = torch.stack([central_y, central_y, central_y, central_y], dim=1)
                all_locations = torch.cat([x, y], dim=2)
            elif fixations_shape == "vertical":
                x = torch.stack([central_x, central_x, central_x, central_x], dim=1)
                y = torch.stack([central_y-2*half_glimpse, central_y-half_glimpse, central_y+half_glimpse, central_y+2*half_glimpse], dim=1)
                all_locations = torch.cat([x, y], dim=2)
                
            # Shuffle the fixations
            all_locations = all_locations[:, torch.randperm(4), :]
        else:   
            # The informative region is a boolean mask that indicates the informative region of the image (A 25x25 square arround the coordinates, if the fixations are 10x10)
            non_informative_region = torch.ones(image.size(0), 1, width_image, height_image, device=self.device)
            safe_margin = self.glimpse_size + half_glimpse
            central_x_int = central_x.long().view(-1, 1, 1)
            central_y_int = central_y.long().view(-1, 1, 1)
            rows = torch.arange(width_image, device=self.device).view(1, width_image, 1)
            cols = torch.arange(height_image, device=self.device).view(1, 1, height_image)
            mask = ((rows >= (central_y_int - safe_margin)) & (rows < (central_y_int + safe_margin)) &
                    (cols >= (central_x_int - safe_margin)) & (cols < (central_x_int + safe_margin)))
            non_informative_region[mask.unsqueeze(1)] = 0

            # Assert there is some 0 in non_informative_region
            # print(non_informative_region[0, 0, :, :].min())

            # Random matrix of the shepe of non_informative_region
            random_matrix = torch.rand_like(non_informative_region)

            sampling = non_informative_region * random_matrix

            # Get the maximum x coordinate of each column
            y = torch.argmax(sampling, dim=2).squeeze(1).cpu()
           
            # Sample 4 random rows
            x = torch.randint(0, width_image, (image.size(0), 4))
            y = y.gather(1, x).unsqueeze(2)
            x = x.unsqueeze(2)

            # import matplotlib.pyplot as plt
            # plt.imshow(sampling[0, 0, :, :].detach().cpu())
            # # Add colorbar
            # plt.colorbar()
            # # Add the position of the fixations
            # for i in range(4):
            #     plt.scatter(x[0, i, 0].detach().cpu(), y[0, i, 0].detach().cpu(), c='r')
            # plt.savefig(f"sampling_{idx}.png")
    
            # print(x.size(), y.size())

            all_locations = torch.cat([x, y], dim=2) + self.margin

            all_locations = all_locations[:, torch.randperm(4), :]


        all_locations = all_locations.to(self.device)
        # Adding black padding for the patch extraction
        image = nn.functional.pad(image, (self.margin, self.margin, self.margin, self.margin), mode='constant', value=torch.min(image))
        B = image.size(0)
        C = image.size(1)
        half_glimpse = self.glimpse_size // 2

        all_locations = torch.clamp(all_locations.float(), half_glimpse, width_image + self.margin*2 - half_glimpse).long()

        patches = extract_patches(image, all_locations, self.glimpse_size)

        # Process patches through CNN (vectorized over batch and windows)
        patches = patches.view(B * self.num_windows, C, self.glimpse_size, self.glimpse_size)
        if self.finetune_cnn:
            context = self.context(patches.to(self.device)).view(B * self.num_windows, -1)
        else:
            with torch.no_grad():
                context = self.context(patches.to(self.device)).view(B * self.num_windows, -1)

        context = self.context_projection(context)  # shape: [B*n, hidden_size]
        context = context.view(B, self.num_windows, -1)

        # Positional encoding: pass the full tensor and a tensor with window indices
        window_tensor = torch.arange(self.num_windows, device=self.device).unsqueeze(0).repeat(B, 1).to(device=self.device)
        x = all_locations[:, :, 0]
        y = all_locations[:, :, 1]
        inp = context.permute(1, 0, 2)
        # print(x.size(), y.size(), window_tensor.size(), inp.size())
        inp = self.positional_encoding(inp, x, y, window_tensor, seq_pos_tensor=True)

        mask = nn.Transformer.generate_square_subsequent_mask(inp.size(0)).to(self.device)
        out = self.transformer(inp, mask=mask, is_causal=True)

        out = out.permute(1, 0, 2)
        if classificationEachStep:
            out = self.cls_head(out)
        else:
            out = self.cls_head(out[:, -1, :]).squeeze(1)

        return all_locations, out


    def forward_distillation(self, image, locations):
        half_glimpse = self.glimpse_size // 2
        height_image = image.size(2)
        width_image = image.size(3)
        inp = None
        # Adding black padding for the patch extraction
        image = nn.functional.pad(image, (self.margin, self.margin, self.margin, self.margin), mode='constant', value=torch.min(image))
        for i in range(self.num_windows):
            x, y = locations[:, i, 0].unsqueeze(1), locations[:, i, 1].unsqueeze(1)
            x = torch.clamp(x, half_glimpse, width_image+self.margin*2-half_glimpse).unsqueeze(2)
            y = torch.clamp(y, half_glimpse, height_image+self.margin*2-half_glimpse).unsqueeze(2)


            patch = extract_patches(image, torch.cat([x, y], dim=2), self.glimpse_size)

            if self.finetune_cnn:
                context = self.context(patch.to(self.device)).view(image.size(0), -1)
            else:
                with torch.no_grad():
                    context = self.context(patch.to(self.device)).view(image.size(0), -1)

            if inp is None:
                inp = self.context_projection(context).unsqueeze(0)
                inp = self.positional_encoding(inp, x, y, i)
            else:
                context = self.context_projection(context).unsqueeze(0)
                context = self.positional_encoding(context, x, y, i)
                inp = torch.cat([inp, context], dim=0)

        mask = nn.Transformer.generate_square_subsequent_mask(inp.size(0)).to(self.device)
        out = self.transformer(inp, mask=mask, is_causal=True)

        out = out.permute(1, 0, 2)
        out = self.cls_head(out[:, -1, :]).squeeze(1)

        return out
    
    def load_state_dict(self, state_dict, strict = True, assign = False):
        """
        Custom load_state_dict method to handle the state dictionary for the model.
        This method ensures that the state dictionary is compatible with the current model's state.
        """
        print("custom load_state_dict called")
        copy_dict = state_dict.copy()
        current_state_dict = self.state_dict()


        for name, param in copy_dict.items():
            # If the parameter is not the current state dict but in state_dict, we remove it from the state dict
            if name not in current_state_dict:
                print(f"Removing {name} from the state dict provided")
                state_dict.pop(name)

            if ("loc.mu" in name) or ("loc.hidden_layer_pos" in name):
                new_shape = state_dict[name].shape
                old_shape = current_state_dict[name].shape
                if new_shape != old_shape:
                    print(f"Shape mismatch for {name}: {new_shape} != {old_shape}. Resizing to match current state dict.")
                    print("updating", name, "to match the current model shape")
                    state_dict[name] = current_state_dict[name]

                
        for name, param in current_state_dict.items():
            # If the parameter is in the current state dict but not in state_dict, add it to the state dict
            if name not in state_dict:
                print(f"Adding {name} to the state dict")
                state_dict[name] = param

        return super().load_state_dict(state_dict, strict, assign)
    
    def freeze_classifier(self):
        for param in self.cls_head.parameters():
            param.requires_grad = False

    def freeze_pretrained_weights(self):
        # Freeze the entire model weights except the ActionModule
        for param in self.parameters():
            param.requires_grad = False

        for param in self.loc.parameters():
            param.requires_grad = True

    def unfreeze_pretrained_weights(self):
        # Unfreeze the entire model weights
        for param in self.parameters():
            param.requires_grad = True

    def freeze_policy(self):
        # Freeze the entire model weights except the classification head
        for param in self.parameters():
            param.requires_grad = False

        for param in self.cls_head.parameters():
            param.requires_grad = True

    def unfreeze_model(self):
        # Unfreeze the entire model weights
        for param in self.parameters():
            param.requires_grad = True
