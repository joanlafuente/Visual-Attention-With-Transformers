import torch
import torch.nn as nn
import math
import random

from Models.CNN_MNIST import CNN_MNIST  
from Models.Modules import PositionalEncoding3d, extract_patches

# from CNN_MNIST import CNN_MNIST  
# from Modules import PositionalEncoding3d, extract_patches
        
class ActionModule(nn.Module):
    def __init__(self, hidden_size, image_size=50, margin=0):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.LeakyReLU(),
            nn.Linear(hidden_size, hidden_size//2),
            nn.LeakyReLU(),
            nn.Linear(hidden_size//2, hidden_size//2),
            nn.LeakyReLU(),
        )

        self.mu = nn.Linear(hidden_size//2+2, 2) # Angle (1), Distance (1) 
        self.stop = nn.Linear(hidden_size//2+2, 3) # Continue/Classify/There is no answer (3)

        self.hidden_layer_pos = nn.Linear(hidden_size//2+2, hidden_size//4)
        self.activation = nn.LeakyReLU()
        self.position_layer = nn.Sequential(nn.Linear(hidden_size//4+2, 2),
                                            nn.Sigmoid())
        self.image_size = image_size
        self.margin = margin

    def position(self, x, used_angle, used_distance, used_positions_x, used_positions_y):
        used_positions_x = ((used_positions_x.float()-self.margin) / self.image_size).unsqueeze(2)
        used_positions_y = ((used_positions_y.float()-self.margin) / self.image_size).unsqueeze(2)

        embed = self.embed(x)
        embed = torch.cat([embed, used_positions_x, used_positions_y], dim=2)
        mu = self.mu(embed)
        stop = self.stop(embed)

        # print(embed[:, :-1, :].size(), used_distance.unsqueeze(-1).size(), used_angle.unsqueeze(-1).size())
        embed_pos = self.activation(self.hidden_layer_pos(embed[:, :-1, :]))
        embed_pos = torch.cat([embed_pos, used_distance.unsqueeze(-1), used_angle.unsqueeze(-1)], dim=-1)
        # print(embed_pos.size())
        pos = self.position_layer(embed_pos)
        return (torch.cat([mu, stop], dim=-1), pos)
    
    
    def forward(self, embedding, current_x, current_y):
        current_x = ((current_x.float()-self.margin) / self.image_size)
        current_y = ((current_y.float()-self.margin) / self.image_size)

        embedding = self.embed(embedding)
        embedding = torch.cat([embedding, current_x.float(), current_y.float()], dim=-1)
        # print(embedding.size(), current_x.size(), current_y.size()) 
        mu = self.mu(embedding) # [batch_size, num_windows, 2+1]
        stop = self.stop(embedding) # [batch_size, num_windows, 3]
        return torch.cat([mu, stop], dim=-1)  # [batch_size, num_windows, 2+1+3]
    
class Transformer_A2C_RelativeMovements_Snapshot(nn.Module):
    def __init__(self, device, num_layers=1, num_windows=4, hidden_size=128, num_heads=2, num_categories=10, image_size=50, freq_PosEnc=50, 
                 freq_SeqEnc=2, margin=0, shift_pos_enc_seq=False, rot_seq_enc=False, keep_track_first_classification_with_confidence=False, 
                 keep_track_first_correct_classification=False, threshold_classification=None, keep_track_confidence=False, independent_cnn_snapshot=True):
        """
        Args:
            device (torch.device): The device in which the model will be executed on (e.g., 'cpu' or 'cuda').
            num_layers (int): Number of layers in the Transformer encoder.
            num_windows (int): Number of glimpses or fixations the model will take.
            hidden_size (int): Size of the hidden layers in the Transformer and other modules.
            num_heads (int): Number of attention heads in the Transformer encoder.
            num_categories (int): Number of output categories for classification.
            image_size (int): Size of the input image (assumed to be square).
            freq_PosEnc (int): Frequency for positional encoding in the spatial domain (x, y).
            freq_SeqEnc (int): Frequency for positional encoding in the sequential domain (Seq lenght).
            margin (int): Margin for padding around the image.
            shift_pos_enc_seq (bool): Whether to shift positional encoding one position.
            rot_seq_enc (bool): Whether to apply rotation to sequential positional encoding.
            keep_track_first_classification_with_confidence (bool): Whether to track the first classification with confidence above a threshold.
            keep_track_first_correct_classification (bool): Whether to track the first correct classification with confidence above a threshold.
            threshold_classification (float or None): Confidence threshold for classification tracking.
            keep_track_confidence (bool): Whether to keep track of classification confidence for all fixations.
            independent_cnn_snapshot (bool): If True, uses a different CNN for the snapshot context. If False, uses the same CNN as the context.
        """

        super().__init__()
        self.NumLayers = num_layers
        self.num_windows = num_windows
        self.glimpse_size = 10
        self.margin = margin
        self.keep_track_confidence = keep_track_confidence
        self.independent_cnn_snapshot = independent_cnn_snapshot  # If True, uses a different CNN for the snapshot context

        self.keep_track_first_classification_with_confidence = keep_track_first_classification_with_confidence
        self.keep_track_first_correct_classification = keep_track_first_correct_classification
        self.threshold_classification = threshold_classification


        # Ensuring valid input parameters
        if self.keep_track_first_classification_with_confidence:
            assert self.threshold_classification is not None, "threshold_classification must be set if keep_track_first_classification_with_confidence is set"
            assert self.keep_track_first_correct_classification == False, "keep_track_first_correct_classification cannot be set if keep_track_first_classification_with_confidence is set"

        if self.keep_track_first_correct_classification:
            assert self.threshold_classification is not None, "threshold_classification must be set if keep_track_first_correct_classification is set"
            assert self.keep_track_first_classification_with_confidence == False, "keep_track_first_classification_with_confidence cannot be set if keep_track_first_correct_classification is set"

        assert self.glimpse_size % 2 == 0, "Glimpse size must be even"


        self.context = nn.Sequential(
            nn.Conv2d(3, 3, 3, 1, 0),
            nn.ReLU(),
            nn.Conv2d(3, 16, 3, 1, 0),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, 1, 0),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, 1, 0),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        if self.independent_cnn_snapshot:
            self.snapshot_context = nn.Sequential(
            nn.Conv2d(1, 3, 3, 1, 0),
            nn.ReLU(),
            nn.Conv2d(3, 16, 3, 1, 0),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, 1, 0),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, 1, 0),
            nn.ReLU(),
            nn.MaxPool2d(2),
            )
        else:
            self.snapshot_context = self.context

        self.context_projection = nn.Sequential(
            nn.Linear(64, hidden_size),
            nn.LeakyReLU(),
        )
        self.snapshot_context_projection = nn.Sequential(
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
    
        self.color_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size//2),
            nn.LeakyReLU(),
            nn.Linear(hidden_size//2, 2),  # Assuming 2 posible colors red, green
        )

        self.device = device

        self.softplus = nn.Softplus()
        self.sigmoid = nn.Sigmoid()
        self.tanh = nn.Tanh()
        self.softmax = nn.Softmax(dim=2)

    def forward(self, image, low_res_img, std=0.1, classificationEachStep=False, softmaxSampling=False, correct_predictions=None):
        """
        Forward pass of the Transformer-based model for relative movements and stop prediction.
        Args:
            image (torch.Tensor): Input image tensor of shape [batch_size, channels, height, width].
            low_res_img (torch.Tensor): Low resolution image tensor of shape [batch_size, channels, height, width].
            std (float or dict, optional): Standard deviation for sampling angle and distance. 
                If a float or int is provided, it will be converted to a dictionary with keys "angle" and "distance".
                Defaults to 0.1.
            classificationEachStep (bool, optional): If True, returns classification logits for each fixation step.
                If False, returns classification logits only at the step where the model decides to stop. Defaults to False.
            softmaxSampling (bool, optional): If True, enables softmax sampling for action selection. 
                This is not supported for this model and will raise an assertion error if set to True. Defaults to False.
            correct_predictions (torch.Tensor, optional): Ground truth labels for classification, used for tracking 
                the first correct classification step. Required if `keep_track_first_correct_classification` is enabled.
        Returns:
            tuple: A tuple containing:
                - out (torch.Tensor): Classification logits. Shape depends on `classificationEachStep`.
                - probs (dict): Dictionary containing probabilities and related information:
                    - "angle": Predicted angles with gradients.
                    - "distance": Predicted distances with gradients.
                    - "angle_std": Standard deviation used for angle sampling.
                    - "distance_std": Standard deviation used for distance sampling.
                    - "action_stop": Probabilities for stop action.
                    - "action_stop_no_prob": Raw logits for stop action.
                    - "confidence_classification_all_fixations" (optional): Confidence scores for classification at each fixation step.
                - values (torch.Tensor): Predicted state values for reinforcement learning. Shape: [batch_size, num_windows].
                - actionsDone (torch.Tensor): Actions performed at each fixation step, including angle, distance, and stop action.
                - allLocations (torch.Tensor): Predicted fixation locations for all steps.
                - pos (torch.Tensor): Predicted positions with gradients for all fixations.
                - info_action_stop (dict): Information related to stop action:
                    - "mask_locations": Mask indicating valid locations for each step.
                    - "index_stop": Index of the step where the model decided to stop for each sequence.
                    - "classification_info" (optional): Step index where a specific classification condition was met.
                    - "condition_met" (optional): Boolean mask indicating sequences where the classification condition was met.
        """


        # Converting Std given to a dictionary if it is not
        if isinstance(std, float) or isinstance(std, int):
            std = {"angle": torch.tensor(std).to(self.device), "distance": torch.tensor(std).to(self.device)}

        assert not softmaxSampling, "SoftmaxSampling is not possible for this model"

        width_image = image.size(2)
        height_image = image.size(3)
        half_glimpse = self.glimpse_size // 2 

        # Adding black padding for the patch extraction
        image = nn.functional.pad(image, (self.margin, self.margin, self.margin, self.margin), mode='constant', value=torch.min(image))

        # Initalizing required variables
        idx_stop = torch.ones((image.size(0),), device=self.device).long() * (self.num_windows-1) # Stop index for each batch
        live_sequences = torch.ones((image.size(0),), device=self.device).bool() # Keep track of the sequences that have been stopped
        mask_locations = torch.zeros((image.size(0), self.num_windows+2), device=self.device).bool() # Mask for the locations once the agent stops


        # Assuming x, y cordinates at the center of the image for the low resolution image
        x = torch.zeros(image.size(0), 1).to(self.device) + self.margin + width_image // 2
        y = torch.zeros(image.size(0), 1).to(self.device) + self.margin + height_image // 2

        allLocations = torch.cat([x.unsqueeze(-1), y.unsqueeze(-1)], dim=2)

        if self.keep_track_first_classification_with_confidence or self.keep_track_first_correct_classification:
            classification_info = torch.ones((image.size(0),), device=self.device).long() * (self.num_windows-1) # First classifciation in whcih the condition was met, it is initialized to the last index
            condition_met = torch.ones((image.size(0),), device=self.device).bool() # Keep track of the sequences that have met the condition    


        inp = self.snapshot_context(low_res_img).squeeze(-1).squeeze(-1)  # [batch_size, hidden_size]
        inp = self.snapshot_context_projection(inp).unsqueeze(0)  # [1, batch_size, hidden_size]
        
        # Iteration over the maximum number of fixations
        for i in range(self.num_windows+1):
            # Transformer forward pass (Only uses gradients at the last step)
            mask = nn.Transformer.generate_square_subsequent_mask(inp.size(0)).to(self.device)
            if i < self.num_windows:
                with torch.no_grad():
                    out = self.transformer(inp, mask=mask, is_causal=True)
            else:
                out = self.transformer(inp, mask=mask, is_causal=True)

            # Predicting the action to perform
            with torch.no_grad():
                CompleteAction = self.loc(out[-1:, :, :], allLocations[:, -1:, 0].unsqueeze(0), allLocations[:, -1:, 1].unsqueeze(0)).squeeze(0)

            # Deciding if we continue looking at more fixations, sampling from the predicted softmax distribution
            pred = self.softmax(CompleteAction[:, 2:].unsqueeze(1)).squeeze(1) 
            if self.training:
                action = torch.distributions.Categorical(pred).sample() # [B,]
            else:
                action = torch.argmax(pred, dim=1) # [B,]

            action2save = action.clone()
            action = action[live_sequences] # [B,]

            stopped_sequences = (action == 1) | (action == 2) # [B,] (True if the sequence is stopped)

            # If the action was to stop, we update index if it is the first time
            idx_stop[live_sequences] = torch.where(stopped_sequences, i, idx_stop[live_sequences])
            # Update the sequences that have been stopped
            live_sequences[live_sequences.clone()] = torch.where(stopped_sequences, False, live_sequences[live_sequences])
            # Update the mask fr actions of the next step
            mask_locations[:, i+1] = ~live_sequences.clone()

            # Converting output values to angle (Radians) and distance [0,1]
            angle = self.tanh(CompleteAction[:, 0]) * math.pi  # [-pi, +pi]

            distance = self.sigmoid(CompleteAction[:, 1])

            # Sampling from the predicted distributions
            angle = angle + torch.randn_like(angle) * std["angle"]
            distance = distance + torch.randn_like(distance) * std["distance"]

            # Clipping the values to the valid range
            angle = torch.clamp(angle, -math.pi, math.pi)  # [-pi, +pi]
            distance = torch.clamp(distance, 0, 1) # [0, 1]

            # Storing actions done
            if i == 0:
                actionsDone = torch.cat([angle.unsqueeze(1), distance.unsqueeze(1), action2save.unsqueeze(1)], dim=1).unsqueeze(1)
            else:
                actionsDone = torch.cat([actionsDone, torch.cat([angle.unsqueeze(1), distance.unsqueeze(1), action2save.unsqueeze(1)], dim=1).unsqueeze(1)], dim=1)

            # Tracking clasification
            if self.keep_track_first_classification_with_confidence or self.keep_track_first_correct_classification:
                cls_pred = self.softmax(self.cls_head(out[-1:, :, :])).squeeze(0)
                max_confidence, cls_pred = torch.max(cls_pred, dim=1)
                # print(max_confidence > self.threshold_classification)

                if self.keep_track_first_classification_with_confidence:
                    # If the confidence is greater than the threshold and it is the first time we save the index
                    classification_info[condition_met] = torch.where(max_confidence[condition_met] > self.threshold_classification, i, classification_info[condition_met])

                    condition_met[condition_met.clone()] = torch.where(max_confidence[condition_met] > self.threshold_classification, False, condition_met[condition_met])
                else:
                    # If the classification is correct, the confidence is greater than the threshold, and it is the first time we save the index
                    classification_info[condition_met] = torch.where((cls_pred[condition_met] == correct_predictions[condition_met]) \
                                                                        & (max_confidence[condition_met] > self.threshold_classification), i, classification_info[condition_met]) 
                    
                    condition_met[condition_met.clone()] = torch.where((cls_pred[condition_met] == correct_predictions[condition_met]) \
                                                                        & (max_confidence[condition_met] > self.threshold_classification), False, condition_met[condition_met])

            if i != self.num_windows:
                # Computing new positions
                delta_x = distance * torch.cos(angle) * width_image
                delta_y = distance * torch.sin(angle) * height_image

                x = torch.round(x + delta_x.unsqueeze(1)).long()
                y = torch.round(y + delta_y.unsqueeze(1)).long()

                x = torch.clamp(x, half_glimpse, width_image+self.margin*2-half_glimpse) 
                y = torch.clamp(y, half_glimpse, height_image+self.margin*2-half_glimpse)

                # Storing new position
                allLocations = torch.cat([allLocations, torch.cat([x.unsqueeze(1), y.unsqueeze(1)], dim=2)], dim=1)

                # Patch extraction
                patch = extract_patches(image, allLocations[:, -1:, :], self.glimpse_size)
                patch = patch.view(image.size(0), image.size(1), self.glimpse_size, self.glimpse_size) # [batch_size, channels, glimpse_size, glimpse_size]

                context = self.context(patch.to(self.device)).view(image.size(0), -1)


                # Projecting CNN features to the hidden dimensionality and adding the positional encoding
                context = self.context_projection(context).unsqueeze(0)
                context = self.positional_encoding(context, x, y, i-1)
                inp = torch.cat([inp, context], dim=0)

        out = out.permute(1, 0, 2)

        # Getting logits of actions done (logits) and positions predicted (pos) for all fixations
        logits, pos = self.loc.position(out[:, :, :], actionsDone[:, :-1, 0], actionsDone[:, :-1, 1], allLocations[:, :, 0], allLocations[:, :, 1])
        # Angle with gradients
        angle = self.tanh(logits[:, :, 0]) * math.pi  # [-pi, +pi]

        # Distance with gradients
        distance = self.sigmoid(logits[:, :, 1])

        # Stop action with gradients
        stop_pred = logits[:, :, 2:]


        # Storing action probabilities
        probs = {"angle": angle, "distance": distance, "angle_std": std["angle"].to(self.device),
                "distance_std": std["distance"].to(self.device), "action_stop":self.softmax(stop_pred), 
                "action_stop_no_prob": stop_pred}
        
        # State values
        values = self.value_pred(out).squeeze(2)
        
        # Classification head for all fixations
        out = self.color_head(out)

        # Traking confidence at each step
        if self.keep_track_confidence:
            probs["confidence_classification_all_fixations"] = self.softmax(out)

        # If we do not want the classfication done at each fixation we select the classification done when the model stopped
        if not classificationEachStep:
            out = out[torch.arange(out.size(0)), idx_stop, :]

        # Stop action information
        info_action_stop = {"mask_locations": mask_locations.bool(), "index_stop": idx_stop}
        if self.keep_track_first_classification_with_confidence or self.keep_track_first_correct_classification:
            info_action_stop["classification_info"] = classification_info
            info_action_stop["condition_met"] = ~condition_met

        return out, probs, values, actionsDone, allLocations, pos, info_action_stop
        
    def forward_puzzle_pretrain(self, image, low_res_image, info, num_fixations_puzzle=4, num_fixations_target_in_puzzle=1, 
                                            num_fixations_per_piece=1, num_posible_pieces=2):
        bs = image.size(0)
        width_image = image.size(2)
        height_image = image.size(3)

        # Puzzle mask location
        top_left_x_puzzle, top_left_y_puzzle = info['puzzle']['location'][0], info['puzzle']['location'][1]
        bottom_right_x_puzzle, bottom_right_y_puzzle = top_left_x_puzzle + info['puzzle']['size'][0], top_left_y_puzzle + info['puzzle']['size'][1]
        mask_puzzle = self.gen_mask(batch_size=bs, height=height_image, witdh=width_image,
                                    top_left_x=top_left_x_puzzle, top_left_y=top_left_y_puzzle,
                                    bottom_right_x=bottom_right_x_puzzle, bottom_right_y=bottom_right_y_puzzle)
        all_locations_puzzle = self.sample_mask_locations(mask_puzzle, bs, num_samples=num_fixations_puzzle)

        # Target piece mask location
        top_left_x_target, top_left_y_target = info['target']['location_in_puzzle'][0] - info['target']['size'][0]//2, info['target']['location_in_puzzle'][1] - info['target']['size'][1]//2 
        top_left_x_target += info['puzzle']['location'][0]
        top_left_y_target += info['puzzle']['location'][1]
        
        bottom_right_x_target, bottom_right_y_target = top_left_x_target + info['target']['size'][0]//2, top_left_y_target + info['target']['size'][1]//2
        
        mask_target = self.gen_mask(batch_size=bs, height=height_image, witdh=width_image,
                                    top_left_x=top_left_x_target, top_left_y=top_left_y_target,
                                    bottom_right_x=bottom_right_x_target, bottom_right_y=bottom_right_y_target)
        all_locations_target = self.sample_mask_locations(mask_target, bs, num_samples=num_fixations_target_in_puzzle)


        dict_pieces_locs = {}

        posible_pieces = list(range(num_posible_pieces))
        random.shuffle(posible_pieces)
        # idx = 0
        # stop_episodes_step = torch.zeros((bs,), device=image.device, dtype=torch.bool)
        for i in posible_pieces:
            # Mask for the piece
            top_left_x_piece, top_left_y_piece = info['pieces'][i]['location'][0] - info['pieces'][i]['size'][0]//2, info['pieces'][i]['location'][1] - info['pieces'][i]['size'][1]//2
            bottom_right_x_piece, bottom_right_y_piece = top_left_x_piece + info['pieces'][i]['size'][0]//2, top_left_y_piece + info['pieces'][i]['size'][1]//2
            mask_piece = self.gen_mask(batch_size=bs, height=height_image, witdh=width_image,
                                        top_left_x=top_left_x_piece, top_left_y=top_left_y_piece,
                                        bottom_right_x=bottom_right_x_piece, bottom_right_y=bottom_right_y_piece)
            dict_pieces_locs[i] = self.sample_mask_locations(mask_piece, bs, num_samples=num_fixations_per_piece)
            # locs = self.sample_mask_locations(mask_piece, bs, num_samples=num_fixations_per_piece)
            # locs[stop_episodes_step == 1] = self.sample_mask_locations(mask_piece[stop_episodes_step == 1], stop_episodes_step.sum(), num_samples=1)
            # dict_pieces_locs[i] = locs

            # if idx == 0:
            #     # Check the episodes that can be stopped
            #     stop_episodes_step = torch.tensor(info["target"]["locations"] != None) & torch.tensor(info["target"]["idxs"] == i)

            # idx += 1


        # Concatenate all locations
        all_locations = torch.cat([all_locations_puzzle, all_locations_target], dim=1) # [batch_size, seq_len, 2]
        # Shuffle the locations seen until now
        permuted_indices = torch.randperm(all_locations.size(1), device="cpu")
        all_locations = all_locations[:, permuted_indices, :]  # [batch_size, seq_len, 2]

        # Random permutation of the pieces locations order
        list_pieces_order = list(dict_pieces_locs.keys())
        random.shuffle(list_pieces_order)
        for i in list_pieces_order:
            # Concatenate the locations of the pieces in the order of the random permutation
            all_locations = torch.cat([all_locations, dict_pieces_locs[i]], dim=1)

        all_locations = all_locations + self.margin  # [batch_size, num_windows, 2]

        _, classification_colors = self.extract_fixations_and_forward_transformer(image, low_res_image, all_locations)

        # Initial position is the image center
        initial_x = torch.tensor([(width_image + self.margin * 2) // 2] * bs, device=self.device)
        initial_y = torch.tensor([(height_image + self.margin * 2) // 2] * bs, device=self.device)
        intial_pos = torch.stack([initial_x, initial_y], dim=1).unsqueeze(1)  # [B, 1, 2]
        all_locations = torch.cat([intial_pos, all_locations.to(self.device)], dim=1)  # [B, num_windows+1, 2]

        # classification_stop = self.loc(out[:, :-1, :], all_locations[:, :, 0].unsqueeze(-1), all_locations[:, :, 1].unsqueeze(-1)) # [batch_size, num_windows, 2+1+3]
        # classification_stop = classification_stop[:, :-1, -3:]  # Remove the angle and distance predictions, keep only the stop signal

        return all_locations, classification_colors# , classification_stop

    def forward_pretrain(self, image, low_res_image, info, prob_distractor_out_puzzle=0.5, 
                                num_fixations_per_piece=1, num_posible_pieces=2, num_fixations=6):


        # import matplotlib.pyplot as plt
        # print("Low resolution image shape:", low_res_image.size())
        # plt.imsave("low_res_image.png", low_res_image[0, 0, :, :].cpu().numpy())
        
        image = image.permute(0, 2, 3, 1)  # [batch_size, height, width, channels]
        all_locations, classification_stop_gt = self.extract_locations_pretrain(image, info, num_fixations=num_fixations,
                                                                                num_pieces=num_posible_pieces, prob_black_region=prob_distractor_out_puzzle,
                                                                                num_samples_per_piece=num_fixations_per_piece)
        
        image = image.permute(0, 3, 1, 2)  # [batch_size, channels, height, width]
        # Extract fixations and forward through the transformer
        out, classification_colors = self.extract_fixations_and_forward_transformer(image, low_res_image, all_locations, all_color_predictions=True)


        # Initial position is the image center (Position used as low resolution image positions)
        initial_x = torch.tensor([(image.size(2) + self.margin * 2) // 2] * image.size(0), device=self.device)
        initial_y = torch.tensor([(image.size(3) + self.margin * 2) // 2] * image.size(0), device=self.device)
        intial_pos = torch.stack([initial_x, initial_y], dim=1).unsqueeze(1)  # [B, 1, 2]
        all_locations = torch.cat([intial_pos, all_locations.to(self.device)], dim=1)  # [B, num_windows+1, 2]

        stop_gt_first_step = torch.zeros((image.size(0), 1), device=image.device)  # [batch_size, 1, 3] (0 - Continue, 1-Classify, 2-No answer)
        classification_stop_gt = torch.cat([stop_gt_first_step, classification_stop_gt], dim=1)  # [batch_size, num_windows+1, 3]

        classification_stop = self.loc(out, all_locations[:, :, 0].unsqueeze(-1), all_locations[:, :, 1].unsqueeze(-1)) # [batch_size, num_windows, 2+1+3]
        classification_stop = classification_stop[:, :, -3:]  # Remove the angle and distance predictions, keep only the stop signal

        return {"all_locations": all_locations, # [batch_size, num_windows+1, 2]
                "classification_colors": classification_colors, # [batch_size, num_windows+1, 2] or [batch_size, 2] if all_color_predictions is False
                "classification_stop": classification_stop, # [batch_size, num_windows+1, 3] (0 - Continue, 1-Classify, 2-No answer)
                "classification_stop_gt": classification_stop_gt}  # [batch_size, num_windows+1, 3] (0 - Continue, 1-Classify, 2-No answer)

    def extract_fixations_and_forward_transformer(self, image, low_res_image, all_locations, all_color_predictions=False):
        inp = self.snapshot_context(low_res_image).squeeze(-1).squeeze(-1)  # [batch_size, hidden_size]
        inp = self.snapshot_context_projection(inp).unsqueeze(0)  # [1, batch_size, hidden_size]

        # Adding black padding for the patch extraction
        image = nn.functional.pad(image, (self.margin, self.margin, self.margin, self.margin), mode='constant', value=torch.min(image))
        B = image.size(0)
        C = image.size(1)

        # all_locations = torch.clamp(all_locations.float(), half_glimpse, width_image + self.margin*2 - half_glimpse).long()

        # print(image.device, all_locations.device)
        patches = extract_patches(image, all_locations, self.glimpse_size)

        # Process patches through CNN (vectorized over batch and windows)
        patches = patches.view(B * all_locations.size(1), C, self.glimpse_size, self.glimpse_size)
        context = self.context(patches.to(self.device)).view(B * all_locations.size(1), -1)

        context = self.context_projection(context)  # shape: [B*n, hidden_size]
        context = context.view(B, all_locations.size(1), -1)

        # Positional encoding: pass the full tensor and a tensor with window indices
        window_tensor = torch.arange(all_locations.size(1), device=self.device).unsqueeze(0).repeat(B, 1).to(device=self.device)
        x = all_locations[:, :, 0].long()
        y = all_locations[:, :, 1].long()
        context = context.permute(1, 0, 2) # [num_windows, batch_size, hidden_size]
        # print(x.size(), y.size(), window_tensor.size(), inp.size())
        context = self.positional_encoding(context, x, y, window_tensor, seq_pos_tensor=True)

        inp = torch.cat([inp, context], dim=0)

        mask = nn.Transformer.generate_square_subsequent_mask(inp.size(0)).to(self.device)
        out = self.transformer(inp, mask=mask, is_causal=True)

        out = out.permute(1, 0, 2)

        if all_color_predictions:
            classification_colors = self.color_head(out)
        else:        
            classification_colors = self.color_head(out[:, -1, :]).squeeze(1)

        return out, classification_colors  # [batch_size, num_windows, hidden_size], [batch_size, 2] or [batch_size, num_windows, 2] (if all_color_predictions is True)
 
   
    def extract_locations_pretrain(self, image, info, num_fixations=6, num_pieces=2, prob_black_region=0.5, num_samples_per_piece=1):
        assert num_fixations >= (num_pieces+1)*num_samples_per_piece, "The number of fixations must be greater than or equal to the number of pieces + 1 (for the target piece)"

        all_locations = torch.zeros((image.size(0), num_fixations, 2), device=image.device)

        permutation = torch.randperm(num_fixations, device=image.device)
        hole_puzzle_idx = permutation[0]  # The first index is the target piece location in the puzzle
        pieces_idxs = permutation[1:1+num_pieces]  # Pieces position indexes
        empty_idxs = permutation[1+num_pieces:]  # Empty locations indexes

        dict_masks = self.gen_all_masks(image, info, num_pieces=num_pieces)
            
        pieces_locations, target_in_puzzle = self.sample_from_multiple_masks(dict_masks, image.size(0), num_pieces=num_pieces, num_samples=1,
                                                                        masks_types=['pieces_masks', 'target_in_puzzle'])
        
        
        puzzles_with_answer = dict_masks['idx_correct'] != -1

        # print("Correct answer:", pieces_idxs[0])
        dict_masks['idx_correct'][dict_masks['idx_correct'] == -1] = 0
        # print("Idx_correct max and min", dict_masks['idx_correct'].long().max(), dict_masks['idx_correct'].long().min())
        pieces_locations = torch.stack(pieces_locations, dim=1)  # [batch_size, num_pieces, 2]
        correct_location = pieces_locations[torch.arange(pieces_locations.size(0)), dict_masks['idx_correct'].long().flatten(), :]  # Correct piece location
        # Distractor idxs => idxs between 0 and num_pieces-1, excluding the correct piece
        distractor_idxs = torch.arange(num_pieces, device=image.device).unsqueeze(0).repeat(image.size(0), 1)
        distractor_idxs = distractor_idxs[distractor_idxs != dict_masks['idx_correct'].unsqueeze(1)].view(image.size(0), -1)  # Exclude the correct piece idx
        # Shuffle the distractor idxs 
        distractor_idxs = distractor_idxs[:, torch.randperm(distractor_idxs.size(1), device=image.device)]  # Shuffle the distractor idxs
        
        all_locations[torch.arange(image.size(0)), hole_puzzle_idx, :] = target_in_puzzle.squeeze(1).float()  # Target piece location in the puzzle
        all_locations[torch.arange(image.size(0)), pieces_idxs[0], :] = correct_location.squeeze(1).float()  # Correct piece location
        for i in range(num_pieces-1):
            # print("Pieces idxs", pieces_idxs[i+1], "Distractor idxs", distractor_idxs[:, i])
            # print("Pieces locations", pieces_locations.shape)
            # print(all_locations[torch.arange(image.size(0)), pieces_idxs[1+i], :].shape, pieces_locations[torch.arange(image.size(0)), distractor_idxs[:, i], 0,:].shape)
            all_locations[torch.arange(image.size(0)), pieces_idxs[1+i], :] = pieces_locations[torch.arange(image.size(0)), distractor_idxs[:, i], 0,:].float()

        
        for i in range(empty_idxs.size(0)):
            if random.random() < prob_black_region:
                # Sample from the black region
                all_locations[torch.arange(image.size(0)), empty_idxs[i]] = self.sample_mask_locations(dict_masks['black_region'], image.size(0), num_samples=1).squeeze(1).float()
            else:
                # Sample from the puzzle without the target piece
                all_locations[torch.arange(image.size(0)), empty_idxs[i]] = self.sample_mask_locations(dict_masks['puzzle_without_target'], image.size(0), num_samples=1).squeeze(1).float()

        all_locations = all_locations + self.margin  # [batch_size, num_windows, 2]

        # Stop ground truth
        classification_stop = torch.zeros((image.size(0), num_fixations), device=image.device)  # [batch_size, num_windows, 3] 3 (0 - Continue, 1-Classify, 2-No answer)
        # On puzzles with answer continue until the target piece in puzzle and correct piece have been seen
        possible_classification_idx = torch.max(permutation[:2]) # The maximum index of the target piece in the puzzle and the correct piece
        # possible_classification_idx = possible_classification_idx[puzzles_with_answer]
        # On puzzles without answer, continue until the target piece in puzzle, correct piece and all the distractor pieces have been seen
        not_answer_classification_idx = torch.max(permutation[:num_pieces+1]) # The maximum index of the target piece in the puzzle and the correct piece and all the distractor pieces
        # not_answer_classification_idx = not_answer_classification_idx[~puzzles_with_answer]

        # print(permutation[:2])
        # print("Possible classification idx", possible_classification_idx, "Not answer classification idx", not_answer_classification_idx, "Num fixations", num_fixations, "Puzzles with answer", puzzles_with_answer.sum())
        for i in range(num_fixations):
            # print((puzzles_with_answer & (i >= possible_classification_idx)).sum(), (~puzzles_with_answer & (i >= not_answer_classification_idx)).sum())
            classification_stop[:, i][puzzles_with_answer & (i >= possible_classification_idx)] = 1  # Classify if the target piece in puzzle and the correct piece have been seen
            classification_stop[:, i][~puzzles_with_answer & (i >= not_answer_classification_idx)] = 2 # Predict no answer if the target piece in puzzle, correct piece and all the distractor pieces have been seen

        return all_locations, classification_stop
        

    def gen_all_masks(self, image, info, num_pieces = 2):
        bs = image.size(0)
        height_image = image.size(1)
        width_image = image.size(2)


        # Hole puzzle mask location
        top_left_x_target, top_left_y_target = info['target']['location_in_puzzle'][0] - info['target']['size'][0]//2, info['target']['location_in_puzzle'][1] - info['target']['size'][1]//2 
        top_left_x_target += info['puzzle']['location'][0]
        top_left_y_target += info['puzzle']['location'][1]
        bottom_right_x_target, bottom_right_y_target = top_left_x_target + info['target']['size'][0]//2, top_left_y_target + info['target']['size'][1]//2
    
        mask_target_in_puzzle = self.gen_mask(batch_size=bs, height=height_image, witdh=width_image,
                                    top_left_x=top_left_x_target, top_left_y=top_left_y_target,
                                    bottom_right_x=bottom_right_x_target, bottom_right_y=bottom_right_y_target, margin2add=0)
        mask_target_in_puzzle_with_margin = self.gen_mask(batch_size=bs, height=height_image, witdh=width_image,
                                    top_left_x=top_left_x_target, top_left_y=top_left_y_target,
                                    bottom_right_x=bottom_right_x_target, bottom_right_y=bottom_right_y_target, margin2add=self.glimpse_size//2)
        

        # Puzzle mask location
        top_left_x_puzzle, top_left_y_puzzle = info['puzzle']['location'][0], info['puzzle']['location'][1]
        bottom_right_x_puzzle, bottom_right_y_puzzle = top_left_x_puzzle + info['puzzle']['size'][0], top_left_y_puzzle + info['puzzle']['size'][1]
        mask_puzzle = self.gen_mask(batch_size=bs, height=height_image, witdh=width_image,
                                    top_left_x=top_left_x_puzzle, top_left_y=top_left_y_puzzle,
                                    bottom_right_x=bottom_right_x_puzzle, bottom_right_y=bottom_right_y_puzzle, margin2add=0)
        mask_puzzle_with_margin = self.gen_mask(batch_size=bs, height=height_image, witdh=width_image,
                                    top_left_x=top_left_x_puzzle, top_left_y=top_left_y_puzzle,
                                    bottom_right_x=bottom_right_x_puzzle, bottom_right_y=bottom_right_y_puzzle, margin2add=self.glimpse_size//2)
        
        mask_puzzle_without_target = mask_puzzle * (1 - mask_target_in_puzzle_with_margin)  # Remove the target piece from the puzzle mask

        black_region = 1 - mask_puzzle_with_margin  # Black region is the puzzle without the target piece


        list_pieces_masks = []
        idx_correct = torch.ones((bs,), device=image.device) * -1 # To keep track of the correct pieces
        for i in range(num_pieces):
            correct = info['pieces'][i].get('correct', False)  # Get the correct piece information, default to False if not present
            # Mask for the piece
            top_left_x_piece, top_left_y_piece = info['pieces'][i]['location'][0] - info['pieces'][i]['size'][0]//2, info['pieces'][i]['location'][1] - info['pieces'][i]['size'][1]//2
            bottom_right_x_piece, bottom_right_y_piece = top_left_x_piece + info['pieces'][i]['size'][0]//2, top_left_y_piece + info['pieces'][i]['size'][1]//2
            mask_piece = self.gen_mask(batch_size=image.size(0), height=height_image, witdh=width_image,
                                       top_left_x=top_left_x_piece, top_left_y=top_left_y_piece,
                                       bottom_right_x=bottom_right_x_piece, bottom_right_y=bottom_right_y_piece, margin2add=0)
            mask_piece_with_margin = self.gen_mask(batch_size=image.size(0), height=height_image, witdh=width_image,
                                        top_left_x=top_left_x_piece, top_left_y=top_left_y_piece,
                                        bottom_right_x=bottom_right_x_piece, bottom_right_y=bottom_right_y_piece, margin2add=self.glimpse_size//2)
            
            black_region = black_region * (1 - mask_piece_with_margin)  # Remove the piece from the black region
            
            list_pieces_masks.append(mask_piece)

            idx_correct[correct] = i  # Update the correct pieces index

        return {'black_region': black_region,
                'puzzle_without_target': mask_puzzle_without_target,
                'target_in_puzzle': mask_target_in_puzzle,
                'pieces_masks': list_pieces_masks,
                'idx_correct': idx_correct}
    

    def sample_from_multiple_masks(self, masks, batch_size, num_pieces=2, num_samples=1,
                                   masks_types=['pieces_masks', 'target_in_puzzle']):
        
        # print("batch_size", batch_size, "num_pieces", num_pieces, "num_samples", num_samples)
        sampled_locations = []
        for i, mask_type in enumerate(masks_types):
            mask = masks[mask_type]
            if mask_type == 'pieces_masks':
                sampled_locations_type = []
                for j in range(num_pieces):
                    sampled_locations_type.append(self.sample_mask_locations(mask[j], batch_size, num_samples=num_samples))
                    # print("Sampled locations for piece", j, ":", sampled_locations_type[-1].size())
            else:
                sampled_locations_type = self.sample_mask_locations(mask, batch_size, num_samples=num_samples)
                # print("Sampled locations for", mask_type, ":", sampled_locations_type.size())

            sampled_locations.append(sampled_locations_type)

        return sampled_locations


    def sample_mask_locations(self, mask, batch_size, num_samples=4):
        indices = torch.argwhere(mask != 0) 
        
        sorted_indices, sort_order = torch.sort(indices[:, 0])

        indices_sorted = indices[sort_order]
        batch_ids = indices_sorted[:, 0]
        locations = indices_sorted[:, 1:]  # shape [N, D]

        unique_batches, counts = torch.unique_consecutive(batch_ids, return_counts=True)
        max_count = counts.max()
        batch_size = unique_batches.numel()
        N, D = locations.shape

        batch_idx = torch.repeat_interleave(torch.arange(batch_size, device=indices.device), counts)

        intra_idx = torch.cat([torch.arange(c, device=indices.device) for c in counts])

        padded = torch.zeros((batch_size, max_count, D), dtype=locations.dtype, device=indices.device)
        mask = torch.zeros((batch_size, max_count), dtype=torch.bool, device=indices.device)

        padded[batch_idx, intra_idx] = locations
        mask[batch_idx, intra_idx] = True

        rand_vals = torch.rand((batch_size, max_count), device=indices.device)
        rand_vals[~mask] = float('inf')  # mask out invalid entries

        perm = rand_vals.argsort(dim=1)
        sampled_locations = torch.gather(padded, 1, perm[:, :num_samples].unsqueeze(-1).expand(-1, -1, D))

        sampled_locations = sampled_locations.long()  # Convert to long type for pixel coordinates

        sampled_locations = sampled_locations[:, :, [1, 0]]
        # print("Sampled locations shape:", sampled_locations.size())
        return sampled_locations
    
    def gen_mask(self, batch_size, height, witdh, top_left_x, top_left_y, bottom_right_x, bottom_right_y, margin2add=0):
        mask = torch.zeros((batch_size, height, witdh))
        B, H, W = mask.size()

        if isinstance(top_left_x, int) or isinstance(top_left_x, float):
            top_left_x = torch.tensor([top_left_x] * batch_size, device=self.device)
            top_left_y = torch.tensor([top_left_y] * batch_size, device=self.device)
            bottom_right_x = torch.tensor([bottom_right_x] * batch_size, device=self.device)
            bottom_right_y = torch.tensor([bottom_right_y] * batch_size, device=self.device)

        top_left_x = top_left_x.to(self.device) 
        top_left_y = top_left_y.to(self.device)
        bottom_right_x = bottom_right_x.to(self.device)
        bottom_right_y = bottom_right_y.to(self.device)

        # Adding a small margin to the bounding box coordinates
        top_left_x = top_left_x - margin2add
        top_left_y = top_left_y - margin2add
        bottom_right_x = bottom_right_x + margin2add
        bottom_right_y = bottom_right_y + margin2add

        # Create a coordinate grid
        y = torch.arange(H, device=self.device).view(1, H, 1).expand(B, H, W)
        x = torch.arange(W, device=self.device).view(1, 1, W).expand(B, H, W)

        # Expand bounding box coords to shape (B, 1, 1) for broadcasting
        y1 = top_left_y.view(B, 1, 1)
        y2 = bottom_right_y.view(B, 1, 1)
        x1 = top_left_x.view(B, 1, 1)
        x2 = bottom_right_x.view(B, 1, 1)

        # Create boolean masks
        mask_y = (y >= y1) & (y < y2)
        mask_x = (x >= x1) & (x < x2)
        patch_mask = mask_y & mask_x  # shape: (B, H, W)

        # Apply the patch mask
        mask[patch_mask] = 1.0

        return mask

    def load_state_dict(self, state_dict, strict = True, assign = False):
        print("custom load_state_dict called")
        copy_dict = state_dict.copy()
        current_state_dict = self.state_dict()


        for name, param in copy_dict.items():
            # If the parameter is not the current state dict but in state_dict, we remove it from the state dict
            if name not in current_state_dict:
                print(f"Removing {name} from the state dict provided")
                state_dict.pop(name)

            if ("loc.mu" in name) or ("loc.hidden_layer_pos" in name):
                print("updating", name, "to match the current model shape")
                state_dict[name] = current_state_dict[name]


        for name, param in current_state_dict.items():
            # If the parameter is in the current state dict but not in state_dict, add it to the state dict
            if name not in state_dict:
                print(f"Adding {name} to the state dict")
                state_dict[name] = param

        return super().load_state_dict(state_dict, strict, assign)
    
    def freeze_classifier(self):
        for param in self.color_head.parameters():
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


if __name__ == '__main__':
    device = torch.device("cpu")
    model = Transformer_A2C_RelativeMovements_Snapshot(device, image_size=100, num_windows=4)
    x = torch.randn(2, 3, 100, 100)
    low_res_x = torch.randn(2, 1, 10, 10)
    # y, probs, values, actions, locations = model(x)
    y = model.forward(x, low_res_x, classificationEachStep=False)
    # print(y.size())
    # print(probs[0].size())
    # print(probs[1].size())
    # print(probs[2].size())
    # print(probs[3].size())
    # print(values.size())
    # print(actions.size())
    # print(locations.size())
