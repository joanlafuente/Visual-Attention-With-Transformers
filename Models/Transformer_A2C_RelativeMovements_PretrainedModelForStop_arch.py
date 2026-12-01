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
        Initializes the ActionModule for predicting actions based on the hidden state.
        Args:
            hidden_size (int): The size of the hidden state.
            image_size (int): The size of the input image (assumed to be square).
            margin (int): The margin to be added around the image for padding.

        This module predicts the mean (mu) and stop action probabilities based on the hidden state.
        """
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.LeakyReLU(),
            nn.Linear(hidden_size, hidden_size//2),
            nn.LeakyReLU(),
        )
        self.mu = nn.Linear(hidden_size//2, 2)
        self.stop = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.LeakyReLU(),
            nn.Linear(hidden_size, hidden_size//2),
            nn.LeakyReLU(),
            nn.Linear(hidden_size//2, 2),
        )

        self.hidden_layer_pos = nn.Linear(hidden_size//2, hidden_size//4)
        self.activation = nn.LeakyReLU()
        self.position_layer = nn.Sequential(nn.Linear(hidden_size//4+2, 2),
                                            nn.Sigmoid())
        self.image_size = image_size
        self.margin = margin

    def position(self, x, used_angle, used_distance):
        """
        Computes the actions (mean and stop) and the position based on the hidden state and used angle and distance.
        Args:
            x (torch.Tensor): The hidden state tensor of shape [batch_size, seq_length, hidden_size].
            used_angle (torch.Tensor): The angle used for the action, shape [batch_size, seq_length].
            used_distance (torch.Tensor): The distance used for the action, shape [batch_size, seq_length].
        Returns:
            tuple: A tuple containing:
                - actions (torch.Tensor): The predicted actions (mean and stop) of shape [batch_size, seq_length, 4].
                - pos (torch.Tensor): The predicted positions with gradients of shape [batch_size, seq_length, 2].  
        """
        stop = self.stop(x)
        x = self.embed(x)
        mu = self.mu(x)
        x = self.activation(self.hidden_layer_pos(x))
        pos = self.position_layer(torch.cat([x, used_distance.unsqueeze(-1), used_angle.unsqueeze(-1)], dim=-1))
        return (torch.cat([mu, stop], dim=-1), pos)
    
    
    def forward(self, embedding):
        stop = self.stop(embedding)
        embedding = self.embed(embedding)
        mu = self.mu(embedding)
        return torch.cat([mu, stop], dim=-1)
    
class Transformer_A2C_RelativeMovements_PretrainedModelForStop(nn.Module):
    def __init__(self, device, num_layers=1, num_windows=4, hidden_size=128, num_heads=2, num_categories=10, image_size=50, freq_PosEnc=50, 
                 freq_SeqEnc=2, cnn_path="ModelsWeights/Pretraining/CNN_MNIST.pth", margin=0, shift_pos_enc_seq=False, rot_seq_enc=False, 
                 finetune_cnn=False, keep_track_first_classification_with_confidence=False, keep_track_first_correct_classification=False, 
                 threshold_classification=None, keep_track_confidence=False):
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
            cnn_path (str): Path to the pretrained CNN weights (relative paths are resolved under MODEL_WEIGHTS_PATH).
            margin (int): Margin for padding around the image.
            shift_pos_enc_seq (bool): Whether to shift positional encoding one position.
            rot_seq_enc (bool): Whether to apply rotation to sequential positional encoding.
            finetune_cnn (bool): Whether to finetune the CNN during training.
            keep_track_first_classification_with_confidence (bool): Whether to track the first classification with confidence above a threshold.
            keep_track_first_correct_classification (bool): Whether to track the first correct classification with confidence above a threshold.
            threshold_classification (float or None): Confidence threshold for classification tracking.
            keep_track_confidence (bool): Whether to keep track of classification confidence for all fixations.
        """
        
        super().__init__()
        self.NumLayers = num_layers
        self.num_windows = num_windows
        self.glimpse_size = 10
        self.finetune_cnn = finetune_cnn
        self.margin = margin
        self.keep_track_confidence = keep_track_confidence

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

        self.context = CNN_MNIST()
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
        Forward pass of the Transformer-based model for relative movements and stop prediction.
        Args:
            image (torch.Tensor): Input image tensor of shape [batch_size, channels, height, width].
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
        mask_locations = torch.zeros((image.size(0), self.num_windows+1), device=self.device).bool() # Mask for the locations once the agent stops

        if self.keep_track_first_classification_with_confidence or self.keep_track_first_correct_classification:
            classification_info = torch.ones((image.size(0),), device=self.device).long() * (self.num_windows-1) # First classifciation in whcih the condition was met, it is initialized to the last index
            condition_met = torch.ones((image.size(0),), device=self.device).bool() # Keep track of the sequences that have met the condition     

        # Iteration over the maximum number of fixations
        for i in range(self.num_windows):

            # First fixation is sampled from a uniform distribution inside the original image without padding
            if i == 0:
                x = torch.randint(0+half_glimpse, width_image-half_glimpse, (image.size(0), 1)).to(self.device) + self.margin
                y = torch.randint(0+half_glimpse, height_image-half_glimpse, (image.size(0), 1)).to(self.device) + self.margin

                allLocations = torch.cat([x.unsqueeze(-1), y.unsqueeze(-1)], dim=2)

            # Patch extraction
            patch = extract_patches(image, allLocations[:, -1:, :], self.glimpse_size)
            patch = patch.view(image.size(0), image.size(1), self.glimpse_size, self.glimpse_size) # [batch_size, channels, glimpse_size, glimpse_size]

            # Extracting CNN features, ff finetunning CNN we use gradients
            if self.finetune_cnn:
                context = self.context(patch.to(self.device)).view(image.size(0), -1)
            else:
                with torch.no_grad():
                    context = self.context(patch.to(self.device)).view(image.size(0), -1)

            # Projecting CNN features to the hidden dimensionality and adding the positional encoding
            if i == 0:
                inp = self.context_projection(context).unsqueeze(0)
                inp = self.positional_encoding(inp, x, y, i)
            else:
                context = self.context_projection(context).unsqueeze(0)
                context = self.positional_encoding(context, x, y, i)
                inp = torch.cat([inp, context], dim=0)

            # Transformer forward pass (Only uses gradients at the last step)
            mask = nn.Transformer.generate_square_subsequent_mask(inp.size(0)).to(self.device)
            if i < (self.num_windows - 1):
                with torch.no_grad():
                    out = self.transformer(inp, mask=mask, is_causal=True)
            else:
                out = self.transformer(inp, mask=mask, is_causal=True)


            # Predicting the action to perform
            with torch.no_grad():
                CompleteAction = self.loc(out[-1:, :, :]).squeeze(0)

            # Deciding if we continue looking at more fixations, sampling from the predicted softmax distribution
            pred = self.softmax(CompleteAction[:, 2:].unsqueeze(1)).squeeze(1) 
            if self.training:
                action = torch.distributions.Categorical(pred).sample() # [B,]
            else:
                # action = torch.distributions.Categorical(pred).sample() # [B,]
                action = torch.argmax(pred, dim=1) # [B,]

            action2save = action.clone()
            action = action[live_sequences] # [B,]

            # If the action was to stop, we update index if it is the first time
            idx_stop[live_sequences] = torch.where(action != 1, i, idx_stop[live_sequences])
            # Update the sequences that have been stopped
            live_sequences[live_sequences.clone()] = torch.where(action != 1, False, live_sequences[live_sequences])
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

            # Computing new positions
            delta_x = distance * torch.cos(angle) * width_image
            delta_y = distance * torch.sin(angle) * height_image

            x = torch.round(x + delta_x.unsqueeze(1)).long()
            y = torch.round(y + delta_y.unsqueeze(1)).long()

            x = torch.clamp(x, half_glimpse, width_image+self.margin*2-half_glimpse) 
            y = torch.clamp(y, half_glimpse, height_image+self.margin*2-half_glimpse)

            # Storing new position (Last one is not stored as it is not used)
            if i != self.num_windows - 1:
                allLocations = torch.cat([allLocations, torch.cat([x.unsqueeze(1), y.unsqueeze(1)], dim=2)], dim=1)


        out = out.permute(1, 0, 2)
        # Getting logits of actions done (logits) and positions predicted (pos) for all fixations
        logits, pos = self.loc.position(out[:, :, :], actionsDone[:, :, 0], actionsDone[:, :, 1])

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
        out = self.cls_head(out)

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

        return out, probs, values, actionsDone, allLocations, pos[:, :-1, :], info_action_stop
    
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

            # if ("loc.mu" in name):
            #     print("updating", name, "to match the current model shape")
            #     state_dict[name] = current_state_dict[name]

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

    def freeze_all(self, exception_list=None, partial_names=False):
        """
        Freeze all parameters in the model except those specified in exception_list.

        Exception list can contain partial names of parameters to exclude from freezing, last part of the name which must be unique.
        Args:
            exception_list (list, optional): List of parameter names to exclude from freezing.
                If None, no parameters will be excluded. Defaults to None.
            partial_names (bool, optional): If True, the names in exception_list are treated as partial names.
        """
        if exception_list is None:
            exception_list = []

        if partial_names:
            exception_list_tmp = []
            for name, param in self.named_parameters():
                for exception in exception_list:
                    if exception in name:
                        print(f"Adding {name} to the exception list")
                        exception_list_tmp.append(name)

            exception_list = exception_list_tmp
                
        for name, param in self.named_parameters():
            if name not in exception_list:
                param.requires_grad = False
            else:
                print(f"Keeping {name} trainable")
                param.requires_grad = True

    def unfreeze_model(self):
        # Unfreeze the entire model weights
        for param in self.parameters():
            param.requires_grad = True