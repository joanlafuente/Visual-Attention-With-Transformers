import sys
if "Models" not in sys.path:
    sys.path.append('./Models')

from Modules import extract_patches 
import torch
import matplotlib.pyplot as plt
from torch import nn


def compute_advantages_A2C(rewards, state_values, discount_factor, info_action_stop=None):
    """
    Computes the advantages for the A2C algorithm.
    Args:
        rewards (torch.Tensor): The rewards of the agent. Shape: [B, seq_len]
        state_values (torch.Tensor): The state values of the agent. Shape: [B, seq_len]
        discount_factor (float): The discount factor for the rewards.
        info_action_stop (dict, optional): Information about the action stop. Contains the index of the stop action. Defaults to None.
    Returns:
        torch.Tensor: The computed advantages. Shape: [B, seq_len]
    """
    advantages = torch.zeros_like(rewards)

    for i in range(rewards.size(1)):
        if i == (rewards.size(1) - 1):
            advantages[:, i] = rewards[:, i] - state_values[:, i]
        else:
            advantages[:, i] = rewards[:, i] + discount_factor * state_values[:, i+1].detach() - state_values[:, i]

    if info_action_stop is not None:
        index_stop = info_action_stop["index_stop"]
        for i in range(advantages.size(1)):
            stoped_mask = i > index_stop
            advantages[:, i][stoped_mask] = 0

    return advantages

def compute_advantages_GRPO(rewards):
    """
    Computes the advantages for the GRPO algorithm.
    Args:
        rewards (torch.Tensor): The rewards of the agent. Shape: [B, seq_len]
    Returns:
        torch.Tensor: The computed advantages. Shape: [B, seq_len, 1]
    """
    mean = rewards.mean(dim=-1).unsqueeze(-1)
    std = rewards.std(dim=-1).unsqueeze(-1)

    advantages = (rewards - mean) / (std + 1e-4)
    return advantages

def compute_expected_rewards(rewards, discount_factor):
    """ 
    Computes the expected rewards for the agent.
    Args:
        rewards (torch.Tensor): The rewards of the agent. Shape: [B, seq_len]
        discount_factor (float): The discount factor for the rewards.
    Returns:
        torch.Tensor: The computed expected rewards. Shape: [B, seq_len]
    """
    expected_rewards = torch.zeros_like(rewards)
    # reverse the rewards
    rewards = rewards.flip(dims=[1])
    for i in range(rewards.size(1)):
        if i == 0:
            expected_rewards[:, i] = rewards[:, i]
        else:
            expected_rewards[:, i] = rewards[:, i] + discount_factor * expected_rewards[:, i-1]

    expected_rewards = expected_rewards.flip(dims=[1])

    return expected_rewards


def compute_rewards_gaussian_v2(predictions, targets, locations, gaussians, config, prob_prediction=None, info_action_stop=None, actions=None, probs=None):
    """
    Computes rewards based on the predictions, targets, locations and gaussians, as 
    defined in the configuration dict.
    Args:
        predictions (torch.Tensor): The predictions of the model. Shape: [B, seq_len, num_classes]
        targets (torch.Tensor): The targets of the model. Shape: [B, seq_len]
        locations (torch.Tensor): The locations of the fixations. Shape: [B, seq_len, 2]
        gaussians (torch.Tensor): The gaussians used to compute the density. Shape: [B, 1, H, W]
        config (dict): The configuration dictionary containing the parameters for the reward computation.
        prob_prediction (torch.Tensor, optional): The probabilities of the predictions. Shape: [B, seq_len, num_classes]. Defaults to None.
        info_action_stop (dict, optional): Information about the action stop. Contains the index of the stop action and the classification info. Defaults to None.
        actions (torch.Tensor, optional): The actions taken by the model. Shape: [B, seq_len, num_actions]. Defaults to None.
        probs (torch.Tensor, optional): The probabilities of the actions taken by the model. Shape: [B, seq_len, num_actions]. Defaults to None.    
    Returns:
        torch.Tensor: The computed rewards. Shape: [B, seq_len + 1]
        dict: Information about the action stop, including the index of the stop action and the classification info.
    """
    # Init rewards
    # If the model predicts stop there is an additional step 
    offset = 1 if config["predict_stop"] else 0
    rewards = torch.zeros(locations.size(0), locations.size(1)+offset).float().to(locations.device)

    # Computing classsification rewards scaling
    scaling_correct = config["scale_reward_correct_classification"] if "scale_reward_correct_classification" in config else 1
    scaling_incorrect = config["penalty_classification_mistakes"]["scale"] if (("penalty_classification_mistakes" in config) and config["penalty_classification_mistakes"]["use"]) else 0
    
    # The last step is removed, because distance and angle are not used for that step
    if actions is not None and config["predict_stop"]:
        actions = actions[:, :-1, :]

    # Correct predictions generate a reward of +1 (Or scaled by the probability of the prediction if given)
    # Incorrect predictions generate a reward of penalty acording to the configuration
    correct = predictions == targets
    incorrect = predictions != targets
    correct = correct.float()
    incorrect = incorrect.float()
    if prob_prediction is not None:
        correct *= prob_prediction
        incorrect *= prob_prediction

    if info_action_stop is None:
        # If the model does not predict stop, the reward is given at the last step
        rewards[:, -1] += correct
    else:
        # If the agent decides to stop, the reward is given on the step where the agent stoped
        index_stop = info_action_stop["index_stop"] +1 # Because the computed rewards are shifted by one step in the reward tensor
        
        if "step_scaling_cls_reward" in config and config["step_scaling_cls_reward"]["use"]:
            scaling_correct = config["step_scaling_cls_reward"]["value"]**(index_stop)

        rewards[torch.arange(rewards.size(0)), index_stop] = correct[torch.arange(rewards.size(0))] * scaling_correct
        if config.get("fixed_penalty_classification_mistakes", None) is None:
            rewards[torch.arange(rewards.size(0)), index_stop] -= incorrect[torch.arange(rewards.size(0))] * scaling_incorrect
        else:
            rewards[torch.arange(rewards.size(0)), index_stop] -= config["fixed_penalty_classification_mistakes"] * incorrect[torch.arange(rewards.size(0))]

    # Penalty when the model was confident and it did not stop, and the episode is finished
    if config["penalty_when_confident"]["use"]:
        # The penalty is applied when the model is confident about the prediction and it did not stop
        index_confident = info_action_stop["classification_info"]
        condition_met = info_action_stop["condition_met"]

        for i in range(rewards.size(1)):
            penalty_mask = i >= index_confident
            stoped_mask = i >= info_action_stop["index_stop"] +1 # Because the computed rewards are shifted by one step in the reward tensor
            penalty_mask = penalty_mask & ~stoped_mask & condition_met
            rewards[penalty_mask, i] -= config["penalty_when_confident"]["value"]
        
            if i != rewards.size(1) - 1:
                info_action_stop["mask_locations"][penalty_mask, i+1:] = True


    if "out_of_time_penalty_scale" in config and info_action_stop is not None:
        # Penalty if the model did not stop at any point
        out_of_time = (info_action_stop["mask_locations"].long().sum(dim=1) == 0)
        rewards[out_of_time, -1] -= config["out_of_time_penalty_scale"]

    if config["step_penalty"]["use"]:
        rewards -= config["step_penalty"]["value"] # -value for each step

    if config["incremental_step_penalty"]["use"]:
        # The penalty incrments as the steps increases as
        # f(step_idx) = -value**step_idx + offset
        rewards += -config["incremental_step_penalty"]["value"]**(torch.arange(rewards.size(1)).unsqueeze(0).to(locations.device)) + config["incremental_step_penalty"]["offset"]

    if config["penalty_when_confident"]["use"]:
        # The penalty is applied when the model is confident about the prediction 
        index_confident = info_action_stop["classification_info"]
        condition_met = info_action_stop["condition_met"]

        for i in range(rewards.size(1)):
            penalty_mask = index_confident < i
            penalty_mask = penalty_mask & condition_met
            rewards[penalty_mask, i] -= config["penalty_when_confident"]["value"]

    

    margin = config["model"]["margin"]
    gaussians_org_size = gaussians.size()
    gaussians = nn.functional.pad(gaussians, (margin, margin, margin, margin), mode='constant', value=torch.max(gaussians)).to(locations.device)


    # Different reward functions based in the density of the gaussians
    # The ones explained and used in the paper are "difference_density_distance_aggregated" and "only_cls"
    if config["gaussian_reward"]["name"].lower() == "density":
        patches = extract_patches(gaussians.float(), locations, config["fixation_size"])
        density = patches.squeeze(2).mean(dim=(2, 3))
        rewards += (1-density).float()
    elif config["gaussian_reward"]["name"].lower() == "difference_density":
        patches = extract_patches(gaussians.float(), locations, config["fixation_size"])
        density = patches.squeeze(2).mean(dim=(2, 3))
        density = (1 - density).float()
        # Increase of density with respect to the previous step
        diff_density_steps = density[:, 1:] - density[:, :-1]
        rewards[:, 1:] += diff_density_steps
    elif config["gaussian_reward"]["name"].lower() == "difference_density_distance_scaled":
        patches = extract_patches(gaussians.float(), locations, config["fixation_size"])
        density = patches.squeeze(2).mean(dim=(2, 3))
        density = (1 - density).float()
        # Increase of density with respect to the previous step
        diff_density_steps = density[:, 1:] - density[:, :-1]

        distance = actions[:, :, 1] # [B, seq_len-1]
        distance *= config["gaussian_reward"]["distance_scale"]

        positive_differences = diff_density_steps[diff_density_steps > 0]
        # Scale the positive differences by the distance
        positive_differences *= (1+distance[diff_density_steps > 0])
        diff_density_steps[diff_density_steps > 0] = positive_differences

        rewards[:, 1:] += diff_density_steps
    elif config["gaussian_reward"]["name"].lower() == "difference_density_distance_aggregated":
        patches = extract_patches(gaussians.float(), locations, config["fixation_size"])
        density = patches.squeeze(2).mean(dim=(2, 3))
        density = (1 - density).float()
        # Increase of density with respect to the previous step
        diff_density_steps = density[:, 1:] - density[:, :-1]

        distance = actions[:, :, 1] # [B, seq_len-1]
        distance = torch.clamp(distance, min=0, max=config["gaussian_reward"]["distance_treshold"])
        diff_density_steps = diff_density_steps + distance*config["gaussian_reward"]["distance_reward_scale"]

        rewards[:, 1:] += diff_density_steps

    elif config["gaussian_reward"]["name"].lower() == "difference_density_distance_penalty_scaling":
        patches = extract_patches(gaussians.float(), locations, config["fixation_size"])
        density = patches.squeeze(2).mean(dim=(2, 3))
        density = (1 - density).float()
        # Increase of density with respect to the previous step
        diff_density_steps = density[:, 1:] - density[:, :-1]

        distance = actions[:, :, 1] # [B, seq_len-1]
        inv_distance = (1 - torch.clamp(distance, min=0, max=config["gaussian_reward"]["distance_penalty_treshold"]))
        inv_distance = inv_distance * config["gaussian_reward"]["distance_penalty_scale"]

        negative_differences = diff_density_steps[diff_density_steps < 0]
        negative_differences *= inv_distance[diff_density_steps < 0]
        diff_density_steps[diff_density_steps < 0] = negative_differences
        rewards[:, 1:] += diff_density_steps

    elif config["gaussian_reward"]["name"].lower() == "difference_density_distance_penalty_aggregate":
        patches = extract_patches(gaussians.float(), locations, config["fixation_size"])
        density = patches.squeeze(2).mean(dim=(2, 3))
        density = (1 - density).float()
        # Increase of density with respect to the previous step
        diff_density_steps = density[:, 1:] - density[:, :-1]
        distance = actions[:, :, 1] # [B, seq_len-1]

        distance = torch.clamp(distance, min=0, max=config["gaussian_reward"]["distance_penalty_treshold"]) * config["gaussian_reward"]["distance_penalty_scale"]

        negative_differences = diff_density_steps[diff_density_steps < 0]
        negative_differences += distance[diff_density_steps < 0]
        diff_density_steps[diff_density_steps < 0] = negative_differences
        rewards[:, 1:1+diff_density_steps.size(1)] += diff_density_steps

    elif config["gaussian_reward"]["name"].lower() == "only_cls":
        rewards = rewards
    else:
        raise ValueError(f"Unknown gaussian reward type {config['gaussian_reward']}. \n\
                         Available options: density, difference_density, difference_density_distance_scaled, \
                         difference_density_distance_aggregated, difference_density_distance_penalty_scaling, \
                         difference_density_distance_penalty_aggregate and only_cls")
    

    # Penalty for going out of bounds
    # Out of bounds means being in the created margin of the image
    if "out_of_bounds_penalty" in config and config["out_of_bounds_penalty"]["use"]:
        x = locations[:, :, 0]
        y = locations[:, :, 1]
        out_of_bounds_x = (x < margin) | (x > gaussians_org_size[2])
        out_of_bounds_y = (y < margin) | (y > gaussians_org_size[3])
        out_of_bounds = out_of_bounds_x | out_of_bounds_y

        # Penalty for going out of bounds
        rewards[out_of_bounds] -= config["out_of_bounds_penalty"]["value"]


    # Penalty for overlapping fixations more than a threshold
    if config["overlap_penalty"]["use"]:  
        # vectorized overlap penalty
        B, T, _ = locations.shape
        H, W = gaussians.size(2), gaussians.size(3)

        # build patch‐offsets
        fix_sz = config["fixation_size"]
        half = fix_sz // 2
        if fix_sz % 2 == 0:
            d = torch.arange(-half, half, device=locations.device)
        else:
            d = torch.arange(-half, half+1, device=locations.device)
        grid_x, grid_y = torch.meshgrid(d, d, indexing="ij")
        grid_x = grid_x.flatten()   # [patch_area]
        grid_y = grid_y.flatten()
        patch_area = grid_x.numel()

        # initialize seen map (batch x H x W)
        Seen = torch.zeros(B, H, W, dtype=torch.bool, device=locations.device)

        thr   = config["overlap_penalty"]["threshold"]
        scale = config["overlap_penalty"]["scale"]

        for i in range(T):
            x = locations[:, i, 0]
            y = locations[:, i, 1]
            # compute all patch coords per batch
            xs = (x[:, None] + grid_x[None, :]).clamp(0, H-1)
            ys = (y[:, None] + grid_y[None, :]).clamp(0, W-1)

            # build a [B x H x W] boolean mask of this fixation
            patch = torch.zeros(B, H, W, dtype=torch.bool, device=locations.device)
            b_idx = torch.arange(B, device=locations.device).unsqueeze(1).expand(-1, patch_area)
            patch[b_idx, xs, ys] = True

            # compute overlap fraction with previously seen
            overlap = (Seen & patch).view(B, -1).sum(dim=1).float() / patch_area
            penalty = ((overlap - thr) / (1.0 - thr)).clamp(min=0.) * scale

            # subtract penalty at step i
            rewards[:, i] -= penalty

            # update seen regions
            Seen |= patch

            # import matplotlib.pyplot as plt
            # plt.imshow(Seen[0].cpu().numpy(), cmap='gray')
            # plt.title("Seen regions")
            # plt.axis('off')
            # plt.savefig(f"seen_regions_{i}_penalty_{penalty[0]}.png")
    
    # At each step the difference in confidence in the correct prediction is used as reward
    if "confidence_reward" in config and config["confidence_reward"]["use"]:
        confidence_step = probs[-1]

        # print(confidence_step.size())
        # Get confidence correct prediction
        if "max" in config["confidence_reward"] and config["confidence_reward"]["max"]:
            confidence_step = confidence_step.max(dim=2)[0]
        else:
            confidence_step = confidence_step[torch.arange(confidence_step.size(0)), :, targets]

        if ("abs" in config["confidence_reward"]) and config["confidence_reward"]["abs"]:
            diff_confidence_steps = abs(confidence_step[:, 1:] - confidence_step[:, :-1])
        else:
            diff_confidence_steps = confidence_step[:, 1:] - confidence_step[:, :-1]

        rewards[:, 1:] += diff_confidence_steps * config["confidence_reward"]["scale"]


    # If the model is capable of predicting stop,
    # The rewars are set to 0 for the steps after the stop action
    if info_action_stop is not None:
        for i in range(rewards.size(1)):
            stoped_mask = i > index_stop
            rewards[:, i][stoped_mask] = 0
            
    return rewards, info_action_stop

def compute_rewards_images(predictions, targets, locations, images, config, prob_prediction=None, probs=None):    
    """
    Computes rewards based on the predictions, targets, locations and images, as
    defined in the configuration dict.
    Args:
        predictions (torch.Tensor): The predictions of the model. Shape: [B, seq_len, num_classes]
        targets (torch.Tensor): The targets of the model. Shape: [B, seq_len]
        locations (torch.Tensor): The locations of the fixations. Shape: [B, seq_len, 2]
        images (torch.Tensor): The images used to compute the rewards. Shape: [B, 1, H, W]
        config (dict): The configuration dictionary containing the parameters for the reward computation.
        prob_prediction (torch.Tensor, optional): The probabilities of the predictions. Shape: [B, seq_len, num_classes]. Defaults to None.
        probs (torch.Tensor, optional): The probabilities of the actions taken by the model. Shape: [B, seq_len, num_actions]. Defaults to None.
    Returns:
        torch.Tensor: The computed rewards. Shape: [B, seq_len + 1]
    """
    # Init rewards
    rewards = torch.zeros_like(locations[:, :, 0]).float() 

    # Correct predictions generate a reward of +1 (Or scaled by the probability of the prediction if given)
    correct = predictions == targets
    correct = correct.float()
    if prob_prediction is not None:
        correct *= prob_prediction

    rewards[:, -1] = correct


    margin = config["model"]["margin"]
    images = nn.functional.pad(images, (margin, margin, margin, margin), mode='constant', value=torch.min(images)).to(locations.device)

    # Different reward functions based in the images, explained in the paper
    if config["image_reward"] == "difference_variance":
        patches = extract_patches(images.float(), locations, config["fixation_size"])

        mean_patches = patches.squeeze(2).mean(dim=(2, 3)).unsqueeze(2).unsqueeze(3)
        variance_patches = ((patches.squeeze(2) - mean_patches)**2)
        variance_patches = variance_patches.mean(dim=(2, 3))
        
        diff_variance_steps = variance_patches[:, 1:] - variance_patches[:, :-1]

        # print("diff_variance_steps", diff_variance_steps)

        rewards[:, 1:] += diff_variance_steps
    elif config["image_reward"] == "only_cls":
        rewards = rewards
    else:
        raise ValueError(f"Unknown image reward type {config['image_reward']}")

    # Penalty for overlapping fixations more than a threshold
    # This is done to avoid overlapping fixations in the same region of the image
    if config["overlap_penalty"]["use"]:  
        # vectorized overlap penalty
        B, T, _ = locations.shape
        H, W = images.size(2), images.size(3)

        # build patch‐offsets
        fix_sz = config["fixation_size"]
        half = fix_sz // 2
        if fix_sz % 2 == 0:
            d = torch.arange(-half, half, device=locations.device)
        else:
            d = torch.arange(-half, half+1, device=locations.device)
        grid_x, grid_y = torch.meshgrid(d, d, indexing="ij")
        grid_x = grid_x.flatten()   # [patch_area]
        grid_y = grid_y.flatten()
        patch_area = grid_x.numel()

        # initialize seen map (batch x H x W)
        Seen = torch.zeros(B, H, W, dtype=torch.bool, device=locations.device)

        thr   = config["overlap_penalty"]["threshold"]
        scale = config["overlap_penalty"]["scale"]

        for i in range(T):
            x = locations[:, i, 0]
            y = locations[:, i, 1]
            # compute all patch coords per batch
            xs = (x[:, None] + grid_x[None, :]).clamp(0, H-1)
            ys = (y[:, None] + grid_y[None, :]).clamp(0, W-1)

            # build a [B x H x W] boolean mask of this fixation
            patch = torch.zeros(B, H, W, dtype=torch.bool, device=locations.device)
            b_idx = torch.arange(B, device=locations.device).unsqueeze(1).expand(-1, patch_area)
            patch[b_idx, xs, ys] = True

            # compute overlap fraction with previously seen
            overlap = (Seen & patch).view(B, -1).sum(dim=1).float() / patch_area
            penalty = ((overlap - thr) / (1.0 - thr)).clamp(min=0.) * scale

            # subtract penalty at step i
            rewards[:, i] -= penalty

            # update seen regions
            Seen |= patch


    # At each step the difference in confidence in the correct prediction is used as reward
    if "confidence_reward" in config and config["confidence_reward"]["use"]:
        confidence_step = probs[-1]

        # print(confidence_step.size())

        # Get confidence correct prediction
        confidence_step = confidence_step[torch.arange(confidence_step.size(0)), :, targets]
        # print(confidence_step.size())
        # print(confidence_step[0, :])
        
        if ("abs" in config["confidence_reward"]) and config["confidence_reward"]["abs"]:
            diff_confidence_steps = abs(confidence_step[:, 1:] - confidence_step[:, :-1])
        else:
            diff_confidence_steps = confidence_step[:, 1:] - confidence_step[:, :-1]

        # print(diff_confidence_steps[0, :])
        # print(diff_confidence_steps.size())
        # print(rewards.size())
        rewards[:, 1:] += diff_confidence_steps * config["confidence_reward"]["scale"]


    return rewards

def compute_rewards_puzzle(predictions, targets, locations, config, info_action_stop=None, prob_prediction=None, actions=None, probs=None, saliency_map=None):
    """
    Computes rewards based on the predictions, targets, locations and saliency map, as
    defined in the configuration dict.
    Args:
        predictions (torch.Tensor): The predictions of the model. Shape: [B, seq_len, num_classes]
        targets (torch.Tensor): The targets of the model. Shape: [B, seq_len]
        locations (torch.Tensor): The locations of the fixations. Shape: [B, seq_len, 2]
        config (dict): The configuration dictionary containing the parameters for the reward computation.
        info_action_stop (dict, optional): Information about the action stop. Contains the index of the stop action and the classification info. Defaults to None.
        prob_prediction (torch.Tensor, optional): The probabilities of the predictions. Shape: [B, seq_len, num_classes]. Defaults to None.
        actions (torch.Tensor, optional): The actions taken by the model. Shape: [B, seq_len, num_actions]. Defaults to None.
        probs (torch.Tensor, optional): The probabilities of the actions taken by the model. Shape: [B, seq_len, num_actions]. Defaults to None.
        saliency_map (torch.Tensor, optional): The saliency map used to compute the rewards. Shape: [B, 1, H, W]. Defaults to None.
    Returns:
        torch.Tensor: The computed rewards. Shape: [B, seq_len + 1]
        dict: Information about the action stop, including the index of the stop action and the classification info.
    """
    # Init rewards
    offset = 1 if config["predict_stop"] else 0
    rewards = torch.zeros(locations.size(0), locations.size(1)+offset).float().to(locations.device)

    scaling_correct = config["scale_reward_correct_classification"] if "scale_reward_correct_classification" in config else 1
    scaling_incorrect = config["penalty_classification_mistakes"]["scale"] if (("penalty_classification_mistakes" in config) and config["penalty_classification_mistakes"]["use"]) else 0


    if info_action_stop is not None:
        index_stop = info_action_stop["index_stop"]
        # Correct predictions generate a reward of +1 (Or scaled by the probability of the prediction if given)
        # A correct prediction is when the model predicts the target class and the action is to classify
        correct = (predictions == targets) & (actions[torch.arange(actions.size(0)), index_stop, -1] == 1)

        # If the puzzle did not have solution and the model predicted "no answer" action (2) a reward is given
        correct[targets == -1] = actions[targets == -1][torch.arange((targets == -1).sum()), index_stop[targets == -1], -1] == 2
    else:
        correct = predictions == targets
        index_stop = torch.ones(predictions.size(0), dtype=torch.long).to(locations.device) * (locations.size(1) - 1)

    incorrect = correct == 0

    correct = correct.float()
    incorrect = incorrect.float()
    if prob_prediction is not None:
        # If the confidence of the prediction is below the threshold, it is considered incorrect
        if config.get("confidece_threshold_2_consider_correct", 0.0) > 0.0:
            correct[prob_prediction < config["confidece_threshold_2_consider_correct"]] = 0.0
            incorrect[prob_prediction < config["confidece_threshold_2_consider_correct"]] = 1.0

        correct[targets != -1] *= prob_prediction[targets != -1]
        incorrect[targets != -1] *= prob_prediction[targets != -1]

    rewards[torch.arange(rewards.size(0)), index_stop] = correct[torch.arange(rewards.size(0))] * scaling_correct
    rewards[torch.arange(rewards.size(0)), index_stop] -= incorrect[torch.arange(rewards.size(0))] * scaling_incorrect


    if "out_of_time_penalty_scale" in config and info_action_stop is not None:
        # Penalty if the model did not stop at any point
        out_of_time = (info_action_stop["mask_locations"].long().sum(dim=1) == 0)
        rewards[out_of_time, -1] -= config["out_of_time_penalty_scale"]

    if config["step_penalty"]["use"]:
        rewards -= config["step_penalty"]["value"] # -value for each step
    
    # At each step the difference in confidence in the correct prediction is used as reward
    if "confidence_reward" in config and config["confidence_reward"]["use"]:
        confidence_step = probs["action_stop"]

        # print(confidence_step.size())
        # Get confidence correct prediction
        if "max" in config["confidence_reward"] and config["confidence_reward"]["max"]:
            confidence_step = confidence_step.max(dim=2)[0]
        else:
            confidence_step = confidence_step[torch.arange(confidence_step.size(0)), :, targets]

        if ("abs" in config["confidence_reward"]) and config["confidence_reward"]["abs"]:
            diff_confidence_steps = abs(confidence_step[:, 1:] - confidence_step[:, :-1])
        else:
            diff_confidence_steps = confidence_step[:, 1:] - confidence_step[:, :-1]
        rewards[:, 1:] += diff_confidence_steps * config["confidence_reward"]["scale"]
 

    # Penalty for overlapping fixations more than a threshold
    # This is done to avoid overlapping fixations in the same region of the image
    if config["overlap_penalty"]["use"]:  
        # vectorized overlap penalty
        B, T, _ = locations.shape
        H, W = config["model"]["image_size"] + 2 * config["model"]["margin"], config["model"]["image_size"] + 2 * config["model"]["margin"]
        locations = locations.long()
        # build patch‐offsets
        fix_sz = config["fixation_size"]
        half = fix_sz // 2
        if fix_sz % 2 == 0:
            d = torch.arange(-half, half, device=locations.device)
        else:
            d = torch.arange(-half, half+1, device=locations.device)
        grid_x, grid_y = torch.meshgrid(d, d, indexing="ij")
        grid_x = grid_x.flatten()   # [patch_area]
        grid_y = grid_y.flatten()
        patch_area = grid_x.numel()

        # initialize seen map (batch x H x W)
        Seen = torch.zeros(B, H, W, dtype=torch.bool, device=locations.device)

        thr   = config["overlap_penalty"]["threshold"]
        scale = config["overlap_penalty"]["scale"]

        for i in range(T):
            x = locations[:, i, 0]
            y = locations[:, i, 1]
            # compute all patch coords per batch
            xs = (x[:, None] + grid_x[None, :]).clamp(0, H-1)
            ys = (y[:, None] + grid_y[None, :]).clamp(0, W-1)

            # build a [B x H x W] boolean mask of this fixation
            patch = torch.zeros(B, H, W, dtype=torch.bool, device=locations.device)
            b_idx = torch.arange(B, device=locations.device).unsqueeze(1).expand(-1, patch_area)
            patch[b_idx, xs, ys] = True

            # compute overlap fraction with previously seen
            overlap = (Seen & patch).view(B, -1).sum(dim=1).float() / patch_area
            penalty = ((overlap - thr) / (1.0 - thr)).clamp(min=0.) * scale

            # subtract penalty at step i
            rewards[:, i] -= penalty

            # update seen regions
            Seen |= patch


    # Penalty for going out of bounds
    # Out of bounds means being in the created margin of the image
    if config.get("out_of_bounds_penalty", None) is not None and config["out_of_bounds_penalty"]["use"]:
        x = locations[:, :, 0]
        y = locations[:, :, 1]
        out_of_bounds_x = (x < config["model"]["margin"]) | (x > (config["model"]["image_size"] + config["model"]["margin"]))
        out_of_bounds_y = (y < config["model"]["margin"]) | (y > (config["model"]["image_size"] + config["model"]["margin"]))
        out_of_bounds = out_of_bounds_x | out_of_bounds_y

        # Penalty for going out of bounds
        rewards[out_of_bounds] -= config["out_of_bounds_penalty"]["value"]

    
    # Saliency reward
    # If the saliency map is given, the reward is computed based on the saliency of the locations
    if (config.get("saliency_reward", None) is not None) and (saliency_map is not None):
        if config["saliency_reward"]["name"].lower() == "difference_saliency_distance_penalty_aggregate":
            side_saliency_map = saliency_map.size(2)
            margin = config["model"]["margin"]
            image_size = config["model"]["image_size"]

            margin_saliency_map = int((margin / image_size) * side_saliency_map)
            saliency_map = nn.functional.pad(saliency_map, (margin_saliency_map, margin_saliency_map, margin_saliency_map, margin_saliency_map), mode='constant', value=0.0)

            locations = (locations / image_size) * side_saliency_map
            locations = locations.long()

            saliency_map = saliency_map.to(locations.device)

            density = torch.zeros(locations.size(0), locations.size(1)).to(locations.device) # [B, seq_len]
            for idx in range(locations.size(1)):
                density[:, idx] = saliency_map[torch.arange(saliency_map.size(0)), 0, locations[:, idx, 1], locations[:, idx, 0]] # [B, seq_len]

            # Increase of density with respect to the previous step
            diff_density_steps = density[:, 1:] - density[:, :-1]
            distance = actions[:, :, 1] # [B, seq_len-1]

            distance = torch.clamp(distance, min=0, max=config["saliency_reward"]["distance_penalty_treshold"]) * config["saliency_reward"]["distance_penalty_scale"]

            negative_differences = diff_density_steps[diff_density_steps < 0]
            negative_differences += distance[diff_density_steps < 0]
            diff_density_steps[diff_density_steps < 0] = negative_differences
            rewards[:, 1:1+diff_density_steps.size(1)] += diff_density_steps

        else:
            raise NotImplementedError(f"Saliency reward {config['saliency_reward']['name']} is not implemented.")



    return rewards, info_action_stop

