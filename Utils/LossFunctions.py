import torch
from torch.distributions import Normal
import math


def GRPO_aprox(logits, advantages):
    """
    Generalized Relative Policy Optimization (GRPO) loss approximation.
    Args:
        logits (torch.Tensor): Logits from the policy network.
        advantages (torch.Tensor): Advantages computed from the value function.
    Returns:
        torch.Tensor: Computed loss.
    """
    loss = - (torch.exp(logits -logits.detach()) * advantages.unsqueeze(2)).mean()
    return loss


def distillation_loss(student_logits, teacher_logits, temperature):
    """
    Computes the distillation loss between student and teacher logits.
    Args:
        student_logits (torch.Tensor): Logits from the student model.
        teacher_logits (torch.Tensor): Logits from the teacher model.
        temperature (float): Temperature for softmax.
    Returns:
        torch.Tensor: Computed KL divergence loss.
    """
    student_probs = torch.nn.functional.softmax(student_logits / temperature, dim=1)
    teacher_probs = torch.nn.functional.softmax(teacher_logits / temperature, dim=1)

    kl_div = torch.nn.functional.kl_div(student_probs.log(), teacher_probs, reduction='batchmean', log_target=False)
    return kl_div * (temperature**2)


def PPO_loss_v3(probs, old_probs, advantages, actions, config, info_action_stop=None):
    """
    Proximal Policy Optimization (PPO) loss function.
    Args:
        probs (torch.Tensor or dict): Current policy probabilities.
        old_probs (torch.Tensor or dict): Old policy probabilities.
        advantages (torch.Tensor): Advantages computed from the value function.
        actions (torch.Tensor): Actions taken by the agent.
        config (dict): Configuration dictionary containing training parameters.
        info_action_stop (dict, optional): Additional information for action stop prediction.
    Returns:
        torch.Tensor: Computed PPO loss.
    """
    advantages = advantages.detach()

    angle, distance = actions[:, :, 0], actions[:, :, 1]

    if config["training"]["std"]["predicting_std"]:
        mu_angle, std_angle, mu_distance, std_distance = probs[0], probs[1], probs[2], probs[3]
        old_mu_angle, old_std_angle, old_mu_distance, old_std_distance = old_probs[0], old_probs[1], old_probs[2], old_probs[3]
    else:
        if isinstance(probs, dict):
            mu_angle, std_angle, mu_distance, std_distance = probs["angle"], probs["angle_std"], probs["distance"], probs["distance_std"]
            old_mu_angle, old_std_angle, old_mu_distance, old_std_distance = old_probs["angle"], old_probs["angle_std"], old_probs["distance"], old_probs["distance_std"]
        else:
            mu_angle, std_angle, mu_distance, std_distance = probs[0], probs[1], probs[2], probs[3]
            old_mu_angle, old_std_angle, old_mu_distance, old_std_distance = old_probs[0], old_probs[1], old_probs[2], old_probs[3]


    log_prob_angle = Normal(mu_angle, std_angle).log_prob(angle)
    old_log_prob_angle = Normal(old_mu_angle, old_std_angle).log_prob(angle)

    log_prob_distance = Normal(mu_distance, std_distance).log_prob(distance)
    old_log_prob_distance = Normal(old_mu_distance, old_std_distance).log_prob(distance)

    if "exp" in config["training"]["PPO"] and config["training"]["PPO"]["exp"]:
        ratio_angle = torch.exp(log_prob_angle - old_log_prob_angle)
        ratio_distance = torch.exp(log_prob_distance - old_log_prob_distance)
        clipped_ratio_angle = torch.clamp(ratio_angle, 1 - config["training"]["PPO"]["epsilon"], 1 + config["training"]["PPO"]["epsilon"])
        clipped_ratio_distance = torch.clamp(ratio_distance, 1 - config["training"]["PPO"]["epsilon"], 1 + config["training"]["PPO"]["epsilon"])
        loss_angle = - torch.min(torch.log(ratio_angle) * advantages, torch.log(clipped_ratio_angle) * advantages)
        loss_distance = - torch.min(torch.log(ratio_distance) * advantages, torch.log(clipped_ratio_distance) * advantages)
        loss = loss_angle + loss_distance
    else:
        ratio = (log_prob_angle + log_prob_distance) - (old_log_prob_angle + old_log_prob_distance)

        clipped_ratio = torch.clamp(ratio, 1 - config["training"]["PPO"]["epsilon"], 1 + config["training"]["PPO"]["epsilon"])
        loss = - torch.min(ratio * advantages, clipped_ratio * advantages)

    if config["predict_stop"] and not config["use_ce_stop"]:
        stop = actions[:, :, 2].long()

        probs_stop = probs["action_stop"]
        old_probs_stop = old_probs["action_stop"]

        probs_stop = probs_stop.gather(2, stop.unsqueeze(2)).squeeze(2)
        old_probs_stop = old_probs_stop.gather(2, stop.unsqueeze(2)).squeeze(2)


        ratio_stop = probs_stop / old_probs_stop
        clipped_ratio_stop = torch.clamp(ratio_stop, 1 - config["training"]["PPO"]["epsilon"], 1 + config["training"]["PPO"]["epsilon"]) # -1

        loss_stop = - torch.min(torch.log(ratio_stop) * advantages, torch.log(clipped_ratio_stop) * advantages)

        loss += loss_stop

    if config["predict_stop"]:
        mask = info_action_stop["mask_locations"]
        loss[mask] = 0

        count_useful_values = (torch.where(info_action_stop["mask_locations"] == True, False, True).long()).sum()
        if count_useful_values == 0:
            print("WARNING: All values are masked")
            loss = torch.tensor(0.0, device=loss.device)
        else:
            loss = loss.sum() / count_useful_values

        
    return loss.mean()# * 2



def A2C_loss_v2(probs, advantages, actions, config, info_action_stop=None):
    """
    Advantage Actor-Critic (A2C) loss function.
    Args:
        probs (torch.Tensor or dict): Current policy probabilities.
        advantages (torch.Tensor): Advantages computed from the value function.
        actions (torch.Tensor): Actions taken by the agent.
        config (dict): Configuration dictionary containing training parameters.
        info_action_stop (dict, optional): Additional information for action stop prediction.
    Returns:
        torch.Tensor: Computed A2C loss.
    """
    advantages = advantages.detach()

    angle, distance = actions[:, :, 0], actions[:, :, 1]

    if config["training"]["std"]["predicting_std"]:
        mu_angle, std_angle, mu_distance, std_distance = probs[0], probs[1], probs[2], probs[3]
    else:
        if isinstance(probs, dict):
            mu_angle, std_angle, mu_distance, std_distance = probs["angle"], probs["angle_std"], probs["distance"], probs["distance_std"]
        else:
            mu_angle, std_angle, mu_distance, std_distance = probs[0], probs[1], probs[2], probs[3]

    if angle.shape[1] > mu_angle.shape[1]:
        angle = angle[:,  :-1]

    if distance.shape[1] > mu_distance.shape[1]:
        distance = distance[:,  :-1]


    log_prob_angle = Normal(mu_angle, std_angle).log_prob(angle)
    log_prob_distance = Normal(mu_distance, std_distance).log_prob(distance)

    action_prob = log_prob_angle + log_prob_distance 


    if advantages.size(1) != action_prob.size(1):
        loss = - (action_prob * advantages[:, :-1])
    else:
        loss = - (action_prob * advantages)

    if config["predict_stop"] and not config["use_ce_stop"] and not config.get("negative_distance_stop", False):
        stop = actions[:, :, 2].long()

        probs_stop = probs["action_stop"]

        probs_stop = probs_stop.gather(2, stop.unsqueeze(2)).squeeze(2)

        # print(probs_stop.shape)
        # print(advantages.shape)

        loss_stop = - (torch.log(probs_stop) * advantages)

    
        # print(loss.shape)
        # print(loss_stop.shape)
        if loss.shape[1] != loss_stop.shape[1]:
            loss_tmp = torch.zeros(loss_stop.shape[0], loss_stop.shape[1], device=loss_stop.device)
            # print(loss_tmp.shape)
            # print(loss.shape)
            # print(loss_stop.shape)  
            loss_tmp[:, :-1] = loss
            loss = loss_tmp
            del loss_tmp

        loss += loss_stop

    if config["predict_stop"]:
        mask = info_action_stop["mask_locations"]
        # print(info_action_stop["index_stop"][0])

        # print(mask.shape)
        # print(loss.shape)
        # print(mask[0, :])
        if mask.shape[1] != loss.shape[1]:
            mask = mask[:, :-1]

        loss[mask] = 0

        count_useful_values = (torch.where(info_action_stop["mask_locations"] == True, False, True).long()).sum()
        if count_useful_values == 0:
            print("WARNING: All values are masked")
            loss = torch.tensor(0.0, device=loss.device)
        else:
            loss = loss.sum() / count_useful_values

        
    return loss.mean() 


def A2C_loss_stop(probs, advantages, actions, info_action_stop, config):
    """
    A2C loss function for stop action prediction.
    Args:
        probs (dict): Current policy probabilities.
        advantages (torch.Tensor): Advantages computed from the value function.
        actions (torch.Tensor): Actions taken by the agent.
        info_action_stop (dict): Additional information for action stop prediction.
        config (dict): Configuration dictionary containing training parameters.
    Returns:
        torch.Tensor: Computed A2C loss for stop action prediction.
    """
    advantages = advantages.detach()

    if not config.get("only_stop", False):
        angle, distance = actions[:, :, 0], actions[:, :, 1]

        mu_angle, std_angle, mu_distance, std_distance = probs["angle"], probs["angle_std"], probs["distance"], probs["distance_std"]

        log_prob_angle = Normal(mu_angle, std_angle).log_prob(angle)
        log_prob_distance = Normal(mu_distance, std_distance).log_prob(distance)

    if config.get("negative_distance_stop", False):
        action_prob = log_prob_angle + log_prob_distance
    elif not config["predict_stop"] and config["predict_scaling_fixation"]:
        mu_scaling = probs["scale"]
        std_scaling = probs["distance_std"]
        log_prob_scaling = Normal(mu_scaling, std_scaling).log_prob(actions[:, :, 2])

        action_prob = log_prob_angle + log_prob_distance + log_prob_scaling
        action_prob = action_prob[:, :-1]
    elif config.get("only_stop", False):
        stop_act = actions[:, :, 2].long()
        probs_stop = probs["action_stop"]
        probs_stop = probs_stop.gather(2, stop_act.unsqueeze(2)).squeeze(2)
        action_prob = torch.log(probs_stop)
    else:
        probs_stop, stop = probs["action_stop"], actions[:, :, 2].long()
        probs_stop = probs_stop.gather(2, stop.unsqueeze(2)).squeeze(2)
        action_prob = log_prob_angle + log_prob_distance + torch.log(probs_stop)

    loss = - (action_prob * advantages)

    if info_action_stop is not None:
        mask = info_action_stop["mask_locations"][:, :-1]

        loss[mask] = 0
        count_useful_values = (torch.where(info_action_stop["mask_locations"] == True, False, True).long()).sum()

        loss.sum() / count_useful_values

    return loss.mean()

