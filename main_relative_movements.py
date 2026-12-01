import torch
from tqdm import tqdm
import wandb
import os
import sys
import yaml

from Models import define_network
from Utils import check_config, load_dataset, load_config
from Utils.LossFunctions import PPO_loss_v3, A2C_loss_v2, distillation_loss, A2C_loss_stop
from Utils.RewardFunctions import compute_rewards_gaussian_v2, compute_rewards_images, compute_advantages_A2C, compute_rewards_puzzle

# Path to save the model weights
MODEL_WEIGHTS_PATH = os.environ.get("MODEL_WEIGHTS_PATH", ".")  # root dir containing ModelsWeights/
ROOT = os.path.dirname(os.path.abspath(__file__))
print("Root path: ", ROOT)

if len(sys.argv) < 2:
    print("Usage: python main_PPO_MNIST.py <Reltative path to config file in root directory>")
    sys.exit(1)


# Function to compute the entropy of a distribution
def distribution_entropy(outputs):
    # To increase the uncertainty of the model in the regions non posible to classify (Shannon entropy)
    outputs = torch.nn.functional.softmax(outputs, dim=1)
    uncertainty = torch.sum(-outputs * torch.log2(outputs), dim=1)
    return torch.mean(uncertainty)

def evaluate_model(model, dataloader, criterion, config, device):
    """
    Evaluates the model on the given dataloader and returns the average loss and accuracy.

    Args:
        model: The model to evaluate.
        dataloader: The dataloader to use for evaluation.
        criterion: The loss function to use.
        config: The configuration dictionary.
        device: The device to use for evaluation (CPU or GPU).
    Returns:
        loss: The average loss over the dataset.
        correct: The number of correct predictions or a dictionary with the number of correct predictions for each window if `visualize_accuracy_for_each_window` is True.
        total: The total number of samples in the dataset or a dictionary with the total number of samples for each window if `visualize_accuracy_for_each_window` is True.
    """
    model.eval()
    running_loss = 0
    if config["visualize_accuracy_for_each_window"]:
        correct = {window: 0 for window in range(model.num_windows)}
        total = {window: 0 for window in range(model.num_windows)}
    else:
        correct = 0
        total = 0

    with torch.no_grad():
        for batch in tqdm(dataloader):
            # Getting the batch data
            if config["dataset"].get("puzzle", False):
                images, low_res_images, labels = batch[0], batch[1], batch[4]+1
                low_res_images = low_res_images.to(device)
            else:
                images, labels = batch[0], batch[1]
                if config["dataset"]["surface_v2"]:
                    gaussians = batch[2]

            
            images = images.to(device)
            labels = labels.to(device)


            # If using puzzle dataset, the model receives the low resolution images
            if config["dataset"].get("puzzle", False):
                outputs = model(images, low_res_images, std=0.0, correct_predictions=labels, classificationEachStep=config["visualize_accuracy_for_each_window"], softmaxSampling=False)
                y = outputs[0]
                if config["predict_stop"]:
                    info_action_stop = outputs[-1]
                
            # If also predicting global locations of fixations
            elif config["training"]["mse"]["use"]:
                outputs = model(images, std=0.0, correct_predictions=labels, classificationEachStep=config["visualize_accuracy_for_each_window"], softmaxSampling=False)
                y = outputs[0]
                if config["predict_stop"]:
                    info_action_stop = outputs[-1]
            else:
                y = model(images, std=0.0, classificationEachStep=config["visualize_accuracy_for_each_window"], softmaxSampling=False)[0]
            
            # If set computes the correct predictions for each fixation 
            useful_samples = labels != -1
            if config["visualize_accuracy_for_each_window"]:
                _, predicted = torch.max(y, 2)
                num_windows = predicted.size(1)

                for window in range(num_windows):
                    if window not in correct.keys():
                        correct[window] = 0
                        total[window] = 0
                        
                    total[window] += labels.size(0)
                    correct[window] += (predicted[:, window][useful_samples] == labels[useful_samples]).sum().item()

                # If predicting the stop action, the loss is computed for the sample where the stop action is predicted
                if config["predict_stop"]:
                    loss = criterion(y[torch.arange(y.size(0)), info_action_stop["index_stop"], :][useful_samples], labels[useful_samples])
                else:
                    loss = criterion(y[:, -1, :], labels)

            else:
                # In case of not using the classification for each fixation, the last prediction is used
                _, predicted = torch.max(y, 1)
                total += labels.size(0)
                correct += (predicted[useful_samples] == labels[useful_samples]).sum().item()

                loss = criterion(y[useful_samples], labels[useful_samples])

            running_loss += loss.cpu().item()

    return running_loss / len(dataloader), correct, total

# Load the configuration file
MODEL_NAME, SETUP_PATH, config = load_config(ROOT, sys.argv[1])

print("Experiment name: ", MODEL_NAME)
print("Loaded config file in: ", SETUP_PATH)

if not os.path.exists(f'{MODEL_WEIGHTS_PATH}/ModelsWeights/{MODEL_NAME}'):
    os.makedirs(f'{MODEL_WEIGHTS_PATH}/ModelsWeights/{MODEL_NAME}')

if "seed" in config:
    torch.manual_seed(config["seed"])
else:
    torch.manual_seed(0)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

config["model"]["device"] = device
config = check_config(config)

model = define_network(config["model"])
model.to(device)


# If a pretrained model is used, load the weights
if config["load_pretrained"].get("use", False):
    model.load_state_dict(torch.load(f"{MODEL_WEIGHTS_PATH}/ModelsWeights/{config['load_pretrained']['run_name']}/{config['load_pretrained']['run_name']}.pth", map_location=device))

# If distillation is used, load the distillation model weights
if config.get("distillation", {}).get("use", False):
    config["distillation"]["model"]["device"] = device
    distillation_model = define_network(config["distillation"]["model"])
    distillation_model.load_state_dict(torch.load(f"{MODEL_WEIGHTS_PATH}/ModelsWeights/{config['distillation']['run_name']}/{config['distillation']['run_name']}.pth", map_location=device))
    distillation_model.to(device)
    distillation_model.eval()

# If using PPO, a second model is initialized to store the old model weights during training
counter_update = 0 # Counter to keep track since the last update of the old model
if "PPO" in config["training"]:
    old_model = define_network(config["model"])
    old_model.load_state_dict(model.state_dict())
    old_model.eval()
    old_model.to(device)

(train_dataset, val_dataset, testdataset), (trainloader, valloader, testloader) = load_dataset(config)

print(f'Training data size: {len(train_dataset)}')
print(f'Validation data size: {len(val_dataset)}')
print(f'Test data size: {len(testdataset)}')


# Cross entropy loss for classification
criterion = torch.nn.CrossEntropyLoss()

# If the model predicts the global location of the fixaation, the MSE loss is used
if config["training"]["mse"]:
    mse = torch.nn.MSELoss()

# Optimizer and learning rate scheduler
optimizer = torch.optim.AdamW(model.parameters(), lr=config["training"]["learning_rate"])
lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=config["training"]["step_size_lr"], gamma=config["training"]["gamma_lr"])


# In case of using pretrained weights and only learning the layers corresponding to RL
if config.get("only_learn_rl", False):
    print("Freezing all layers except the RL layers")
    list_excluded_layers = ["loc.", "value_pred"]
    model.freeze_all(exception_list=list_excluded_layers, partial_names=True)

# If only the layers correponding to the stop action are trained, the rest of the layers are frozen 
# (Value function is also learned so the reward function can be changed)
if config.get("only_stop", False):
    print("Freezing all layers except the stop layer")
    list_excluded_layers = ["stop", "value_pred"]
    model.freeze_all(exception_list=list_excluded_layers, partial_names=True)

# Freezing the classifier if specified in the config
if config["training"].get("freeze_classifier", False):
    model.freeze_classifier()

if config.get("fixed_policy", False):
    model.freeze_policy()

# Early stopping setup
counter = 0
if config["training"]["early_stopping_criteria"] == "loss":
    best_val_loss = float('inf')
elif config["training"]["early_stopping_criteria"] == "accuracy":
    best_val_loss = 0
else:
    raise NotImplementedError(f"Early stopping criteria '{config['training']['early_stopping_criteria']}' not implemented")

# Standard deviation for sampling setup
# Can be different for angle and distance or the same value for both
if config["training"]["std"]["angle_and_distance_fixed"]:
    std_angle = torch.tensor(config["training"]["std"]["init_angle"])
    std_distance = torch.tensor(config["training"]["std"]["init_distance"])
    std = {"angle": std_angle, "distance": std_distance}
    config["training"]["std"]["min_angle"] = torch.tensor(config["training"]["std"]["min_angle"])
    config["training"]["std"]["min_distance"] = torch.tensor(config["training"]["std"]["min_distance"])

    print(f"Initial std angle: {std_angle}, Initial std distance: {std_distance}")
    print(f"Min std angle: {config['training']['std']['min_angle']}, Min std distance: {config['training']['std']['min_distance']}")
    print(f"Decay std angle: {config['training']['std']['angle_decay']}, Decay std distance: {config['training']['std']['distance_decay']}")
else:
    std = config["training"]["std"]["init"]


# To start with a small number of fixations and as training advances, increase the number of fixations (Not used in the moment)
if config["fixation_curriculum"]["use"]:
    num_fixations = config["fixation_curriculum"]["starting_num_fixations"]
    fixation_increase_step = config["fixation_curriculum"]["fixation_increase_step"]
    num_epochs_to_increase = config["fixation_curriculum"]["num_epochs_to_increase"]
    epochs_since_last_fixation_step = 0

    model.num_windows = num_fixations
    if "PPO" in config["training"]:
        old_model.num_windows = num_fixations


# Wandb for tracking
wandb.init(project='ScanPath-Attention-RelativeMovements', name=MODEL_NAME, config=config)
wandb.watch(model)

# Train the network
for epoch in range(config["training"]["num_epochs"]):
    print("Training")
    model.train()
    model.training = True

    running_loss_CE, running_loss_actor, running_loss_critic = 0, 0, 0
    for batch_num, batch in enumerate(tqdm(trainloader)):
        # Getting the batch data
        if config["dataset"].get("puzzle", False):
            images, low_res_images, saliency_map, labels = batch[0], batch[1], batch[2], batch[4]+1
            low_res_images = low_res_images.to(device)
        else:
            images, labels = batch[0], batch[1]
            if config["dataset"]["surface_v2"]:
                gaussians = batch[2]
                # coordinates = batch[3] # Not used at the moment
            else:
                gaussians = torch.zeros((images.shape[0], 1, images.shape[2], images.shape[3]), device=device)  

        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()

        # Inference of the model
        info_action_stop = None
        # If using the puzzle dataset, the model receives the low resolution images
        if config["dataset"].get("puzzle", False): 
            y_pred, probs, state_values, actions, locations, pred_loc, info_action_stop = model(images, low_res_images, std=std)
        # If also predicting global locations of fixations and not predicting stop action
        elif config["training"]["mse"]["use"] and not config["predict_stop"]: 
            y_pred, probs, state_values, actions, locations, pred_loc = model(images, std=std)
        # If predicting stop action, using MSE loss and keeping track of the first correct classification
        elif config["training"]["mse"]["use"] and config["predict_stop"] and config["model"].get("keep_track_first_correct_classification", False): 
            y_pred, probs, state_values, actions, locations, pred_loc, info_action_stop = model(images, std=std, correct_predictions=labels)
        # If predicting stop action, using MSE loss and NOT keeping track of the first correct classification
        elif config["training"]["mse"]["use"] and config["predict_stop"]:
            y_pred, probs, state_values, actions, locations, pred_loc, info_action_stop = model(images, std=std)
        # If using stop action but not predicting the global locations of fixations
        elif config["predict_stop"]:   
            y_pred, probs, state_values, actions, locations, info_action_stop = model(images, std=std)
        else:
            y_pred, probs, state_values, actions, locations = model(images, std=std)

        # Inference of the old version of the model for PPO
        if "PPO" in config["training"]:
            with torch.no_grad():
                model_pred = old_model(images, std=std, softmaxSampling=config["training"]["softmax_sampling"])
                old_y_pred, old_probs = model_pred[0], model_pred[1]


        if not config["fixed_policy"]:

            # If the classification rewwards are scaled by the probability of the prediction, probabilities are computed
            prob_pred = None
            if config["training"]["scaled_rewards"]:
                prob_pred = torch.nn.functional.softmax(y_pred, dim=1)
                
                if config["training"].get("scaled_rewards_max_prob", False):
                    # Getting the probability of the predicted class
                    prob_pred = prob_pred.max(dim=1)[0]
                else:
                    # Getting the probability of the correct class
                    prob_pred = prob_pred[torch.arange(prob_pred.size(0)), labels]
                
            # Model predictions
            predictions = y_pred.argmax(dim=1)

            # Computing the rewards according to the dataset being used
            if config["dataset"].get("surface_v2", False):
                rewards, info_action_stop = compute_rewards_gaussian_v2(predictions, labels, locations, gaussians, config, prob_prediction=prob_pred, info_action_stop=info_action_stop, actions=actions, probs=probs)
            elif config["dataset"].get("puzzle", False):
                rewards, info_action_stop = compute_rewards_puzzle(predictions, labels, locations, config, prob_prediction=prob_pred, info_action_stop=info_action_stop, actions=actions, probs=probs, saliency_map=saliency_map)
            elif config["dataset"].get("resize", False) or config["dataset"].get("mnist", False):
                rewards = compute_rewards_images(predictions, labels, locations, images, config, prob_prediction=prob_pred, probs=probs)
            else:
                raise NotImplementedError("Only implemented for MNIST, Resize, Surface V2 and puzzle datasets")
            
            # Obtaining the rewards for the actions performed (First fixation is randomly sampled)
            rewards = rewards[:, 1:] 
            
            # Computing the advantages for the Actor-Critic algorithm
            advantages = compute_advantages_A2C(rewards, state_values, config["discount_factor"], info_action_stop=info_action_stop)
        

            # Loss of the critic network
            if info_action_stop is None:
                loss_critic = advantages.pow(2).mean()
            else: # If the stop action is used, critic loss is computed only for the states before it predicted stop
                loss_critic = advantages[~info_action_stop["mask_locations"][:, :-1]].pow(2).mean()
                
            # Normalitzation of advantages
            if config["training"].get("normalize_advantages", False): 
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            # Selecting the actor loss function according to the training method
            if config["training"].get("PPO", False):
                loss_actor = PPO_loss_v3(probs, old_probs, advantages, actions, config=config, info_action_stop=info_action_stop)
            elif config["training"].get("A2C_STOP", False):
                loss_actor = A2C_loss_stop(probs, advantages, actions, info_action_stop=info_action_stop, config=config)
            elif config["training"].get("A2C", False):
                loss_actor = A2C_loss_v2(probs, advantages, actions, config=config, info_action_stop=info_action_stop)
            else:
                raise NotImplementedError("Only implemented for PPO and A2C")
            
            # Loss clipping for the actor loss
            if config["training"]["loss_clipping"]["clipping"]:
                loss_actor = torch.clamp(loss_actor, -config["training"]["loss_clipping"]["value"], config["training"]["loss_clipping"]["value"])


        # Samples to use in CE (This is used for puzzle dataset where there a images without answer)
        useful_samples = labels != -1
        if config["fixed_policy"]: 
            # If the policy is fixed, the loss is computed only with CE
            loss = criterion(y_pred[useful_samples], labels[useful_samples])
            loss_CE = loss.detach()

        # In the case of only learning the RL layers, only actor and critic losses are computed
        elif config.get("only_learn_rl", False):
            loss = loss_actor + loss_critic
        
        # If the model predicts the global location of fixations
        elif config["training"]["mse"]["use"]:
            loss_CE = criterion(y_pred[useful_samples], labels[useful_samples])
            entropy_loss = torch.tensor(0.0, device=device)

            # Entropy loss is computed only if the config specifies it and there are samples without answer
            if (config["training"].get("entropy_loss_weight", None) is not None) and ((~useful_samples).sum() > 0):
                entropy_loss = distribution_entropy(y_pred[~useful_samples])
            
            # Loss for the predicted global location of fixations vs the actual used locations
            loss_mse = mse(pred_loc, locations[:, 1:].float()/(config["model"]["image_size"]+config["model"]["margin"]*2))

            # Distillation loss is computed if specified
            loss_distill = 0
            if ("distillation" in config) and config["distillation"]["use"]:
                out_distill = distillation_model.forward_distillation(images, locations=locations.long())
                loss_distill = distillation_loss(y_pred, out_distill, config["distillation"]["temperature"])
                loss_distill_log = loss_distill.item()
                loss_distill *= config["distillation"]["weight"]

            loss = loss_CE + (loss_actor + loss_critic) * config["training"]["scaling_factor_a2c"] + loss_mse * config["training"]["mse"]["weight"] + loss_distill + entropy_loss * config["training"].get("entropy_loss_weight", 0)
        else: 
            # When not predicting the global location of fixations
            loss_CE = criterion(y_pred[useful_samples], labels[useful_samples])
            loss = loss_CE + (loss_actor + loss_critic) * config["training"]["scaling_factor_a2c"]


        # If the model learns to stop using supervised learning
        # (The model is trained to predict the stop when the classification is confident enough)
        if config["predict_stop"] and config["use_ce_stop"]:
            idx_confident = info_action_stop["classification_info"]
            predictions_stop = probs["action_stop_no_prob"]
            labels_stop = torch.ones((predictions_stop.size(0), predictions_stop.size(1)), dtype=torch.long).to(device)

            # Setting the labels for the stop action
            for i in range(labels_stop.size(1)):
                label_stop_step = (i >= idx_confident) & info_action_stop["condition_met"]
                labels_stop[:, i] = (~label_stop_step).long()

            # Change size from [B, Seq, 2] to [B*Seq, 2]
            predictions_stop = torch.cat([predictions_stop[:, i, :] for i in range(predictions_stop.size(1))], dim=0)
            labels_stop = torch.cat([labels_stop[:, i] for i in range(labels_stop.size(1))], dim=0)

            loss_CE_stop =  torch.nn.functional.cross_entropy(predictions_stop, labels_stop, reduction="mean")
            loss += loss_CE_stop

        loss.backward()
        optimizer.step()

        running_loss_CE += loss.item()
        if not config["fixed_policy"]:
            running_loss_actor += loss_actor.item() / config["training"]["scaling_factor_a2c"]
            running_loss_critic += loss_critic.item() / config["training"]["scaling_factor_a2c"]


        # Logging metrics to wandb
        if batch_num % config["log_interval"] == 0:
            log_dict = {'batch_idx': batch_num + epoch * len(trainloader)}

            if not config.get("only_learn_rl", False):
                log_dict.update({'Batch loss (CE)': loss_CE.item()})

            if not config["fixed_policy"]:
                log_dict.update({'Batch loss (Actor)': loss_actor.item() / config["training"]["scaling_factor_a2c"], 'Batch Loss': loss.item(), 
                                'Batch Reward (All Steps)': rewards.mean().item(), "Batch Reward (Last Step)": rewards[:, -1].mean().item(),
                                'Batch loss (Critic)': loss_critic.item() / config["training"]["scaling_factor_a2c"]})
            
            if config["training"]["mse"]["use"] and not config["fixed_policy"] and not config.get("only_learn_rl", False):
                log_dict.update({'Batch loss (MSE)': loss_mse.item()})

            if ("distillation" in config) and config["distillation"]["use"]:
                log_dict.update({'Batch loss (Distillation)': loss_distill_log})

            if config["training"]["std"]["predicting_std"] and not config["training"]["angle_cls"]:
                if isinstance(probs, dict):
                    log_dict.update({'Batch pred std distance':probs["distance_std"].mean().item(), "Mean distance pred":probs["distance"].mean().item(),
                                    'Batch pred std angle':probs["angle_std"].mean().item(), "Mean angle pred":probs["angle"].mean().item()})
                else:
                    log_dict.update({'Batch pred std distance':probs[3].mean().item(), "Mean distance pred":probs[2].mean().item(),
                                'Batch pred std angle':probs[1].mean().item(), "Mean angle pred":probs[0].mean().item()})
            elif config["training"]["angle_cls"]:   
                log_dict.update({'Batch pred std distance':probs[2].mean().item(), "Mean distance pred":probs[1].mean().item(),
                                "Mean angle pred":probs[0].mean().item(), "Std Angle Predictions":probs[0].std().item()})
            else:
                if isinstance(probs, dict):
                    log_dict.update({'Batch used std distance':probs["distance_std"].mean().item(), "Mean distance pred":probs["distance"].mean().item(),
                                    'Batch used std angle':probs["angle_std"].mean().item(), "Mean angle pred":probs["angle"].mean().item()})
                else:
                    log_dict.update({'Batch used std distance':probs[3].mean().item(), "Mean distance pred":probs[2].mean().item(),
                                'Batch used std angle':probs[1].mean().item(), "Mean angle pred":probs[0].mean().item()})
                    
            if info_action_stop is not None:
                log_dict.update({'Batch stop idx': info_action_stop["index_stop"].float().mean().item()})

            if config["predict_stop"] and config["use_ce_stop"]:
                log_dict.update({'Batch stop CE loss': loss_CE_stop.item()})

            if config.get("predict_scaling_fixation", False):
                log_dict.update({'Batch scaling': probs["scale"].mean().item()})

            if (config["training"].get("entropy_loss_weight", None) is not None) and (useful_samples.sum() > 0):
                log_dict.update({'Batch entropy loss': entropy_loss.item()})
                
        wandb.log(log_dict)

        # If using PPO, the old model is updated every `update_freq` steps
        if config["training"].get("PPO", False) and (counter_update >= config["training"]["PPO"]["update_freq"]):
            old_model.load_state_dict(model.state_dict())
            counter_update = 0
        counter_update += 1

    wandb.log({'Training Loss (CE)': running_loss_CE / len(trainloader), 'epoch': epoch, 'Training Loss (Actor)': running_loss_actor / len(trainloader), 
               'Training Loss (Critic)': running_loss_critic / len(trainloader)})

    print("Validation")
    model.eval()
    num_windows = model.num_windows
    val_loss, correct, total = evaluate_model(model, valloader, criterion, config, device)

    log_dict = {"Validation Loss (CE)": val_loss, 'epoch':epoch}

    if config["visualize_accuracy_for_each_window"]:
        for window in range(num_windows):
            log_dict[f'Validation accuracy window {window+1}'] = correct[window] / total[window]

        correct = correct[num_windows-1]
        total = total[num_windows-1]
    else:
        log_dict['Validation accuracy'] = correct / total

    wandb.log(log_dict)

    # Squeduling
    if config["training"]["std"]["angle_and_distance_fixed"]:
        std_angle = max(config["training"]["std"]["min_angle"], std["angle"] * config["training"]["std"]["angle_decay"])
        std_distance = max(config["training"]["std"]["min_distance"], std["distance"] * config["training"]["std"]["distance_decay"])
        std = {"angle": std_angle, "distance": std_distance}
    else:
        std = max(config["training"]["std"]["min"], std * config["training"]["std"]["decay"])

    lr_scheduler.step()

    if config["fixation_curriculum"]["use"]:
        epochs_since_last_fixation_step += 1
        if epochs_since_last_fixation_step >= num_epochs_to_increase:
            num_fixations += fixation_increase_step
            num_fixations = min(num_fixations, config["model"]["num_windows"]) # In case of an increase in the number of fixations
            num_fixations = max(num_fixations, 1) # In case of a decrease in the number of fixations

            epochs_since_last_fixation_step = 0

            model.num_windows = num_fixations

            if "PPO" in config["training"]:
                old_model.num_windows = num_fixations

        log_dict['Number of fixations'] = num_fixations


    # Early stopping criteria
    counter += 1
    if (config["training"]["early_stopping_criteria"] == "loss") and (val_loss < best_val_loss):
        best_val_loss = val_loss
        torch.save(model.state_dict(), f'{MODEL_WEIGHTS_PATH}/ModelsWeights/{MODEL_NAME}/{MODEL_NAME}.pth')
        torch.save(model, f'{MODEL_WEIGHTS_PATH}/ModelsWeights/{MODEL_NAME}/{MODEL_NAME}_complete.pt')
        counter = 0
    elif (config["training"]["early_stopping_criteria"] == "accuracy") and (correct / total > best_val_loss):
        best_val_loss = correct / total
        torch.save(model.state_dict(), f'{MODEL_WEIGHTS_PATH}/ModelsWeights/{MODEL_NAME}/{MODEL_NAME}.pth')
        torch.save(model, f'{MODEL_WEIGHTS_PATH}/ModelsWeights/{MODEL_NAME}/{MODEL_NAME}_complete.pt')
        counter = 0

    if counter > config["training"]["patience"]:
        break

    torch.save(model.state_dict(), f'{MODEL_WEIGHTS_PATH}/ModelsWeights/{MODEL_NAME}/{MODEL_NAME}_last_epoch_available.pth')

# Loading the best model in the validation set during training
model.load_state_dict(torch.load(f'{MODEL_WEIGHTS_PATH}/ModelsWeights/{MODEL_NAME}/{MODEL_NAME}.pth'))
model.eval()

print("Testing")
loss_test, correct, total = evaluate_model(model, testloader, criterion, config, device)

log_dict = {"Test Loss (CE)": loss_test / len(testloader)}

if config["visualize_accuracy_for_each_window"]:
    for window in range(num_windows):
        log_dict[f'Test accuracy window {window+1}'] = correct[window] / total[window]

    correct = correct[num_windows-1]
    total = total[num_windows-1]

log_dict['Test accuracy'] = correct / total

wandb.log(log_dict)

wandb.finish()