# Fixation-Guided Visual Attention Models with Transformers

Transformer-based models have achieved remarkable success in fields such as Natural Language Processing and Computer Vision, largely because of their self-attention mechanism. However, they also come with significant drawbacks, including substantial data requirements and high computational costs. This work aims to reduce their computational cost in the Computer Vision domain by introducing a visual attention model inspired by the human visual system. The proposed end-to-end architecture processes images sequentially, focusing on small, model-predicted regions (fixations). In contrast to previous approaches, we introduce a new fixation-generation action based on relative movements. We show that this method enables the model to selectively attend to relevant regions of the image, reducing the computational resources spent in the non-informative areas.

**Full report (Bachelor's thesis, UAB Digital Repository):** [ddd.uab.cat/record/317802](https://ddd.uab.cat/record/317802)

## Table of Contents
* [Model Architecture](#model-architecture)
    *  [Example Inference](#example-inference)
* [Getting Started](#getting-started)
* [Directory Structure](#directory-structure)
* [How To Prepare Datasets](#how-to-prepare-datasets)
* [Usage](#usage)
    * [How To Add New Models](#how-to-add-new-models)
    * [Pre-training Procedure](#pre-training-procedure)
    * [How to Train with Reinforcement Learning (RL)](#how-to-train-with-reinforcement-learning-rl)
    * [How to Evaluate Models](#how-to-evaluate-models)
* [Visualizing Model Behavior](#visualizing-model-behavior)
    *  [Image Generation](#image-generation)
    *  [Video Generation](#video-generation)

## Model Architecture

Our model is a transformer decoder designed for classification, which receives a sequence of fixations as input. These fixations are processed sequentially, and at each step, the model predicts the location of the next fixation it will attend to. 

In the figure below there is an overview of the model architecture. The CNN encodes each fixation, which is combined with a positional encoding and processed by a transformer decoder. Using the hidden state from the transformer, the action module predicts the next fixation location, the value head estimates the state value, and the classification head produces the final prediction, either after a fixed number of fixations or, when applicable, when the model decides to stop generating fixations. More details are available in the report.

<img alt="Model Architecture" src="Attachments/Architecture.png" />

###  Example Inference

The following animation is an example of the agent generating a fixation based visual search to identify a digit in the Resized MNIST with Surfaces dataset. In this case the model has the capability of predicting at each step whether to continue or stop generating fixations.

<div style="text-align: center;">
    <img src="Attachments/ExampleStop.gif" />
</div>

## Getting Started


### 1. Set up the environment:
   
The project uses **Conda** for environment management, with support for a **pip-based setup** as well. Environment files for both **CUDA 11** and **CUDA 12** are available in the `./Environment` folder. Choose either a Conda environment or a Python virtual environment using pip.

#### Using Conda:

    conda env create -f Environment/Attention_cuda12.yml

#### Using pip and venv:

    python -m venv Attention
    source Attention/bin/activate   # On Windows: Attention\Scripts\activate
    
    # Install dependencies (example for CUDA 12; CUDA 11 also available)
    pip install -r Environment/requirements_server_cuda12.txt

### 2. Activate the environment:

#### Using Conda:

    conda activate Attention 

#### Python virtual environment:

    source Attention/bin/activate   # On Windows: Attention\Scripts\activate

### 3. Set where model weights are stored (optional):

Training scripts save weights to `$MODEL_WEIGHTS_PATH/ModelsWeights/<model_name>/`, and the evaluation and visualization scripts load them from the same place. If the variable is not set, it defaults to the current working directory. All scripts should therefore be run from the repository root, or the variable should be set explicitly before training:

    export MODEL_WEIGHTS_PATH=/path/to/weights

The Learning-to-Stop configurations (`Setups/AblationStudies_Report/AblationStudy_LearningToStop/`) also load a pretrained CNN from `cnn_path`. Relative `cnn_path` values are resolved under `MODEL_WEIGHTS_PATH` as well, so these weights are expected at `$MODEL_WEIGHTS_PATH/ModelsWeights/Pretraining/CNN_MNIST.pth`.


## Directory Structure

```bash
└── Visual-Attention-With-Transformers/
    ├── main_pretrain.py            # Script for pre-training models on a classification task.
    ├── main_relative_movements.py  # Main script for training with reinforcement learning (RL) and supervised learning.
    ├── evalAccuracyCls.py          # Evaluation of pretrained models.
    ├── evalAccuracy.py             # Evaluates models that generate its fixations without stop capability.
    ├── evalAccuracyStopPred.py     # Evaluates models that generate its fixations with stop capability.
    ├── VisualizePositions.py       # Visualizes positions of fixations used for models without RL.
    ├── VisualizePositionsRelativeMovements.py # Visualizes the trajectories made by the model with relative movements.
    ├── VisualizePositionsRelativeMovementsGIF.py # Creates videos of the trajectories made by the models with relative movements.
    │
    ├── Environment/                # Environment and dependency files.
    │   ├── Attention_cuda12.yml    # Conda environment for cuda 12
    │   ├── requirements_server_cuda11.txt # pip requirements for cuda 11
    │   └── requirements_server_cuda12.txt # pip requirements for cuda 12
    │
    ├── Models/                     # Model architecture definitions.
    │   ├── __init__.py             # Handles dynamic model loading.
    │   ├── CNN_MNIST.py            # Core CNN of the model.
    │   ├── Modules.py              # Core components like PositionalEncoding and patch extraction.
    │   ├── Transformer_RelativeMovements_FixedFixations_arch.py # Model with a fixed amount of fixations
    │   ├── Transformer_A2C_RelativeMovements_PretrainedModelForStop_arch.py # Model to add stop capability to a model with fixed fixations
    │   ├── Transformer_A2C_RelativeMovements_Stop_arch.py # Model with stop capability
    │
    │
    ├── Setups/                     # YAML configuration files for experiments.
    │   └── AblationStudies_Report/ # Configurations for experiments shown in the report.
    │       ├── AblationStudy_FindTheNumber/ # Setups of the comparisons shown in the report of Find The Number task
    │       │   ├── A2C_NoSurface/
    │       │   │   └── ...
    │       │   ├── A2C_Surface/
    │       │   │   └── ...
    │       │   └── PPO_Surface/
    │       │       └── ...
    │       ├── AblationStudy_LearningToStop/ # Setups of the comparisons shown in the report of Learning To stop task
    │       │   ├── NotPretrained/
    │       │   │   └── ...
    │       │   └── Pretrained_OnlyLearningStop/
    │       │       └── ...
    │       └── Pretraining/ # Setups for pretraining
    │           └── ...
    │
    └── Utils/                      # Utility scripts and helper functions.
        ├── __init__.py             # Handles config checking and dataset loading utilities.
        ├── Dataloaders.py           # Custom PyTorch Dataset and DataLoader classes.
        ├── LossFunctions.py        # RL loss functions (PPO, A2C).
        ├── RewardFunctions.py      # Functions for calculating rewards.
        ├── GenVisualizationRandomVsRL.py # Comparison of performance for each fixation between two models. 
        ├── generate_NoiseTestDataset.py # Code to generate a validation and test set for MNIST with noise
        ├── generate_ResizedDataset.py # Code to Generate Resized MNIST dataset
        └── generateRandomSurfaceDataset.py # Code to Generate Resized MNIST with spatial information dataset
```

## How To Prepare Datasets

During the project several datasets have been used. All datasets are stored in `./data` by default (the `root` used in the configs). While standard MNIST is downloaded automatically, the custom datasets need to be generated first.


<div align="center">
  <img src="Attachments/ExampleImagesDataset.png" width="400"/>
</div>

### Resized MNIST: 

MNIST digits are placed randomly on a larger black image.

    # `NEW_SIZE` defaults to 50, as used by the configs in `Setups/`. Adjust it in the script if needed.
    python Utils/generate_ResizedDataset.py

### Resized MNIST With Spatial Information:
Resized MNIST dataset variation which incorporates global spatial information about the digit location at each fixation. This is achieved by overlaying a random surface based on a Gaussian distribution centered on the digit position.

    # adjust `RESOLUTION` and `PATH` in the script as needed.
    python Utils/generateRandomSurfaceDataset.py



## Usage

All training, evaluation, and visualization scripts are executed from the command line, requiring a relative path to a YAML configuration file as an argument. If your YAML configuration file is located at `./Setups/Experiment.yaml`, you can simply use `Experiment` as the argument, instead of the full relative path.

The configuration files used for the ablation studies in the report are located in `./Setups/AblationStudies_Report/`. These files can serve as a starting point for new experiments.

### How To Add New Models

The project uses a dynamic instantiation system. To add a new model:
1.  Create a new Python file in `Models/` ending with `_arch.py` (e.g., `MyNewModel_arch.py`).
2.  Define your model class inside this file (e.g., `class MyNewModel(nn.Module): ...`).
3.  In your YAML configuration file, set `model: model_arch: 'MyNewModel'`.
The `Models/__init__.py` script will automatically instantiate your model class when you use the provided training, evaluation, or visualization scripts. This allows for easy integration of new models.

### Pre-training Procedure

Pre-training is crucial for initializing the model's CNN feature extractor, transformer decoder, and classifier, providing a solid foundation for subsequent reinforcement learning (RL).

The `main_pretrain.py` script trains the model on a classification task using a sequence of pre-defined fixations. These fixations can be configured to be either "correct" (focused on the object of interest) or "incorrect" (deliberately placed away from the object). This process helps the model learn to classify digits given a reasonable set of fixations and to predict low confidence scores when presented with irrelevant information.

To initiate pre-training, execute the script with the relative path to the desired configuration file:

```bash
# Example command for pre-training as described in the report
python main_pretrain.py Setups/AblationStudies_Report/Pretraining/RelativeMovements_ClassificationPretrain_EntropyWeight_1_0.yaml
```

#### Model Implementation Requirements

For pre-training to function correctly, the model architecture must implement a function named `forward_classifier_pretrain` that generates the fixations and afterwards performs the forward pass. It is expect to have the following signature:

```python
forward_classifier_pretrain(image: torch.Tensor, coordinates: torch.Tensor, correct_fixations: bool = True, classificationEachStep: bool = False) -> torch.Tensor
```

**Function Signature:**

-   **`image`** (`torch.Tensor`): Input image tensor of shape `(batch_size, channels, height, width)`.
-   **`coordinates`** (`torch.Tensor`): Tensor of shape `(batch_size, 2)` indicating the location of the object of interest.
-   **`correct_fixations`** (`bool`, *optional*):
    -   If `True`, the generated fixations should be positioned on the object of interest to enable correct classification.
    -   If `False`, fixations should be generated away from the object to prevent classification.
    -   Defaults to `True`.
-   **`classificationEachStep`** (`bool`, *optional*):
    -   If `True`, the classification head is applied at each step of the fixation sequence.
    -   Defaults to `False`.

The function must generate fixation sequences that allow classification when `correct_fixations=True`, and sequences that prevent classification when `correct_fixations=False`.

The implementation explained in the report is found in `./Models/Transformer_RelativeMovements_FixedFixations_arch.py`.


### How to Train with Reinforcement Learning (RL)

To train a model using reinforcement learning, execute the `main_relative_movements.py` script, providing the relative path to the experiment's configuration file as an argument. These configuration files, located in the `./Setups/` directory, define all hyperparameters, including the RL algorithm (A2C/PPO), reward functions, and model architecture.

```bash
# Example command for training the best performing model described in the report
python main_relative_movements.py Setups/AblationStudies_Report/AblationStudy_FindTheNumber/A2C_Surface/A2C_NoStop_SurfaceReward.yaml
```

### How to Evaluate Models

After training, you can evaluate the model's performance using the following scripts:

*   `evalAccuracyCls.py`: Evaluates pre-trained models on classification accuracy.
*   `evalAccuracy.py`: Evaluates models without a learned stop mechanism, measuring classification accuracy at each fixation step and plotting the results. Moreover, it computes the accumulated rewards across the test set.
*   `evalAccuracyStopPred.py`: Evaluates models with a learned stop mechanism, measuring accuracy at the point where the agent decides to stop. It also computes the same metrics as `evalAccuracy.py`.

Evaluation scripts load weights from `MODEL_WEIGHTS_PATH`, so make sure it has the same value used during training (see [Getting Started](#getting-started)).

**Usage:**

All evaluation scripts are executed in the same way, providing the path to the experiment's configuration file as an argument.

```bash
# Example command 
python evalAccuracy.py Setups/AblationStudies_Report/AblationStudy_FindTheNumber/A2C_Surface/A2C_NoStop_SurfaceReward.yaml
```

The script will use the model name from the configuration file to locate the corresponding trained weights in the specified directory.

## Visualizing Model Behavior

Several scripts are provided to visualize the behavior of trained models. These are useful for qualitative analysis. As with evaluation, `MODEL_WEIGHTS_PATH` must match the value used during training.

### Image Generation

These scripts generate static images showing the generated fixations and actions done for a given input. They output a multi-panel figure including the original image, the sequence of fixations with bounding boxes, and the incrementally seen portions of the image.

*   **`VisualizePositions.py`**: For general models without RL, this script uses fixation location information to visualize the used fixations. Primarily intended for pre-trained models.
*   **`VisualizePositionsRelativeMovements.py`**: Specifically designed for models trained with a relative movement policy. This visualization includes arrows indicating the predicted angle and distance for each step. If the model has the stop capability, it also shows the confidence to continue/stop at each step.

**Usage:**

To generate visualizations, run one of the scripts with the path to the configuration file of the model you want to inspect.

```bash
# Example for a model trained with relative movements on the surface task
python VisualizePositionsRelativeMovements.py Setups/AblationStudies_Report/AblationStudy_FindTheNumber/A2C_Surface/A2C_NoStop_SurfaceReward.yaml
```

The script will use the model name from the configuration file to locate the corresponding trained weights in the specified directory and save a number of example images to the `Results/PATH2SETUP/SetupName/` directory, where `PATH2SETUP` is the relative path to the YAML configuration file inside `./Setups`.

![Example of classification and fixation predictions generated with `VisualizePositionsRelativeMovements.py` script. In the upper row, the fixation locations and predicted movement vectors at each step can be seen. In the second row, the final prediction is shown, along with the accumulated parts of the image observed and the intermediate predictions. Uses Resized MNIST with Surfaces dataset.](Attachments/ExampleSurfaceImage.png)

### Video Generation

To better visualize the model behavior, you can generate a short video of the process.

*   **`VisualizePositionsRelativeMovementsGIF.py`**: Creates an animation of the trajectory generated by the model, showing the fixation sequence step-by-step.

**Usage:**

As in the image generation scripts, provide the path to the model's configuration file.

```bash
# Example command
python VisualizePositionsRelativeMovementsGIF.py Setups/AblationStudies_Report/AblationStudy_FindTheNumber/A2C_Surface/A2C_NoStop_SurfaceReward.yaml
```
This script saves animated `.mp4` files for several random test examples to the `Results/PATH2SETUP/SetupName/GIF/` directory. `PATH2SETUP` is the relative path to the YAML configuration file within the `./Setups` directory.


The following video demonstrates a generated `.mp4` file for the Resized MNIST dataset. Each frame displays the input image, the final prediction, the prediction at the current step, the current fixation (and the corresponding action), and the accumulated view of the image.


<div style="text-align: center;">
    <img src="Attachments/ExampleNoSurfaces.gif" />
</div>
