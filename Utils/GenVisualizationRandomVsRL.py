import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


USED_FIXATIONS_DURING_TRAINING = 6
FIXATION_SIZE = 10
IMAGE_SIZE = 50
AREA_PER_FIXATION = False  # If True, the x-axis will be the area seen in the image, otherwise it will be the number of fixations
# Accuracy files written by evalAccuracy.py (Results/<path of the config inside Setups>/<config name>/Accuracy_per_window.txt)
PATH_RL = "./Results/AblationStudies_Report/AblationStudy_FindTheNumber/A2C_Surface/A2C_NoStop_SurfaceReward/Accuracy_per_window.txt"
# Baseline with randomly sampled fixations. Its config is not included in this repository, so this file must be provided.
PATH_RANDOM = "./Results/RandomFixationsModel/Accuracy_per_window.txt"


def read_accuracy_per_window(path):
    accuracy_per_window = {}
    with open(path, mode="r") as file:
        for line in file:
            if "Window" in line:
                parts = line.split(":")
                window = int(parts[0].split(" ")[1]) - 1  # Convert to 0-based index
                accuracy = float(parts[1].strip())
                accuracy_per_window[window] = accuracy
    return accuracy_per_window

# Reading the accuracy of the RL and Random models
rl_accuracy = read_accuracy_per_window(PATH_RL)
random_accuracy = read_accuracy_per_window(PATH_RANDOM)


if AREA_PER_FIXATION:
    FIXATION_AREA = FIXATION_SIZE * FIXATION_SIZE
    IMAGE_AREA = IMAGE_SIZE * IMAGE_SIZE
    x_ticks = []
    for i in range(len(rl_accuracy)):
        x_ticks.append((FIXATION_AREA * (i + 1)) / IMAGE_AREA)
else:
    x_ticks = np.arange(1, len(rl_accuracy) + 1)

sns.set(style="whitegrid")
plt.figure(figsize=(6, 5))
sns.lineplot(x=x_ticks,
             y=[rl_accuracy[window] for window in rl_accuracy.keys()],
             marker='o', linestyle='--', color='b', label='RL-Based Model')
sns.lineplot(x=x_ticks,
             y=[random_accuracy[window] for window in random_accuracy.keys()],
             marker='o', linestyle='--', color='r', label='Random Fixations Model')

plt.title("Accuracy Comparison: RL vs Random Fixations")
if AREA_PER_FIXATION:
    plt.xlabel("Percentage of the image seen (area)")
else:
    plt.xlabel("Number of Fixations")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.xticks(x_ticks)
plt.yticks(np.arange(0, 1.01, 0.1))
plt.grid(True)
# Add a vertical line to indicate the number of windows
plt.axvline(x=x_ticks[USED_FIXATIONS_DURING_TRAINING-1], color='darkgreen', linestyle='--', label='Number of Fixations Used in Training')
plt.legend()
plt.savefig("Accuracy_comparison_rl_random.png")