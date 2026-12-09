import data_processing.config as config

import matplotlib.pyplot as plt
import os

import sys
sys.path.append("./")

def get_figure(goal_list, label_list, title, ylabel, sub_dir=""):
    # save path: figure/<sub_dir>/<title>.png
    save_path = os.path.join(config.figure_path, sub_dir, title + ".png")

    # create the folder if it does not exist
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # plot
    for a, b in zip(goal_list, label_list):
        plt.plot(a, label=b, marker='o', linestyle='-')
    plt.ylabel(ylabel)
    plt.xlabel("Iteration")
    
    plt.title(title)
    plt.legend()
    plt.grid(True)

    # save the figure
    plt.savefig(save_path, dpi=300, bbox_inches='tight')

    # optional: save without showing
    plt.close()

    print(f"✅ line chart saved to: {save_path}")
    
def get_figure_one(a, a_label, title, sub_dir=""):
    # save path: figure/<sub_dir>/<title>.png
    save_path = os.path.join(config.figure_path, sub_dir, title + ".png")

    # create the folder if it does not exist
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # plot
    plt.plot(a, marker='o', linestyle='-')
    plt.ylabel(a_label)
    plt.xlabel("Iteration")
    plt.title(title)
    plt.legend()
    plt.grid(True)

    # save the figure
    plt.savefig(save_path, dpi=300, bbox_inches='tight')

    # optional: save without showing
    plt.close()

    print(f"✅ line chart saved to: {save_path}")
