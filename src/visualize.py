import matplotlib.pyplot as plt
import os

def plot_comparison(results_dict, save_dir="experiments/logs"):
    """
    Plot multiple models' loss & accuracy curves.
    
    Args:
        results_dict (dict): {
            "ModelName": {"loss": [..], "acc": [..]},
            ...
        }
    """
    os.makedirs(save_dir, exist_ok=True)

    epochs = range(1, len(next(iter(results_dict.values()))["loss"]) + 1)

    plt.figure(figsize=(9,5))
    for model_name, metrics in results_dict.items():
        plt.plot(epochs, metrics["acc"], label=f"{model_name} Accuracy", marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Model Comparison: Accuracy vs Epochs")
    plt.legend()
    plt.grid(True)
    acc_path = os.path.join(save_dir, "comparison_accuracy.png")
    plt.savefig(acc_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f" Saved accuracy comparison to {acc_path}")

    plt.figure(figsize=(9,5))
    for model_name, metrics in results_dict.items():
        plt.plot(epochs, metrics["loss"], label=f"{model_name} Loss", marker="s")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Model Comparison: Loss vs Epochs")
    plt.legend()
    plt.grid(True)
    loss_path = os.path.join(save_dir, "comparison_loss.png")
    plt.savefig(loss_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"Saved loss comparison to {loss_path}")
