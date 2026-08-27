
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve
import config
import os


class ResultsVisualizer:
    def __init__(self):
        os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    def plot_training_curves(self, history, filename="training_curves_resnet.png"):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        axes[0].plot(history.history["accuracy"], label="train")
        axes[0].plot(history.history["val_accuracy"], label="val")
        axes[0].set_title("Accuracy")
        axes[0].legend()

        axes[1].plot(history.history["loss"], label="train")
        axes[1].plot(history.history["val_loss"], label="val")
        axes[1].set_title("Loss")
        axes[1].legend()

        path = os.path.join(config.OUTPUT_DIR, filename)
        plt.savefig(path)
        plt.show()

    def plot_confusion_matrix(self, cm, filename="confusion_matrix_resnet.png"):
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=config.CLASS_NAMES, yticklabels=config.CLASS_NAMES)
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.title("Confusion Matrix - ResNet50 Transfer Learning")

        path = os.path.join(config.OUTPUT_DIR, filename)
        plt.savefig(path)
        plt.show()

    def plot_roc_curve(self, y_true, probs, filename="roc_curve_resnet.png"):
        fpr, tpr, _ = roc_curve(y_true, probs)
        plt.figure(figsize=(5, 5))
        plt.plot(fpr, tpr, label="ResNet50")
        plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve - ResNet50 Transfer Learning")
        plt.legend()

        path = os.path.join(config.OUTPUT_DIR, filename)
        plt.savefig(path)
        plt.show()
