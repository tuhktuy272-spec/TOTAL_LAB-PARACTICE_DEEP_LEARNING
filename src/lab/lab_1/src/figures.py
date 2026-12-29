import math
import matplotlib.pyplot as plt
import numpy as np


def denormalize_image(image, mean=0.5, std=0.5):
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    restored = arr * float(std) + float(mean)
    return np.clip(restored, 0.0, 1.0)


def plot_sample_grid(images, labels, class_names, ncols=5):
    n_items = len(images)
    nrows = max(1, math.ceil(n_items / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.2, nrows * 2.4))
    axes_flat = np.atleast_1d(axes).ravel()
    for idx, ax in enumerate(axes_flat):
        ax.axis("off")
        if idx < n_items:
            img = denormalize_image(images[idx])
            ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
            label_idx = int(labels[idx])
            ax.set_title(f"{label_idx}: {class_names[label_idx]}", fontsize=9)
    fig.suptitle("FashionMNIST Sample Grid (10 Classes)", fontsize=12)
    fig.tight_layout()
    return fig


def plot_baseline_curves(history, best_epoch):
    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    train_acc = [row["train_acc"] for row in history]
    val_acc = [row["val_acc"] for row in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.plot(epochs, train_loss, label="Train Loss", linewidth=2.0)
    ax1.plot(epochs, val_loss, linestyle="--", label="Val Loss", linewidth=2.0)
    ax1.axvline(best_epoch, color="gray", linestyle=":", label=f"Best Epoch ({best_epoch})")
    ax1.set_title("Baseline Loss Curve")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, train_acc, label="Train Acc", linewidth=2.0)
    ax2.plot(epochs, val_acc, linestyle="--", label="Val Acc", linewidth=2.0)
    ax2.axvline(best_epoch, color="gray", linestyle=":", label=f"Best Epoch ({best_epoch})")
    ax2.set_title("Baseline Accuracy Curve")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def plot_experiments_curves(results_by_id):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for exp_id, result in results_by_id.items():
        epochs = [row["epoch"] for row in result.history]
        val_loss = [row["val_loss"] for row in result.history]
        val_acc = [row["val_acc"] for row in result.history]
        ax1.plot(epochs, val_loss, marker="o", markersize=3, label=exp_id)
        ax2.plot(epochs, val_acc, marker="o", markersize=3, label=exp_id)

    ax1.set_title("Validation Loss Across Experiments")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Val Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.set_title("Validation Accuracy Across Experiments")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Val Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def plot_confusion_matrix(cm, class_names):
    matrix = np.asarray(cm, dtype=np.int64)
    fig, ax = plt.subplots(figsize=(8.2, 7.2))
    im = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticklabels(class_names, fontsize=8.5)
    ax.set_xlabel("Predicted Label (Col)")
    ax.set_ylabel("Actual Label (Row)")
    ax.set_title("Confusion Matrix (10x10)")

    threshold = matrix.max() / 2.0 if matrix.size > 0 else 0.0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = int(matrix[i, j])
            color = "white" if val > threshold else "black"
            ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=7.5)

    fig.tight_layout()
    return fig


def plot_prediction_grid(samples, class_names, title, ncols=5):
    n_items = len(samples)
    nrows = max(1, math.ceil(max(1, n_items) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.5, nrows * 2.7))
    axes_flat = np.atleast_1d(axes).ravel()
    for idx, ax in enumerate(axes_flat):
        ax.axis("off")
        if idx < n_items:
            item = samples[idx]
            img = denormalize_image(item["image"])
            ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
            t_name = class_names[item["true_label"]]
            p_name = class_names[item["pred_label"]]
            conf_pct = item["confidence"] * 100.0
            color = "#11644e" if item["true_label"] == item["pred_label"] else "#b42318"
            ax.set_title(
                f"T: {t_name}\nP: {p_name} ({conf_pct:.1f}%)",
                fontsize=8,
                color=color,
            )
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    return fig
