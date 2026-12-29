import math

import matplotlib.pyplot as plt
import numpy as np
import torch


def denormalize_rgb(tensor_chw, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    if isinstance(tensor_chw, torch.Tensor):
        arr = tensor_chw.detach().cpu().numpy().astype(np.float32)
    else:
        arr = np.asarray(tensor_chw, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] != 3:
        raise ValueError("tensor_chw must have shape (3, H, W)")
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(3, 1, 1)
    std_arr = np.asarray(std, dtype=np.float32).reshape(3, 1, 1)
    img = arr * std_arr + mean_arr
    img = np.clip(img, 0.0, 1.0)
    return np.transpose(img, (1, 2, 0))


def plot_cifar_samples(images, labels, class_names, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    fig, axes = plt.subplots(2, 5, figsize=(13, 5.6))
    axes_flat = axes.ravel()
    shown = min(len(images), len(labels), 10)
    for idx in range(10):
        ax = axes_flat[idx]
        if idx < shown:
            img_rgb = denormalize_rgb(images[idx], mean=mean, std=std)
            cls_id = int(labels[idx])
            ax.imshow(img_rgb)
            ax.set_title(f"{cls_id}: {class_names[cls_id]}", fontsize=10, fontweight="bold")
        ax.axis("off")
    fig.suptitle("CIFAR-10 · Lưới 10 ảnh mẫu đại diện 10 lớp", fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_arch_comparison(results_by_exp):
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(13, 4.8))
    for exp_id, res in results_by_exp.items():
        epochs = [int(row["epoch"]) for row in res.history]
        val_loss = [float(row["val_loss"]) for row in res.history]
        val_acc = [float(row["val_acc"]) * 100.0 for row in res.history]
        ax_loss.plot(epochs, val_loss, marker="o", linewidth=2, label=exp_id)
        ax_acc.plot(epochs, val_acc, marker="o", linewidth=2, label=exp_id)

    ax_loss.set_title("Validation Loss theo Epoch (P04)", fontsize=11, fontweight="bold")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Val Loss")
    ax_loss.grid(True, linestyle="--", alpha=0.4)
    ax_loss.legend(fontsize=9)

    ax_acc.set_title("Validation Accuracy theo Epoch (P04)", fontsize=11, fontweight="bold")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Val Accuracy (%)")
    ax_acc.grid(True, linestyle="--", alpha=0.4)
    ax_acc.legend(fontsize=9)

    fig.tight_layout()
    return fig


def plot_hparam_comparison(results_by_hp):
    fig, (ax_bar, ax_curve) = plt.subplots(1, 2, figsize=(13, 4.8))
    keys = list(results_by_hp.keys())
    best_accs = [float(results_by_hp[k].best_val_acc) * 100.0 for k in keys]
    colors = ["#1f6f8b", "#d97706", "#0f766e", "#7c3aed"]
    bars = ax_bar.bar(keys, best_accs, color=colors[: len(keys)], width=0.55)
    for bar, val in zip(bars, best_accs):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.8,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax_bar.set_ylim(0, min(105.0, max(best_accs, default=50.0) + 12.0))
    ax_bar.set_title("So sánh Best Val Accuracy (P05)", fontsize=11, fontweight="bold")
    ax_bar.set_ylabel("Best Val Accuracy (%)")
    ax_bar.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax_bar.tick_params(axis="x", rotation=12)

    for key, res in results_by_hp.items():
        epochs = [int(row["epoch"]) for row in res.history]
        val_loss = [float(row["val_loss"]) for row in res.history]
        ax_curve.plot(epochs, val_loss, marker="s", linewidth=2, label=key)
    ax_curve.set_title("Validation Loss các cấu hình siêu tham số", fontsize=11, fontweight="bold")
    ax_curve.set_xlabel("Epoch")
    ax_curve.set_ylabel("Val Loss")
    ax_curve.grid(True, linestyle="--", alpha=0.4)
    ax_curve.legend(fontsize=9)

    fig.tight_layout()
    return fig


def plot_confusion_matrix(cm, class_names):
    mat = np.asarray(cm, dtype=np.int64)
    fig, ax = plt.subplots(figsize=(8.6, 7.2))
    im = ax.imshow(mat, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=40, ha="right", fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)
    ax.set_xlabel("Nhãn dự đoán (Cột)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Nhãn thật (Hàng)", fontsize=10, fontweight="bold")
    ax.set_title("Ma trận nhầm lẫn 10×10 trên tập Test", fontsize=12, fontweight="bold")

    thresh = mat.max() / 2.0 if mat.size > 0 else 0.0
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            color = "white" if mat[i, j] > thresh else "#182b3a"
            ax.text(j, i, str(int(mat[i, j])), ha="center", va="center", color=color, fontsize=8)
    fig.tight_layout()
    return fig


def plot_prediction_grid(
    samples,
    class_names,
    title,
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
    ncols=5,
):
    count = len(samples)
    if count == 0:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "Không có mẫu nào", ha="center", va="center", fontsize=11)
        ax.axis("off")
        fig.suptitle(title, fontsize=12, fontweight="bold")
        return fig

    nrows = int(math.ceil(count / float(ncols)))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.6, nrows * 2.8))
    axes_flat = np.atleast_1d(axes).ravel()
    for idx, ax in enumerate(axes_flat):
        if idx < count:
            item = samples[idx]
            img_rgb = denormalize_rgb(item["image"], mean=mean, std=std)
            t_name = class_names[int(item["true_label"])]
            p_name = class_names[int(item["pred_label"])]
            conf = float(item["confidence"]) * 100.0
            ok = int(item["true_label"]) == int(item["pred_label"])
            ax.imshow(img_rgb)
            ax.set_title(
                f"T: {t_name}\nP: {p_name} ({conf:.1f}%)",
                fontsize=8.5,
                color="#0f766e" if ok else "#b91c1c",
                fontweight="bold",
            )
        ax.axis("off")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig
