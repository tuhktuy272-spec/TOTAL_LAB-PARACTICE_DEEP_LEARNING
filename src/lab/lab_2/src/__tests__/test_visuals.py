import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from lab_2.config import settings as cfg
from lab_2.src.figures import (
    denormalize_rgb,
    plot_cifar_samples,
    plot_confusion_matrix,
    plot_prediction_grid,
)
from lab_2.src.html_visualize.tables import render_table


def test_figures_and_html_table_escape():
    t = torch.randn(3, 32, 32)
    rgb = denormalize_rgb(t)
    assert rgb.shape == (32, 32, 3)
    assert rgb.min() >= 0.0 and rgb.max() <= 1.0

    imgs = torch.randn(10, 3, 32, 32)
    labels = list(range(10))
    f1 = plot_cifar_samples(imgs, labels, cfg.CLASS_NAMES)
    assert isinstance(f1, plt.Figure)
    plt.close(f1)

    f2 = plot_confusion_matrix(np.eye(10, dtype=np.int64), cfg.CLASS_NAMES)
    assert isinstance(f2, plt.Figure)
    plt.close(f2)

    samples = [
        {"image": imgs[0], "true_label": 0, "pred_label": 0, "confidence": 0.95},
        {"image": imgs[1], "true_label": 1, "pred_label": 2, "confidence": 0.80},
    ]
    f3 = plot_prediction_grid(samples, cfg.CLASS_NAMES, "Demo")
    assert isinstance(f3, plt.Figure)
    plt.close(f3)

    html_str = render_table("Test <script>alert(1)</script>", ["Col", "Status"], [["<b>x</b>", "PASS"]])
    assert "<script>" not in html_str
    assert "&lt;script&gt;" in html_str
    assert "lab2-table" in html_str
    assert "badge-pass" in html_str
