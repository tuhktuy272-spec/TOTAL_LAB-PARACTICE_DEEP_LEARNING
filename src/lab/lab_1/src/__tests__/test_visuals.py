import matplotlib.pyplot as plt
import numpy as np

from lab_1.config import settings
from lab_1.src import figures
from lab_1.src.html_visualize import tables


def test_denormalize_image_maps_minus_one_and_one_to_zero_and_one():
    arr = np.array([[[-1.0, 0.0, 1.0]]], dtype=np.float32)
    restored = figures.denormalize_image(arr, mean=0.5, std=0.5)
    assert restored.shape == (1, 3)
    assert np.allclose(restored, np.array([[0.0, 0.5, 1.0]], dtype=np.float32), atol=1e-6)


def test_plot_sample_grid_and_baseline_curves():
    imgs = np.zeros((10, 1, 28, 28), dtype=np.float32)
    labels = np.arange(10, dtype=np.int64)
    fig1 = figures.plot_sample_grid(imgs, labels, settings.CLASS_NAMES)
    assert isinstance(fig1, plt.Figure)
    plt.close(fig1)

    history = (
        {"epoch": 1, "train_loss": 1.0, "train_acc": 0.5, "val_loss": 0.9, "val_acc": 0.6},
        {"epoch": 2, "train_loss": 0.6, "train_acc": 0.7, "val_loss": 0.7, "val_acc": 0.75},
    )
    fig2 = figures.plot_baseline_curves(history, best_epoch=2)
    assert isinstance(fig2, plt.Figure)
    plt.close(fig2)


def test_plot_confusion_matrix_and_prediction_grid():
    imgs = np.zeros((2, 1, 28, 28), dtype=np.float32)
    fig3 = figures.plot_confusion_matrix(np.eye(10, dtype=np.int64), settings.CLASS_NAMES)
    assert isinstance(fig3, plt.Figure)
    plt.close(fig3)

    samples = [
        {"index": 0, "image": imgs[0], "true_label": 0, "pred_label": 0, "confidence": 0.95},
        {"index": 1, "image": imgs[1], "true_label": 1, "pred_label": 2, "confidence": 0.80},
    ]
    fig4 = figures.plot_prediction_grid(samples, settings.CLASS_NAMES, "Predictions")
    assert isinstance(fig4, plt.Figure)
    plt.close(fig4)


def test_theme_css_scoped_under_lab1_table():
    css = tables.load_theme_css()
    assert ".lab1-table" in css
    assert "/*" not in css


def test_render_table_escapes_html_and_formats_all_statuses():
    html_out = tables.render_table(
        "Check <script>alert(1)</script>",
        ["Item", "Status"],
        [
            {"Item": "<b>A</b>", "Status": "PASS"},
            {"Item": "B", "Status": "FAIL"},
            {"Item": "C", "Status": "SKIP"},
            {"Item": "D", "Status": "UNVERIFIED"},
        ],
    )
    assert "<script>" not in html_out
    assert "&lt;script&gt;" in html_out
    assert "&lt;b&gt;A&lt;/b&gt;" in html_out
    assert "lab1-badge-pass" in html_out
    assert "lab1-badge-fail" in html_out
    assert "lab1-badge-skip" in html_out
    assert "lab1-badge-unverified" in html_out
