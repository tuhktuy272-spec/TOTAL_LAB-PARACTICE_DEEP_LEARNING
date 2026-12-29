import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from lab_1.config import settings
from lab_1.src import metrics, models


def test_perfect_predictions_give_unit_metrics():
    y_true = np.arange(10, dtype=np.int64).repeat(3)
    y_pred = y_true.copy()
    result = metrics.compute_classification_metrics(y_true, y_pred, settings.CLASS_NAMES)
    assert result["accuracy"] == 1.0
    assert result["macro_precision"] == 1.0
    assert result["macro_recall"] == 1.0
    assert result["macro_f1"] == 1.0
    assert result["confusion_matrix"].shape == (10, 10)
    assert np.array_equal(np.diag(result["confusion_matrix"]), np.full(10, 3))


def test_confusion_matrix_orientation_true_row_pred_col():
    y_true = np.array([0, 0, 1], dtype=np.int64)
    y_pred = np.array([0, 2, 1], dtype=np.int64)
    result = metrics.compute_classification_metrics(y_true, y_pred, settings.CLASS_NAMES)
    cm = result["confusion_matrix"]
    assert cm[0, 0] == 1
    assert cm[0, 2] == 1
    assert cm[2, 0] == 0
    assert cm[1, 1] == 1


def test_per_class_table_has_ten_rows_and_exact_support():
    y_true = np.arange(10, dtype=np.int64).repeat(2)
    y_pred = y_true.copy()
    result = metrics.compute_classification_metrics(y_true, y_pred, settings.CLASS_NAMES)
    assert len(result["per_class"]) == 10
    assert all(row["support"] == 2 for row in result["per_class"])


def test_predict_loader_returns_valid_probabilities():
    model = models.FashionMLP(hidden_dims=(16,))
    x = torch.randn(12, 1, 28, 28)
    y = torch.arange(10, dtype=torch.int64).repeat(2)[:12]
    loader = DataLoader(TensorDataset(x, y), batch_size=4)
    out = metrics.predict_loader(model, loader, torch.device("cpu"))
    assert out["images"].shape == (12, 1, 28, 28)
    assert out["y_true"].shape == (12,)
    assert out["y_pred"].shape == (12,)
    assert out["y_prob"].shape == (12, 10)
    assert np.allclose(out["y_prob"].sum(axis=1), np.ones(12), atol=1e-5)


def test_select_prediction_samples_orders_errors_by_confidence():
    images = np.zeros((6, 1, 28, 28), dtype=np.float32)
    y_true = np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)
    y_pred = np.array([0, 1, 2, 1, 2, 0], dtype=np.int64)
    y_prob = np.zeros((6, 10), dtype=np.float32)
    y_prob[0, 0] = 0.9
    y_prob[1, 1] = 0.8
    y_prob[2, 2] = 0.7
    y_prob[3, 1] = 0.6
    y_prob[4, 2] = 0.95
    y_prob[5, 0] = 0.8
    correct, errors = metrics.select_prediction_samples(
        images,
        y_true,
        y_pred,
        y_prob,
        correct_k=3,
        error_k=2,
    )
    assert len(correct) == 3
    assert len(errors) == 2
    assert errors[0]["index"] == 4
    assert errors[1]["index"] == 5


@pytest.mark.parametrize("yt,yp", [([], []), ([0, 1], [0]), ([[0, 1]], [[0, 1]])])
def test_invalid_metric_inputs_raise(yt, yp):
    with pytest.raises(ValueError):
        metrics.compute_classification_metrics(yt, yp, settings.CLASS_NAMES)
