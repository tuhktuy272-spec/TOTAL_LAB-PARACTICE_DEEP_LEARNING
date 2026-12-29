import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from lab_2.config import settings as cfg
from lab_2.src.metrics import (
    compute_classification_metrics,
    predict_loader,
    select_prediction_samples,
)
from lab_2.src.models import build_pretrained_model


def test_perfect_metrics_and_confusion_matrix_orientation():
    y_true = np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)
    y_pred = np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)
    res = compute_classification_metrics(y_true, y_pred, cfg.CLASS_NAMES[:3])
    assert res["accuracy"] == 1.0
    assert res["macro_f1"] == 1.0
    assert res["confusion_matrix"].shape == (3, 3)

    y_pred_err = np.array([1, 1, 2, 0, 1, 2], dtype=np.int64)
    res_err = compute_classification_metrics(y_true, y_pred_err, cfg.CLASS_NAMES[:3])
    assert res_err["confusion_matrix"][0, 1] == 1
    assert res_err["confusion_matrix"][1, 0] == 0


def test_predict_loader_and_select_samples():
    model = build_pretrained_model("resnet18", num_classes=10, mode="freeze", pretrained=False)
    x = torch.randn(12, 3, 64, 64)
    y = torch.tensor([i % 10 for i in range(12)], dtype=torch.long)
    loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
    yt, yp, yprob = predict_loader(model, loader, torch.device("cpu"))
    assert yt.shape == (12,)
    assert yp.shape == (12,)
    assert yprob.shape == (12, 10)

    imgs = torch.zeros(6, 3, 16, 16)
    true_lbl = np.array([0, 1, 2, 0, 1, 2])
    pred_lbl = np.array([0, 1, 2, 2, 0, 1])
    probs = np.array(
        [
            [0.9, 0.05, 0.05],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
            [0.1, 0.2, 0.7],
            [0.95, 0.03, 0.02],
            [0.1, 0.6, 0.3],
        ]
    )
    selected = select_prediction_samples(imgs, true_lbl, pred_lbl, probs, correct_k=3, error_k=3)
    assert len(selected["correct"]) == 3
    assert len(selected["error"]) == 3
    err_confs = [item["confidence"] for item in selected["error"]]
    assert err_confs == sorted(err_confs, reverse=True)
