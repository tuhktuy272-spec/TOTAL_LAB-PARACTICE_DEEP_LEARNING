import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
import torch


def predict_loader(model, loader, device):
    model.eval()
    all_true = []
    all_pred = []
    all_prob = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)
            all_true.append(labels.cpu().numpy())
            all_pred.append(preds.cpu().numpy())
            all_prob.append(probs.cpu().numpy())
    y_true = np.concatenate(all_true, axis=0).astype(np.int64)
    y_pred = np.concatenate(all_pred, axis=0).astype(np.int64)
    y_prob = np.concatenate(all_prob, axis=0).astype(np.float64)
    return y_true, y_pred, y_prob


def collect_loader_images(loader, max_items=None):
    chunks = []
    total = 0
    for images, _ in loader:
        chunks.append(images.cpu())
        total += int(images.shape[0])
        if max_items is not None and total >= max_items:
            break
    stacked = torch.cat(chunks, dim=0)
    if max_items is not None:
        return stacked[:max_items]
    return stacked


def compute_classification_metrics(y_true, y_pred, class_names):
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    num_classes = len(class_names)
    labels = list(range(num_classes))
    acc = float(accuracy_score(y_t, y_p))
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_t,
        y_p,
        labels=labels,
        zero_division=0,
    )
    cm = confusion_matrix(y_t, y_p, labels=labels)
    per_class = []
    for idx, name in enumerate(class_names):
        per_class.append(
            {
                "class_id": int(idx),
                "class_name": str(name),
                "support": int(sup[idx]),
                "precision": float(prec[idx]),
                "recall": float(rec[idx]),
                "f1": float(f1[idx]),
            }
        )
    return {
        "accuracy": acc,
        "macro_precision": float(np.mean(prec)),
        "macro_recall": float(np.mean(rec)),
        "macro_f1": float(np.mean(f1)),
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def select_prediction_samples(images, y_true, y_pred, y_prob, correct_k=10, error_k=12):
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    probs = np.asarray(y_prob, dtype=np.float64)
    n = min(len(images), len(y_t), len(y_p), len(probs))

    correct_by_class = {}
    errors = []
    for idx in range(n):
        conf = float(probs[idx, y_p[idx]])
        item = {
            "index": int(idx),
            "image": images[idx],
            "true_label": int(y_t[idx]),
            "pred_label": int(y_p[idx]),
            "confidence": conf,
        }
        if y_t[idx] == y_p[idx]:
            correct_by_class.setdefault(int(y_t[idx]), []).append(item)
        else:
            errors.append(item)

    correct_selected = []
    for cls_id in sorted(correct_by_class.keys()):
        bucket = sorted(correct_by_class[cls_id], key=lambda x: x["confidence"], reverse=True)
        correct_selected.append(bucket[0])
        if len(correct_selected) >= correct_k:
            break

    if len(correct_selected) < correct_k:
        used = {item["index"] for item in correct_selected}
        remaining = [
            item
            for bucket in correct_by_class.values()
            for item in bucket
            if item["index"] not in used
        ]
        remaining.sort(key=lambda x: x["confidence"], reverse=True)
        correct_selected.extend(remaining[: correct_k - len(correct_selected)])

    errors.sort(key=lambda x: x["confidence"], reverse=True)
    return {
        "correct": correct_selected[:correct_k],
        "error": errors[:error_k],
    }
