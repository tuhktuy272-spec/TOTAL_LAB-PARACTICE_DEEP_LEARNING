import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
import torch


def predict_loader(model, loader, device):
    model.eval()
    all_images = []
    all_true = []
    all_pred = []
    all_prob = []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            probs = torch.softmax(logits, dim=1).cpu().numpy().astype(np.float32)
            preds = np.argmax(probs, axis=1).astype(np.int64)
            all_images.append(images.detach().cpu().numpy().astype(np.float32))
            all_true.append(labels.detach().cpu().numpy().astype(np.int64))
            all_pred.append(preds)
            all_prob.append(probs)
    return {
        "images": np.concatenate(all_images, axis=0),
        "y_true": np.concatenate(all_true, axis=0),
        "y_pred": np.concatenate(all_pred, axis=0),
        "y_prob": np.concatenate(all_prob, axis=0),
    }


def compute_classification_metrics(y_true, y_pred, class_names):
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    if y_t.ndim != 1 or y_p.ndim != 1 or y_t.size != y_p.size or y_t.size == 0:
        raise ValueError("y_true and y_pred must be non-empty 1D arrays of equal length")
    num_classes = len(class_names)
    labels = list(range(num_classes))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_t,
        y_p,
        labels=labels,
        average=None,
        zero_division=0,
    )
    cm = confusion_matrix(y_t, y_p, labels=labels).astype(np.int64)
    per_class = []
    for idx, name in enumerate(class_names):
        per_class.append(
            {
                "class_id": int(idx),
                "class_name": str(name),
                "support": int(support[idx]),
                "precision": float(precision[idx]),
                "recall": float(recall[idx]),
                "f1": float(f1[idx]),
            }
        )
    return {
        "accuracy": float(accuracy_score(y_t, y_p)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def select_prediction_samples(images, y_true, y_pred, y_prob, correct_k=10, error_k=12):
    imgs = np.asarray(images, dtype=np.float32)
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    probs = np.asarray(y_prob, dtype=np.float32)
    confidences = probs[np.arange(y_p.size), y_p]

    correct_indices = []
    seen = set()
    num_classes = probs.shape[1]
    for cls in range(num_classes):
        matches = np.where((y_t == cls) & (y_p == cls))[0]
        if matches.size > 0 and len(correct_indices) < correct_k:
            best_idx = int(matches[np.argmax(confidences[matches])])
            correct_indices.append(best_idx)
            seen.add(best_idx)
    if len(correct_indices) < correct_k:
        all_correct = np.where(y_t == y_p)[0]
        ordered = all_correct[np.argsort(-confidences[all_correct])]
        for idx in ordered:
            i = int(idx)
            if i not in seen:
                correct_indices.append(i)
                seen.add(i)
            if len(correct_indices) >= correct_k:
                break

    error_mask = np.where(y_t != y_p)[0]
    error_ordered = error_mask[np.argsort(-confidences[error_mask])][:error_k]

    def _pack(indices):
        items = []
        for idx in indices:
            i = int(idx)
            items.append(
                {
                    "index": i,
                    "image": imgs[i],
                    "true_label": int(y_t[i]),
                    "pred_label": int(y_p[i]),
                    "confidence": float(confidences[i]),
                }
            )
        return items

    return _pack(correct_indices), _pack(error_ordered)
