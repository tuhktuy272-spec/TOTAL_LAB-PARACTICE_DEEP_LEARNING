import copy
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch import nn

from lab_1.src import models


@dataclass(frozen=True)
class TrainResult:
    spec: object
    history: tuple
    best_state_dict: dict
    best_epoch: int
    best_val_loss: float
    best_val_acc: float
    elapsed_sec: float


def seed_everything(seed=42):
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an int")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(prefer_cuda=True):
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_optimizer(model, name="adam", lr=1e-3, weight_decay=0.0, momentum=0.0):
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or float(lr) <= 0.0:
        raise ValueError("lr must be positive")
    if isinstance(weight_decay, bool) or float(weight_decay) < 0.0:
        raise ValueError("weight_decay must be non-negative")
    key = name.strip().lower()
    if key == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=float(lr),
            weight_decay=float(weight_decay),
        )
    if key == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=float(lr),
            momentum=float(momentum),
            weight_decay=float(weight_decay),
        )
    raise ValueError(f"Unsupported optimizer: {name}")


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        batch_size = int(labels.size(0))
        total_loss += float(loss.item()) * batch_size
        preds = logits.argmax(dim=1)
        total_correct += int((preds == labels).sum().item())
        total_samples += batch_size
    if total_samples == 0:
        raise ValueError("train loader is empty")
    return total_loss / total_samples, total_correct / total_samples


def evaluate_loss_acc(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            batch_size = int(labels.size(0))
            total_loss += float(loss.item()) * batch_size
            preds = logits.argmax(dim=1)
            total_correct += int((preds == labels).sum().item())
            total_samples += batch_size
    if total_samples == 0:
        raise ValueError("evaluation loader is empty")
    return total_loss / total_samples, total_correct / total_samples


def train_model(model, train_loader, val_loader, spec, device, seed=42):
    if isinstance(spec.epochs, bool) or not isinstance(spec.epochs, int) or spec.epochs <= 0:
        raise ValueError("epochs must be a positive int")
    seed_everything(seed)
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(
        model,
        name=spec.optimizer,
        lr=spec.lr,
        weight_decay=spec.weight_decay,
        momentum=spec.momentum,
    )
    history = []
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 1
    best_val_loss = float("inf")
    best_val_acc = 0.0
    t_start = time.perf_counter_ns()

    for epoch in range(1, spec.epochs + 1):
        ep_start = time.perf_counter_ns()
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
        )
        val_loss, val_acc = evaluate_loss_acc(model, val_loader, criterion, device)
        ep_sec = (time.perf_counter_ns() - ep_start) / 1e9
        history.append(
            {
                "epoch": int(epoch),
                "train_loss": float(train_loss),
                "train_acc": float(train_acc),
                "val_loss": float(val_loss),
                "val_acc": float(val_acc),
                "elapsed_sec": float(ep_sec),
            }
        )
        if val_loss < best_val_loss:
            best_val_loss = float(val_loss)
            best_val_acc = float(val_acc)
            best_epoch = int(epoch)
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }

    total_sec = (time.perf_counter_ns() - t_start) / 1e9
    model.load_state_dict(best_state)
    return TrainResult(
        spec=spec,
        history=tuple(history),
        best_state_dict=best_state,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        best_val_acc=best_val_acc,
        elapsed_sec=float(total_sec),
    )


def save_checkpoint(
    weights_path,
    meta_path,
    state_dict,
    spec,
    best_epoch,
    best_val_loss,
    best_val_acc,
):
    w_path = Path(weights_path)
    m_path = Path(meta_path)
    w_path.parent.mkdir(parents=True, exist_ok=True)
    m_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_state = {k: v.detach().cpu() for k, v in state_dict.items()}
    torch.save(cpu_state, w_path)
    meta = {
        "spec": asdict(spec),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "best_val_acc": float(best_val_acc),
    }
    m_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return w_path, m_path


def load_checkpoint(weights_path, meta_path, device):
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    spec_data = meta["spec"]
    model = models.FashionMLP(
        input_dim=784,
        hidden_dims=tuple(spec_data["hidden_dims"]),
        num_classes=10,
        activation=spec_data["activation"],
        dropout=spec_data["dropout"],
    )
    state_dict = torch.load(
        Path(weights_path),
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, meta


def verify_checkpoint_parity(
    model_before,
    weights_path,
    meta_path,
    sample_batch,
    device,
    atol=1e-6,
):
    model_before.eval()
    model_after, _ = load_checkpoint(weights_path, meta_path, device)
    batch = sample_batch.to(device)
    with torch.no_grad():
        logits_before = model_before(batch)
        logits_after = model_after(batch)
    max_abs_diff = float((logits_before - logits_after).abs().max().item())
    passed = bool(torch.allclose(logits_before, logits_after, atol=atol))
    return passed, max_abs_diff
