import copy
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid

from lab_2.src.models import (
    build_pretrained_model,
    count_parameters,
    get_classifier_module,
    set_frozen_bn_eval,
)


@dataclass
class TrainResult:
    spec: object
    history: list[dict[str, float]]
    best_state_dict: dict[str, torch.Tensor]
    best_epoch: int
    best_val_loss: float
    best_val_acc: float
    elapsed_sec: float
    tb_dir: str
    total_params: int
    trainable_params: int


def seed_everything(seed):
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an int")
    if seed < 0:
        raise ValueError("seed must be >= 0")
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


def build_optimizer(model, name, lr, weight_decay, momentum=0.9):
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or float(lr) <= 0:
        raise ValueError("lr must be > 0")
    if isinstance(weight_decay, bool) or not isinstance(weight_decay, (int, float)) or float(weight_decay) < 0:
        raise ValueError("weight_decay must be >= 0")
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("No trainable parameters found")
    key = str(name).lower()
    if key == "adamw":
        return torch.optim.AdamW(params, lr=float(lr), weight_decay=float(weight_decay))
    if key == "sgd":
        return torch.optim.SGD(
            params,
            lr=float(lr),
            momentum=float(momentum),
            weight_decay=float(weight_decay),
        )
    raise ValueError(f"Unsupported optimizer: {name}")


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    set_frozen_bn_eval(model)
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
        total_correct += int((torch.argmax(logits, dim=1) == labels).sum().item())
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
            total_correct += int((torch.argmax(logits, dim=1) == labels).sum().item())
            total_samples += batch_size
    if total_samples == 0:
        raise ValueError("eval loader is empty")
    return total_loss / total_samples, total_correct / total_samples


def _denorm_batch_for_grid(batch, mean, std):
    mean_t = torch.tensor(mean, dtype=batch.dtype).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=batch.dtype).view(1, 3, 1, 1)
    imgs = batch.detach().cpu() * std_t + mean_t
    return torch.clamp(imgs, 0.0, 1.0)


def train_with_tensorboard(
    model,
    train_loader,
    val_loader,
    spec,
    device,
    tb_dir,
    seed,
    img_size,
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
):
    if isinstance(spec.epochs, bool) or not isinstance(spec.epochs, int):
        raise TypeError("epochs must be an int")
    if spec.epochs <= 0:
        raise ValueError("epochs must be > 0")
    seed_everything(seed)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(
        model,
        name=spec.optimizer,
        lr=spec.lr,
        weight_decay=spec.weight_decay,
        momentum=spec.momentum,
    )
    tb_path = Path(tb_dir).resolve()
    tb_path.mkdir(parents=True, exist_ok=True)
    total_params, trainable_params, _ = count_parameters(model)

    history = []
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 1
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    head_module = get_classifier_module(model, spec.arch)

    start_time = time.perf_counter()
    writer = SummaryWriter(log_dir=str(tb_path))
    try:
        model.eval()
        sample_graph_input = torch.zeros((1, 3, img_size, img_size), device=device)
        writer.add_graph(model, sample_graph_input)

        first_batch, _ = next(iter(train_loader))
        grid_imgs = _denorm_batch_for_grid(first_batch[:8], mean=mean, std=std)
        writer.add_image("Samples/train_batch", make_grid(grid_imgs, nrow=4), global_step=0)

        for epoch in range(1, spec.epochs + 1):
            train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_acc = evaluate_loss_acc(model, val_loader, criterion, device)
            current_lr = float(optimizer.param_groups[0]["lr"])

            writer.add_scalar("Loss/train", train_loss, epoch)
            writer.add_scalar("Loss/val", val_loss, epoch)
            writer.add_scalar("Accuracy/train", train_acc, epoch)
            writer.add_scalar("Accuracy/val", val_acc, epoch)
            writer.add_scalar("LR", current_lr, epoch)

            for p_name, param in head_module.named_parameters():
                writer.add_histogram(f"Head/{p_name}", param.detach().cpu(), epoch)
                if param.grad is not None:
                    writer.add_histogram(f"HeadGrad/{p_name}", param.grad.detach().cpu(), epoch)

            history.append(
                {
                    "epoch": float(epoch),
                    "train_loss": float(train_loss),
                    "train_acc": float(train_acc),
                    "val_loss": float(val_loss),
                    "val_acc": float(val_acc),
                    "lr": current_lr,
                }
            )
            if (val_acc > best_val_acc) or (val_acc == best_val_acc and val_loss < best_val_loss):
                best_val_acc = float(val_acc)
                best_val_loss = float(val_loss)
                best_epoch = int(epoch)
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})

        val_batch, _ = next(iter(val_loader))
        val_grid = _denorm_batch_for_grid(val_batch[:8], mean=mean, std=std)
        writer.add_image("Samples/val_best_epoch", make_grid(val_grid, nrow=4), global_step=best_epoch)
    finally:
        writer.flush()
        writer.close()

    elapsed_sec = float(time.perf_counter() - start_time)
    return TrainResult(
        spec=spec,
        history=history,
        best_state_dict=best_state,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        best_val_acc=best_val_acc,
        elapsed_sec=elapsed_sec,
        tb_dir=str(tb_path),
        total_params=total_params,
        trainable_params=trainable_params,
    )


def save_checkpoint(weights_path, meta_path, state_dict, spec, best_epoch, best_val_loss, best_val_acc, num_classes=10):
    w_path = Path(weights_path).resolve()
    m_path = Path(meta_path).resolve()
    w_path.parent.mkdir(parents=True, exist_ok=True)
    m_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state_dict, str(w_path))
    meta = {
        "spec": asdict(spec),
        "num_classes": int(num_classes),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "best_val_acc": float(best_val_acc),
    }
    m_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return w_path, m_path


def load_checkpoint(weights_path, meta_path, device):
    w_path = Path(weights_path).resolve()
    m_path = Path(meta_path).resolve()
    meta = json.loads(m_path.read_text(encoding="utf-8"))
    spec_data = meta["spec"]
    model = build_pretrained_model(
        arch=spec_data["arch"],
        num_classes=int(meta["num_classes"]),
        mode=spec_data["mode"],
        dropout=float(spec_data["dropout"]),
        pretrained=False,
    )
    state = torch.load(str(w_path), map_location=device, weights_only=True)
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()
    return model, meta


def verify_checkpoint_parity(model_before, weights_path, meta_path, sample_batch, device, atol=1e-6):
    model_before = model_before.to(device)
    model_before.eval()
    model_after, _ = load_checkpoint(weights_path, meta_path, device=device)
    x = sample_batch.to(device)
    with torch.no_grad():
        logits_before = model_before(x)
        logits_after = model_after(x)
        max_diff = float(torch.max(torch.abs(logits_before - logits_after)).item())
    return bool(max_diff < float(atol)), max_diff
