from dataclasses import dataclass
import hashlib
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


@dataclass(frozen=True)
class DataBundle:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    train_indices: np.ndarray
    val_indices: np.ndarray
    class_counts: dict
    raw_files: tuple


def _validate_positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value <= 0:
        raise ValueError(f"{name} must be positive")


def _validate_non_negative_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")


def build_transforms(mean=(0.5,), std=(0.5,)):
    if not mean or not std:
        raise ValueError("mean and std must be non-empty")
    if any(s <= 0 for s in std):
        raise ValueError("std values must be positive")
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )


def split_train_val(targets, val_ratio=0.2, seed=42):
    if isinstance(val_ratio, bool) or not isinstance(val_ratio, (int, float)):
        raise TypeError("val_ratio must be a float")
    if not (0.0 < float(val_ratio) < 1.0):
        raise ValueError("val_ratio must be in (0, 1)")
    _validate_non_negative_int(seed, "seed")
    labels = np.asarray(targets, dtype=np.int64)
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("targets must be a non-empty 1D array")
    splitter = StratifiedShuffleSplit(
        n_splits=1,
        test_size=float(val_ratio),
        random_state=seed,
    )
    train_idx, val_idx = next(splitter.split(np.zeros(labels.size), labels))
    return np.asarray(train_idx, dtype=np.int64), np.asarray(val_idx, dtype=np.int64)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inventory_data_dir(data_dir):
    root = Path(data_dir).resolve()
    if not root.exists():
        return ()
    records = []
    for item in sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix()):
        if item.is_file() and item.name != ".gitkeep":
            records.append(
                {
                    "rel_path": item.relative_to(root).as_posix(),
                    "size_bytes": item.stat().st_size,
                    "sha256": sha256_file(item),
                }
            )
    return tuple(records)


def _extract_targets(dataset):
    if hasattr(dataset, "targets"):
        raw = dataset.targets
        if isinstance(raw, torch.Tensor):
            return raw.detach().cpu().numpy().astype(np.int64)
        return np.asarray(raw, dtype=np.int64)
    if hasattr(dataset, "tensors") and len(dataset.tensors) >= 2:
        return dataset.tensors[1].detach().cpu().numpy().astype(np.int64)
    return np.asarray([int(dataset[i][1]) for i in range(len(dataset))], dtype=np.int64)


def _count_classes(labels, num_classes=10):
    counts = np.bincount(labels, minlength=num_classes)
    return {int(i): int(counts[i]) for i in range(num_classes)}


def build_dataloaders_from_datasets(
    train_dataset,
    test_dataset,
    batch_size=64,
    val_ratio=0.2,
    seed=42,
    num_workers=0,
    num_classes=10,
    raw_files=(),
):
    _validate_positive_int(batch_size, "batch_size")
    _validate_non_negative_int(num_workers, "num_workers")
    _validate_positive_int(num_classes, "num_classes")
    train_targets = _extract_targets(train_dataset)
    test_targets = _extract_targets(test_dataset)
    train_indices, val_indices = split_train_val(train_targets, val_ratio=val_ratio, seed=seed)
    train_subset = Subset(train_dataset, train_indices.tolist())
    val_subset = Subset(train_dataset, val_indices.tolist())
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    class_counts = {
        "train": _count_classes(train_targets[train_indices], num_classes=num_classes),
        "val": _count_classes(train_targets[val_indices], num_classes=num_classes),
        "test": _count_classes(test_targets, num_classes=num_classes),
    }
    return DataBundle(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        train_indices=train_indices,
        val_indices=val_indices,
        class_counts=class_counts,
        raw_files=tuple(raw_files),
    )


def build_dataloaders(
    data_dir,
    batch_size=64,
    val_ratio=0.2,
    seed=42,
    num_workers=0,
    mean=(0.5,),
    std=(0.5,),
    download=True,
):
    root = Path(data_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    transform = build_transforms(mean=mean, std=std)
    train_dataset = datasets.FashionMNIST(
        root=str(root),
        train=True,
        download=download,
        transform=transform,
    )
    test_dataset = datasets.FashionMNIST(
        root=str(root),
        train=False,
        download=download,
        transform=transform,
    )
    raw_files = inventory_data_dir(root)
    return build_dataloaders_from_datasets(
        train_dataset=train_dataset,
        test_dataset=test_dataset,
        batch_size=batch_size,
        val_ratio=val_ratio,
        seed=seed,
        num_workers=num_workers,
        num_classes=10,
        raw_files=raw_files,
    )
