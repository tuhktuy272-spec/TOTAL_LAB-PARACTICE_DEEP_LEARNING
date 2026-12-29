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
    train_indices: tuple[int, ...]
    val_indices: tuple[int, ...]
    class_counts: dict[str, dict[int, int]]
    raw_files: tuple[tuple[str, int, str], ...]


def _check_positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value <= 0:
        raise ValueError(f"{name} must be > 0")


def _check_non_negative_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < 0:
        raise ValueError(f"{name} must be >= 0")


def build_transforms(img_size, mean, std):
    _check_positive_int(img_size, "img_size")
    if len(mean) != 3 or len(std) != 3:
        raise ValueError("mean and std must have length 3")
    train_transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return train_transform, eval_transform


def split_train_val(targets, val_ratio, seed):
    if not (0.0 < float(val_ratio) < 1.0):
        raise ValueError("val_ratio must be in (0, 1)")
    _check_non_negative_int(seed, "seed")
    y = np.asarray(targets, dtype=np.int64)
    if y.ndim != 1 or len(y) < 2:
        raise ValueError("targets must be a 1D sequence with at least 2 elements")
    splitter = StratifiedShuffleSplit(
        n_splits=1,
        test_size=float(val_ratio),
        random_state=int(seed),
    )
    indices = np.arange(len(y))
    train_idx, val_idx = next(splitter.split(indices, y))
    return tuple(int(i) for i in train_idx), tuple(int(i) for i in val_idx)


def _stratified_subsample(indices, targets, max_samples, seed):
    if max_samples is None or max_samples >= len(indices):
        return tuple(int(i) for i in indices)
    _check_positive_int(max_samples, "max_samples")
    idx_arr = np.asarray(indices, dtype=np.int64)
    y_sub = np.asarray([targets[i] for i in idx_arr], dtype=np.int64)
    splitter = StratifiedShuffleSplit(
        n_splits=1,
        train_size=int(max_samples),
        random_state=int(seed),
    )
    chosen_pos, _ = next(splitter.split(idx_arr, y_sub))
    return tuple(int(idx_arr[p]) for p in chosen_pos)


def _count_labels(targets, indices):
    counts = {}
    for idx in indices:
        label = int(targets[idx])
        counts[label] = counts.get(label, 0) + 1
    return dict(sorted(counts.items()))


def inventory_data_dir(data_dir):
    root = Path(data_dir).resolve()
    if not root.exists():
        return ()
    entries = []
    for path in sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix()):
        if path.is_file() and path.name != ".gitkeep":
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            entries.append((path.relative_to(root).as_posix(), path.stat().st_size, digest))
    return tuple(entries)


def _extract_targets(dataset):
    if hasattr(dataset, "targets"):
        return [int(v) for v in dataset.targets]
    if hasattr(dataset, "tensors") and len(dataset.tensors) >= 2:
        return [int(v) for v in dataset.tensors[1].tolist()]
    return [int(dataset[i][1]) for i in range(len(dataset))]


def build_loaders_from_datasets(
    train_ds,
    test_ds,
    batch_size,
    val_ratio,
    seed,
    num_workers=0,
    val_ds=None,
    max_train=None,
    max_val=None,
    max_test=None,
):
    _check_positive_int(batch_size, "batch_size")
    _check_non_negative_int(num_workers, "num_workers")
    _check_non_negative_int(seed, "seed")
    train_targets = _extract_targets(train_ds)
    test_targets = _extract_targets(test_ds)
    train_idx, val_idx = split_train_val(train_targets, val_ratio=val_ratio, seed=seed)
    train_idx = _stratified_subsample(train_idx, train_targets, max_train, seed=seed)
    val_idx = _stratified_subsample(val_idx, train_targets, max_val, seed=seed + 1)
    test_all_idx = tuple(range(len(test_targets)))
    test_idx = _stratified_subsample(test_all_idx, test_targets, max_test, seed=seed + 2)
    val_source = train_ds if val_ds is None else val_ds
    train_subset = Subset(train_ds, list(train_idx))
    val_subset = Subset(val_source, list(val_idx))
    test_subset = Subset(test_ds, list(test_idx))
    generator = torch.Generator()
    generator.manual_seed(int(seed))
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
        test_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    class_counts = {
        "train": _count_labels(train_targets, train_idx),
        "val": _count_labels(train_targets, val_idx),
        "test": _count_labels(test_targets, test_idx),
    }
    return DataBundle(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        train_indices=train_idx,
        val_indices=val_idx,
        class_counts=class_counts,
        raw_files=(),
    )


def build_cifar10_loaders(
    data_dir,
    img_size,
    batch_size,
    val_ratio,
    seed,
    num_workers=0,
    download=True,
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
    max_train=None,
    max_val=None,
    max_test=None,
):
    root = Path(data_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    train_tf, eval_tf = build_transforms(img_size=img_size, mean=mean, std=std)
    train_raw = datasets.CIFAR10(root=str(root), train=True, download=download, transform=train_tf)
    val_raw = datasets.CIFAR10(root=str(root), train=True, download=False, transform=eval_tf)
    test_raw = datasets.CIFAR10(root=str(root), train=False, download=download, transform=eval_tf)
    bundle = build_loaders_from_datasets(
        train_ds=train_raw,
        test_ds=test_raw,
        batch_size=batch_size,
        val_ratio=val_ratio,
        seed=seed,
        num_workers=num_workers,
        val_ds=val_raw,
        max_train=max_train,
        max_val=max_val,
        max_test=max_test,
    )
    raw_files = inventory_data_dir(root)
    return DataBundle(
        train_loader=bundle.train_loader,
        val_loader=bundle.val_loader,
        test_loader=bundle.test_loader,
        train_indices=bundle.train_indices,
        val_indices=bundle.val_indices,
        class_counts=bundle.class_counts,
        raw_files=raw_files,
    )
