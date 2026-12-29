from PIL import Image
import numpy as np
import pytest
import torch
from torch.utils.data import TensorDataset

from lab_2.config import settings as cfg
from lab_2.src.data import (
    build_loaders_from_datasets,
    build_transforms,
    inventory_data_dir,
    split_train_val,
)


def test_split_train_val_disjoint_and_stratified():
    targets = [i % 10 for i in range(100)]
    tr_idx, va_idx = split_train_val(targets, val_ratio=0.2, seed=42)
    assert len(tr_idx) == 80
    assert len(va_idx) == 20
    assert set(tr_idx).isdisjoint(set(va_idx))
    for cls_id in range(10):
        assert sum(1 for i in va_idx if targets[i] == cls_id) == 2


def test_eval_transform_is_deterministic():
    _, eval_tf = build_transforms(cfg.IMG_SIZE, cfg.IMAGENET_MEAN, cfg.IMAGENET_STD)
    arr = np.random.default_rng(7).integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    t1 = eval_tf(img)
    t2 = eval_tf(img)
    assert t1.shape == (3, cfg.IMG_SIZE, cfg.IMG_SIZE)
    assert t1.dtype == torch.float32
    assert torch.equal(t1, t2)


def test_build_loaders_from_datasets_shapes():
    x_tr = torch.randn(40, 3, 64, 64)
    y_tr = torch.tensor([i % 10 for i in range(40)], dtype=torch.long)
    x_te = torch.randn(20, 3, 64, 64)
    y_te = torch.tensor([i % 10 for i in range(20)], dtype=torch.long)
    bundle = build_loaders_from_datasets(
        TensorDataset(x_tr, y_tr),
        TensorDataset(x_te, y_te),
        batch_size=8,
        val_ratio=0.25,
        seed=42,
    )
    assert set(bundle.train_indices).isdisjoint(set(bundle.val_indices))
    xb, yb = next(iter(bundle.train_loader))
    assert xb.shape == (8, 3, 64, 64)
    assert yb.shape == (8,)
    assert sum(bundle.class_counts["train"].values()) == 30
    assert sum(bundle.class_counts["val"].values()) == 10
    assert sum(bundle.class_counts["test"].values()) == 20


def test_inventory_data_dir_ignores_gitkeep(tmp_path):
    (tmp_path / ".gitkeep").write_text("", encoding="utf-8")
    (tmp_path / "a.bin").write_bytes(b"abc")
    inv = inventory_data_dir(tmp_path)
    assert len(inv) == 1
    assert inv[0][0] == "a.bin"
    assert inv[0][1] == 3


def test_invalid_split_args_raise():
    with pytest.raises(ValueError):
        split_train_val([0, 1, 0, 1], val_ratio=1.2, seed=42)
    with pytest.raises(TypeError):
        build_transforms(True, cfg.IMAGENET_MEAN, cfg.IMAGENET_STD)
