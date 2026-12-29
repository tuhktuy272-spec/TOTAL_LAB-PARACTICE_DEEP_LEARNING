import numpy as np
from PIL import Image
import pytest
import torch
from torch.utils.data import TensorDataset

from lab_1.src import data


def test_build_transforms_maps_zero_to_minus_one():
    tfm = data.build_transforms(mean=(0.5,), std=(0.5,))
    zero_img = Image.fromarray(np.zeros((28, 28), dtype=np.uint8), mode="L")
    zero_t = tfm(zero_img)
    assert zero_t.shape == (1, 28, 28)
    assert zero_t.dtype == torch.float32
    assert torch.allclose(zero_t, torch.full((1, 28, 28), -1.0), atol=1e-6)


def test_build_transforms_maps_255_to_plus_one():
    tfm = data.build_transforms(mean=(0.5,), std=(0.5,))
    max_img = Image.fromarray(np.full((28, 28), 255, dtype=np.uint8), mode="L")
    max_t = tfm(max_img)
    assert torch.allclose(max_t, torch.full((1, 28, 28), 1.0), atol=1e-6)


@pytest.mark.parametrize("bad_mean,bad_std", [((), (0.5,)), ((0.5,), ()), ((0.5,), (0.0,)), ((0.5,), (-0.1,))])
def test_build_transforms_rejects_invalid_stats(bad_mean, bad_std):
    with pytest.raises(ValueError):
        data.build_transforms(mean=bad_mean, std=bad_std)


def test_split_train_val_is_disjoint_and_stratified():
    targets = np.repeat(np.arange(10, dtype=np.int64), 20)
    train_idx, val_idx = data.split_train_val(targets, val_ratio=0.2, seed=42)
    assert train_idx.size == 160
    assert val_idx.size == 40
    assert set(train_idx.tolist()).isdisjoint(set(val_idx.tolist()))
    assert np.all(np.bincount(targets[train_idx], minlength=10) == 16)
    assert np.all(np.bincount(targets[val_idx], minlength=10) == 4)


def test_split_train_val_is_reproducible_for_same_seed():
    targets = np.repeat(np.arange(10, dtype=np.int64), 10)
    tr1, va1 = data.split_train_val(targets, val_ratio=0.2, seed=42)
    tr2, va2 = data.split_train_val(targets, val_ratio=0.2, seed=42)
    assert np.array_equal(tr1, tr2)
    assert np.array_equal(va1, va2)


@pytest.mark.parametrize("bad_ratio", [0.0, 1.0, -0.2, 1.5])
def test_split_train_val_rejects_invalid_ratio(bad_ratio):
    with pytest.raises(ValueError):
        data.split_train_val(np.array([0, 1, 0, 1]), val_ratio=bad_ratio, seed=42)


def test_split_train_val_rejects_bool_seed_and_empty_targets():
    with pytest.raises(TypeError):
        data.split_train_val(np.array([0, 1, 0, 1]), val_ratio=0.5, seed=True)
    with pytest.raises(ValueError):
        data.split_train_val(np.array([]), val_ratio=0.2, seed=42)


def test_build_dataloaders_from_datasets_shapes_and_counts():
    x_train = torch.randn(100, 1, 28, 28)
    y_train = torch.arange(10, dtype=torch.int64).repeat(10)
    x_test = torch.randn(20, 1, 28, 28)
    y_test = torch.arange(10, dtype=torch.int64).repeat(2)
    bundle = data.build_dataloaders_from_datasets(
        TensorDataset(x_train, y_train),
        TensorDataset(x_test, y_test),
        batch_size=16,
        val_ratio=0.2,
        seed=42,
        num_workers=0,
    )
    xb, yb = next(iter(bundle.train_loader))
    assert xb.shape == (16, 1, 28, 28)
    assert yb.shape == (16,)
    assert yb.dtype == torch.int64
    assert sum(bundle.class_counts["train"].values()) == 80
    assert sum(bundle.class_counts["val"].values()) == 20
    assert sum(bundle.class_counts["test"].values()) == 20


def test_inventory_data_dir_ignores_gitkeep_and_detects_hash_change(tmp_path):
    (tmp_path / ".gitkeep").write_bytes(b"")
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"abc")
    before = data.inventory_data_dir(tmp_path)
    assert len(before) == 1
    assert before[0]["rel_path"] == "sample.bin"
    sample.write_bytes(b"abcd")
    after = data.inventory_data_dir(tmp_path)
    assert before[0]["sha256"] != after[0]["sha256"]


def test_inventory_missing_dir_returns_empty_tuple(tmp_path):
    assert data.inventory_data_dir(tmp_path / "missing") == ()
