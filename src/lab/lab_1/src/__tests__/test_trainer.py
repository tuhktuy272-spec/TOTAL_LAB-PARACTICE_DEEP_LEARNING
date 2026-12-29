import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from lab_1.config.settings import ExperimentSpec
from lab_1.src import models, trainer


def test_seed_everything_makes_weight_init_reproducible():
    trainer.seed_everything(42)
    m1 = models.init_weights(models.FashionMLP(hidden_dims=(32,)), "relu")
    trainer.seed_everything(42)
    m2 = models.init_weights(models.FashionMLP(hidden_dims=(32,)), "relu")
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.equal(p1, p2)


def test_seed_everything_rejects_bool():
    with pytest.raises(TypeError):
        trainer.seed_everything(True)


def test_resolve_device_cpu_fallback():
    dev = trainer.resolve_device(prefer_cuda=False)
    assert dev == torch.device("cpu")


@pytest.mark.parametrize("opt_name,lr,momentum", [("adam", 1e-3, 0.0), ("sgd", 1e-2, 0.9)])
def test_build_optimizer_supported(opt_name, lr, momentum):
    model = models.FashionMLP(hidden_dims=(16,))
    opt = trainer.build_optimizer(model, name=opt_name, lr=lr, weight_decay=1e-4, momentum=momentum)
    assert opt is not None


@pytest.mark.parametrize(
    "name,lr,wd",
    [("rmsprop_unknown", 1e-3, 0.0), ("adam", 0.0, 0.0), ("adam", -1e-3, 0.0), ("adam", 1e-3, -0.1)],
)
def test_build_optimizer_rejects_invalid_args(name, lr, wd):
    model = models.FashionMLP(hidden_dims=(16,))
    with pytest.raises(ValueError):
        trainer.build_optimizer(model, name=name, lr=lr, weight_decay=wd)


def test_train_model_reduces_loss_and_checkpoint_parity_passes(tmp_path):
    trainer.seed_everything(42)
    x = torch.randn(32, 1, 28, 28)
    y = torch.arange(10, dtype=torch.int64).repeat(4)[:32]
    loader = DataLoader(TensorDataset(x, y), batch_size=16, shuffle=False)
    spec = ExperimentSpec(
        exp_id="TEST-00",
        hidden_dims=(64,),
        activation="relu",
        dropout=0.0,
        optimizer="adam",
        lr=1e-2,
        weight_decay=0.0,
        momentum=0.0,
        epochs=6,
    )
    model = models.init_weights(models.FashionMLP(hidden_dims=spec.hidden_dims), "relu")
    device = torch.device("cpu")
    result = trainer.train_model(model, loader, loader, spec, device, seed=42)
    assert len(result.history) == 6
    assert result.history[-1]["train_loss"] < result.history[0]["train_loss"]

    w_path = tmp_path / "ckpt.pt"
    m_path = tmp_path / "ckpt.meta.json"
    trainer.save_checkpoint(
        w_path,
        m_path,
        result.best_state_dict,
        spec,
        result.best_epoch,
        result.best_val_loss,
        result.best_val_acc,
    )
    passed, max_diff = trainer.verify_checkpoint_parity(
        model,
        w_path,
        m_path,
        x[:8],
        device,
        atol=1e-6,
    )
    assert passed is True
    assert max_diff < 1e-6


def test_train_model_rejects_non_positive_epochs():
    x = torch.randn(16, 1, 28, 28)
    y = torch.zeros(16, dtype=torch.int64)
    loader = DataLoader(TensorDataset(x, y), batch_size=8)
    spec = ExperimentSpec("BAD", (16,), "relu", 0.0, "adam", 1e-3, 0.0, 0.0, 0)
    model = models.FashionMLP(hidden_dims=(16,))
    with pytest.raises(ValueError):
        trainer.train_model(model, loader, loader, spec, torch.device("cpu"))
