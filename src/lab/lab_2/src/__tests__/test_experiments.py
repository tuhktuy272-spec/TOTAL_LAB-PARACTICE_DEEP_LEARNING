import torch
from torch.utils.data import DataLoader, TensorDataset

from lab_2.config.settings import ExperimentSpec, HParamDelta
from lab_2.src.experiments import run_arch_suite, run_hparam_suite


def test_arch_and_hparam_suites_offline(tmp_path):
    x_tr = torch.randn(12, 3, 64, 64)
    y_tr = torch.tensor([i % 10 for i in range(12)], dtype=torch.long)
    x_va = torch.randn(8, 3, 64, 64)
    y_va = torch.tensor([i % 10 for i in range(8)], dtype=torch.long)
    tr_ds = TensorDataset(x_tr, y_tr)
    va_ds = TensorDataset(x_va, y_va)

    specs = (
        ExperimentSpec(exp_id="E1", arch="resnet18", mode="freeze", lr=1e-3, batch_size=4, epochs=1),
        ExperimentSpec(exp_id="E2", arch="resnet18", mode="partial_unfreeze", lr=3e-4, batch_size=4, epochs=1),
    )
    arch_res, best_id = run_arch_suite(
        train_loader=DataLoader(tr_ds, batch_size=4, shuffle=True),
        val_loader=DataLoader(va_ds, batch_size=4, shuffle=False),
        specs=specs,
        device=torch.device("cpu"),
        tb_root=tmp_path / "tb_arch",
        seed=42,
        img_size=64,
        pretrained=False,
    )
    assert set(arch_res.keys()) == {"E1", "E2"}
    assert best_id in arch_res

    deltas = (
        HParamDelta(exp_id="HP-1", lr=1e-3),
        HParamDelta(exp_id="HP-2", batch_size=6),
    )

    def loaders_factory(bs):
        return (
            DataLoader(tr_ds, batch_size=bs, shuffle=True),
            DataLoader(va_ds, batch_size=bs, shuffle=False),
        )

    hp_res, best_hp = run_hparam_suite(
        base_result=arch_res[best_id],
        deltas=deltas,
        loaders_factory=loaders_factory,
        device=torch.device("cpu"),
        tb_root=tmp_path / "tb_hp",
        seed=42,
        img_size=64,
        pretrained=False,
    )
    assert set(hp_res.keys()) == {"BEST-P04", "HP-1", "HP-2"}
    assert best_hp in hp_res
