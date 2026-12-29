from dataclasses import replace
import torch
from torch.utils.data import DataLoader, TensorDataset

from lab_1.config import settings
from lab_1.src import experiments


def test_run_experiment_suite_returns_all_five_configs():
    x = torch.randn(40, 1, 28, 28)
    y = torch.arange(10, dtype=torch.int64).repeat(4)
    loader = DataLoader(TensorDataset(x, y), batch_size=20, shuffle=False)
    short_specs = tuple(replace(spec, epochs=2) for spec in settings.EXPERIMENT_SPECS)
    suite = experiments.run_experiment_suite(
        loader,
        loader,
        short_specs,
        torch.device("cpu"),
        seed=42,
    )
    exp_ids = [row["exp_id"] for row in suite["records"]]
    assert exp_ids == ["EXP-00", "EXP-01", "EXP-02", "EXP-03", "EXP-04"]
    assert suite["selected_exp_id"] in exp_ids
    best_row = max(
        suite["records"],
        key=lambda r: (r["best_val_acc"], -r["best_val_loss"]),
    )
    assert suite["selected_exp_id"] == best_row["exp_id"]
