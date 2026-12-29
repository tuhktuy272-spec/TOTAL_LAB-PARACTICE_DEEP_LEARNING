from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, TensorDataset

from lab_2.config import settings as cfg
from lab_2.config.settings import ExperimentSpec, HParamDelta
from lab_2.src.data import build_loaders_from_datasets, inventory_data_dir
from lab_2.src.experiments import run_arch_suite, run_hparam_suite
from lab_2.src.export import create_run_dir, export_csv, export_figure, read_manifest, write_manifest
from lab_2.src.figures import plot_arch_comparison, plot_confusion_matrix, plot_hparam_comparison
from lab_2.src.metrics import compute_classification_metrics, predict_loader
from lab_2.src.models import build_pretrained_model
from lab_2.src.trainer import save_checkpoint, verify_checkpoint_parity


def test_lab2_end_to_end_flow(tmp_path):
    data_dir = tmp_path / "raw_data"
    data_dir.mkdir()
    (data_dir / "sentinel.bin").write_bytes(b"cifar10-sentinel")
    before = inventory_data_dir(data_dir)

    out_root = tmp_path / "output"
    run_id, run_dir = create_run_dir(out_root, protected_dirs=(data_dir,))
    write_manifest(run_dir, {"run_id": run_id, "status": "RUNNING"})

    x_tr = torch.randn(20, 3, 64, 64)
    y_tr = torch.tensor([i % 10 for i in range(20)], dtype=torch.long)
    x_te = torch.randn(10, 3, 64, 64)
    y_te = torch.tensor([i % 10 for i in range(10)], dtype=torch.long)
    bundle = build_loaders_from_datasets(
        TensorDataset(x_tr, y_tr),
        TensorDataset(x_te, y_te),
        batch_size=4,
        val_ratio=0.5,
        seed=42,
    )

    specs = (
        ExperimentSpec(exp_id="EXP-TL-RESNET", arch="resnet18", mode="freeze", lr=1e-3, batch_size=4, epochs=1),
        ExperimentSpec(exp_id="EXP-FT-RESNET", arch="resnet18", mode="partial_unfreeze", lr=3e-4, batch_size=4, epochs=1),
    )
    arch_res, best_arch_id = run_arch_suite(
        bundle.train_loader,
        bundle.val_loader,
        specs=specs,
        device=torch.device("cpu"),
        tb_root=run_dir / "tensorboard",
        seed=42,
        img_size=64,
        pretrained=False,
    )

    deltas = (HParamDelta(exp_id="HP-LR-HIGH", lr=1e-3),)

    def loaders_factory(bs):
        b = build_loaders_from_datasets(
            TensorDataset(x_tr, y_tr),
            TensorDataset(x_te, y_te),
            batch_size=bs,
            val_ratio=0.5,
            seed=42,
        )
        return b.train_loader, b.val_loader

    hp_res, best_hp_id = run_hparam_suite(
        base_result=arch_res[best_arch_id],
        deltas=deltas,
        loaders_factory=loaders_factory,
        device=torch.device("cpu"),
        tb_root=run_dir / "tensorboard",
        seed=42,
        img_size=64,
        pretrained=False,
    )
    best_res = hp_res[best_hp_id]
    best_model = build_pretrained_model(best_res.spec.arch, num_classes=10, mode=best_res.spec.mode, dropout=best_res.spec.dropout, pretrained=False)
    best_model.load_state_dict(best_res.best_state_dict)

    w_path, m_path = save_checkpoint(
        run_dir / "checkpoints" / "best_finetuned.pt",
        run_dir / "checkpoints" / "best_finetuned.meta.json",
        best_res.best_state_dict,
        best_res.spec,
        best_res.best_epoch,
        best_res.best_val_loss,
        best_res.best_val_acc,
    )
    passed, max_diff = verify_checkpoint_parity(best_model, w_path, m_path, x_te[:2], torch.device("cpu"))
    assert passed and max_diff < 1e-6

    yt, yp, _ = predict_loader(best_model, bundle.test_loader, torch.device("cpu"))
    metrics = compute_classification_metrics(yt, yp, cfg.CLASS_NAMES)
    export_csv(
        run_dir,
        "test_summary.csv",
        ["model_tag", "accuracy", "macro_precision", "macro_recall", "macro_f1"],
        [{"model_tag": "BEST", "accuracy": metrics["accuracy"], "macro_precision": metrics["macro_precision"], "macro_recall": metrics["macro_recall"], "macro_f1": metrics["macro_f1"]}],
    )
    fig1 = plot_arch_comparison(arch_res)
    export_figure(run_dir, "figures/arch_comparison.png", fig1)
    plt.close(fig1)
    fig2 = plot_hparam_comparison(hp_res)
    export_figure(run_dir, "figures/hparam_comparison.png", fig2)
    plt.close(fig2)
    fig3 = plot_confusion_matrix(metrics["confusion_matrix"], cfg.CLASS_NAMES)
    export_figure(run_dir, "figures/confusion_matrix.png", fig3)
    plt.close(fig3)

    tb_events = list((run_dir / "tensorboard").rglob("events.out.tfevents.*"))
    assert len(tb_events) >= 3

    after = inventory_data_dir(data_dir)
    assert before == after
    write_manifest(run_dir, {"run_id": run_id, "status": "COMPLETED"})
    assert read_manifest(run_dir)["status"] == "COMPLETED"
