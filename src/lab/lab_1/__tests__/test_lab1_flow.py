from dataclasses import replace
import json
import matplotlib.pyplot as plt
import torch
from torch.utils.data import TensorDataset

from lab_1.config import settings
from lab_1.src import data, experiments, export, figures, metrics, models, trainer


def _run_once(data_dir, out_root):
    run_id, run_dir = export.create_run_dir(out_root, [data_dir])
    before = data.inventory_data_dir(data_dir)
    export.write_manifest(run_dir, {"run_id": run_id, "status": "RUNNING"})

    trainer.seed_everything(settings.SEED)
    x_train = torch.randn(100, 1, 28, 28)
    y_train = torch.arange(10, dtype=torch.int64).repeat(10)
    x_test = torch.randn(30, 1, 28, 28)
    y_test = torch.arange(10, dtype=torch.int64).repeat(3)
    bundle = data.build_dataloaders_from_datasets(
        TensorDataset(x_train, y_train),
        TensorDataset(x_test, y_test),
        batch_size=16,
        val_ratio=0.2,
        seed=settings.SEED,
        num_workers=0,
    )
    short_specs = tuple(replace(s, epochs=2) for s in settings.EXPERIMENT_SPECS)
    device = torch.device("cpu")
    suite = experiments.run_experiment_suite(
        bundle.train_loader,
        bundle.val_loader,
        short_specs,
        device,
        seed=settings.SEED,
    )
    baseline_res = suite["results_by_id"]["EXP-00"]
    baseline_model = suite["models_by_id"]["EXP-00"]
    w_path = export.resolve_run_path(run_dir, "checkpoints/best_baseline.pt")
    m_path = export.resolve_run_path(run_dir, "checkpoints/best_baseline.meta.json")
    trainer.save_checkpoint(
        w_path,
        m_path,
        baseline_res.best_state_dict,
        baseline_res.spec,
        baseline_res.best_epoch,
        baseline_res.best_val_loss,
        baseline_res.best_val_acc,
    )
    xb, _ = next(iter(bundle.val_loader))
    passed, max_diff = trainer.verify_checkpoint_parity(
        baseline_model,
        w_path,
        m_path,
        xb,
        device,
    )
    assert passed is True and max_diff < 1e-6

    selected_id = suite["selected_exp_id"]
    selected_model = suite["models_by_id"][selected_id]
    preds = metrics.predict_loader(selected_model, bundle.test_loader, device)
    eval_res = metrics.compute_classification_metrics(
        preds["y_true"],
        preds["y_pred"],
        settings.CLASS_NAMES,
    )
    fig = figures.plot_confusion_matrix(eval_res["confusion_matrix"], settings.CLASS_NAMES)
    export.save_figure(run_dir, "figures/confusion_matrix.png", fig)
    plt.close(fig)

    export.write_csv(
        run_dir,
        "experiments.csv",
        list(suite["records"][0].keys()),
        suite["records"],
    )
    after = data.inventory_data_dir(data_dir)
    assert before == after
    export.write_manifest(
        run_dir,
        {
            "run_id": run_id,
            "status": "COMPLETED",
            "selected_exp_id": selected_id,
            "parity_passed": passed,
        },
    )
    return run_id, run_dir


def test_lab1_end_to_end_flow_and_unique_run_ids(tmp_path):
    data_dir = tmp_path / "data_src"
    data_dir.mkdir()
    (data_dir / "marker.bin").write_bytes(b"immutable")
    out_root = tmp_path / "out_runs"

    run_id_1, run_dir_1 = _run_once(data_dir, out_root)
    run_id_2, run_dir_2 = _run_once(data_dir, out_root)
    assert run_id_1 != run_id_2
    assert (run_dir_1 / "experiments.csv").is_file()
    assert (run_dir_2 / "figures" / "confusion_matrix.png").is_file()
    m1 = json.loads((run_dir_1 / "manifest.json").read_text(encoding="utf-8"))
    assert m1["status"] == "COMPLETED"
