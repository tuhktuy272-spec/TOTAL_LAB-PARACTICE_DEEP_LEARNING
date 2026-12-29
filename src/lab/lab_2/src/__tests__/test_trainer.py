from pathlib import Path
import torch
from torch.utils.data import DataLoader, TensorDataset

from lab_2.config.settings import ExperimentSpec
from lab_2.src.models import build_pretrained_model
from lab_2.src.trainer import (
    save_checkpoint,
    train_with_tensorboard,
    verify_checkpoint_parity,
)


def test_train_with_tensorboard_and_checkpoint_parity(tmp_path):
    x_tr = torch.randn(12, 3, 64, 64)
    y_tr = torch.tensor([i % 10 for i in range(12)], dtype=torch.long)
    x_va = torch.randn(8, 3, 64, 64)
    y_va = torch.tensor([i % 10 for i in range(8)], dtype=torch.long)
    train_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=4, shuffle=True)
    val_loader = DataLoader(TensorDataset(x_va, y_va), batch_size=4, shuffle=False)

    spec = ExperimentSpec(
        exp_id="TEST-TB",
        arch="resnet18",
        mode="freeze",
        optimizer="adamw",
        lr=1e-3,
        weight_decay=1e-4,
        batch_size=4,
        dropout=0.2,
        epochs=1,
    )
    model = build_pretrained_model("resnet18", num_classes=10, mode="freeze", pretrained=False)
    tb_dir = tmp_path / "tb" / "TEST-TB"
    res = train_with_tensorboard(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        spec=spec,
        device=torch.device("cpu"),
        tb_dir=tb_dir,
        seed=42,
        img_size=64,
    )
    assert len(res.history) == 1
    assert res.best_epoch == 1
    event_files = list(Path(res.tb_dir).glob("events.out.tfevents.*"))
    assert len(event_files) >= 1

    model.load_state_dict(res.best_state_dict)
    w_path = tmp_path / "ckpt" / "best.pt"
    m_path = tmp_path / "ckpt" / "best.meta.json"
    save_checkpoint(w_path, m_path, res.best_state_dict, spec, res.best_epoch, res.best_val_loss, res.best_val_acc)
    passed, max_diff = verify_checkpoint_parity(model, w_path, m_path, x_va[:2], torch.device("cpu"), atol=1e-6)
    assert passed is True
    assert max_diff < 1e-6
