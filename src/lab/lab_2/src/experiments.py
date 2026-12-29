from dataclasses import replace
from pathlib import Path

from lab_2.src.models import build_pretrained_model
from lab_2.src.trainer import train_with_tensorboard


def _pick_best_key(results_map):
    return max(
        results_map.keys(),
        key=lambda k: (results_map[k].best_val_acc, -results_map[k].best_val_loss),
    )


def run_arch_suite(
    train_loader,
    val_loader,
    specs,
    device,
    tb_root,
    seed,
    img_size,
    num_classes=10,
    pretrained=True,
):
    tb_base = Path(tb_root).resolve()
    tb_base.mkdir(parents=True, exist_ok=True)
    results = {}
    for spec in specs:
        model = build_pretrained_model(
            arch=spec.arch,
            num_classes=num_classes,
            mode=spec.mode,
            dropout=spec.dropout,
            pretrained=pretrained,
        )
        res = train_with_tensorboard(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            spec=spec,
            device=device,
            tb_dir=tb_base / spec.exp_id,
            seed=seed,
            img_size=img_size,
        )
        results[spec.exp_id] = res
    best_exp_id = _pick_best_key(results)
    return results, best_exp_id


def apply_hparam_delta(base_spec, delta):
    updates = {"exp_id": delta.exp_id}
    if delta.lr is not None:
        updates["lr"] = float(delta.lr)
    if delta.batch_size is not None:
        updates["batch_size"] = int(delta.batch_size)
    if delta.dropout is not None:
        updates["dropout"] = float(delta.dropout)
    if delta.weight_decay is not None:
        updates["weight_decay"] = float(delta.weight_decay)
    return replace(base_spec, **updates)


def run_hparam_suite(
    base_result,
    deltas,
    loaders_factory,
    device,
    tb_root,
    seed,
    img_size,
    num_classes=10,
    pretrained=True,
):
    tb_base = Path(tb_root).resolve()
    tb_base.mkdir(parents=True, exist_ok=True)
    results = {"BEST-P04": base_result}
    for delta in deltas:
        spec = apply_hparam_delta(base_result.spec, delta)
        train_loader, val_loader = loaders_factory(spec.batch_size)
        model = build_pretrained_model(
            arch=spec.arch,
            num_classes=num_classes,
            mode=spec.mode,
            dropout=spec.dropout,
            pretrained=pretrained,
        )
        res = train_with_tensorboard(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            spec=spec,
            device=device,
            tb_dir=tb_base / spec.exp_id,
            seed=seed,
            img_size=img_size,
        )
        results[spec.exp_id] = res
    best_key = _pick_best_key(results)
    return results, best_key
