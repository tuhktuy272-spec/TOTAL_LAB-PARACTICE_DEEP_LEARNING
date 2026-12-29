import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import secrets
from PIL import Image


def _is_subpath(child, parent):
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _validate_output_root(root, protected_dirs):
    resolved_root = Path(root).resolve()
    for protected in protected_dirs:
        resolved_protected = Path(protected).resolve()
        if resolved_root == resolved_protected:
            raise ValueError(f"Output root cannot equal protected directory: {resolved_protected}")
        if _is_subpath(resolved_root, resolved_protected):
            raise ValueError(f"Output root cannot reside inside protected directory: {resolved_protected}")
        if _is_subpath(resolved_protected, resolved_root):
            raise ValueError(f"Output root cannot contain protected directory: {resolved_protected}")
    return resolved_root


def generate_run_id():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    suffix = secrets.token_hex(3)
    return f"{stamp}_{suffix}"


def create_run_dir(root, protected_dirs, run_id=None):
    safe_root = _validate_output_root(root, protected_dirs)
    safe_root.mkdir(parents=True, exist_ok=True)
    chosen_id = run_id if run_id is not None else generate_run_id()
    if "/" in chosen_id or "\\" in chosen_id or ".." in chosen_id or not chosen_id.strip():
        raise ValueError("Invalid run_id")
    run_dir = (safe_root / chosen_id).resolve()
    if not _is_subpath(run_dir, safe_root) or run_dir == safe_root:
        raise ValueError("Resolved run_dir escapes output root")
    run_dir.mkdir(parents=False, exist_ok=False)
    return chosen_id, run_dir


def resolve_run_path(run_dir, rel_path):
    base = Path(run_dir).resolve()
    rel = Path(rel_path)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Path must be relative inside run_dir: {rel_path}")
    target = (base / rel).resolve()
    if not _is_subpath(target, base) or target == base:
        raise ValueError(f"Path escapes run_dir: {rel_path}")
    return target


def _assert_no_nan(value):
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        raise ValueError("NaN or Inf is not allowed in exported files")
    if isinstance(value, dict):
        for val in value.values():
            _assert_no_nan(val)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _assert_no_nan(item)


def write_manifest(run_dir, payload):
    _assert_no_nan(payload)
    target = resolve_run_path(run_dir, "manifest.json")
    tmp_path = target.with_suffix(".json.tmp")
    tmp_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    os.replace(tmp_path, target)
    return target


def write_csv(run_dir, rel_path, fieldnames, rows):
    target = resolve_run_path(run_dir, rel_path)
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    for row in rows:
        _assert_no_nan(row)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})
    return target


def save_figure(run_dir, rel_path, fig, dpi=140):
    target = resolve_run_path(run_dir, rel_path)
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite existing figure: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=dpi, bbox_inches="tight")
    with Image.open(target) as img:
        img.load()
        width, height = img.size
    if width <= 0 or height <= 0:
        raise ValueError("Saved figure has non-positive dimensions")
    return {"path": str(rel_path), "width": int(width), "height": int(height)}
