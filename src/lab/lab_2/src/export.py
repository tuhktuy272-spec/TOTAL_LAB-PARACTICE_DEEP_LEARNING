import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import secrets

from PIL import Image


def _is_within(path, parent):
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def create_run_dir(root, protected_dirs=()):
    base = Path(root).resolve()
    for protected in protected_dirs:
        p_res = Path(protected).resolve()
        if _is_within(base, p_res):
            raise ValueError(f"Output root cannot be inside protected directory: {p_res}")
    base.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_id = f"{stamp}_{secrets.token_hex(3)}"
    run_dir = (base / run_id).resolve()
    if not _is_within(run_dir, base):
        raise ValueError("Invalid run directory path")
    run_dir.mkdir(parents=False, exist_ok=False)
    return run_id, run_dir


def ensure_inside_run_dir(run_dir, rel_path):
    base = Path(run_dir).resolve()
    rel = Path(rel_path)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Invalid relative artifact path: {rel_path}")
    target = (base / rel).resolve()
    if not _is_within(target, base):
        raise ValueError(f"Artifact escapes run_dir: {rel_path}")
    return target


def write_manifest(run_dir, payload):
    target = ensure_inside_run_dir(run_dir, "manifest.json")
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(str(tmp), str(target))
    return target


def read_manifest(run_dir):
    target = ensure_inside_run_dir(run_dir, "manifest.json")
    return json.loads(target.read_text(encoding="utf-8"))


def export_csv(run_dir, rel_path, fieldnames, rows):
    target = ensure_inside_run_dir(run_dir, rel_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    with target.open("r", encoding="utf-8", newline="") as handle:
        read_rows = list(csv.DictReader(handle))
    if len(read_rows) != len(rows):
        raise RuntimeError(f"CSV verification mismatch for {rel_path}")
    return target


def export_figure(run_dir, rel_path, fig, dpi=150):
    target = ensure_inside_run_dir(run_dir, rel_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(target), dpi=dpi, bbox_inches="tight")
    with Image.open(str(target)) as img:
        w, h = img.size
        if w <= 0 or h <= 0:
            raise RuntimeError(f"Invalid exported image dimensions for {rel_path}")
    return target
