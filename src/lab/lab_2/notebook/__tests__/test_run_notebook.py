import json
from pathlib import Path
from nbclient import NotebookClient
import nbformat

from lab_2.config import paths


def test_run_notebook_smoke_offline(monkeypatch, tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "sentinel.bin").write_bytes(b"smoke-cifar10")
    out_dir = tmp_path / "output"

    monkeypatch.setenv("DL_LAB2_DATA_DIR", str(data_dir))
    monkeypatch.setenv("DL_LAB2_OUTPUT_ROOT", str(out_dir))
    monkeypatch.setenv("DL_LAB2_SMOKE", "1")
    monkeypatch.setenv("IPYTHONDIR", str(tmp_path / "ipython"))
    monkeypatch.setenv("JUPYTER_RUNTIME_DIR", str(tmp_path / "jupyter_runtime"))

    nb = nbformat.read(paths.NOTEBOOK_FILE, as_version=4)
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None

    client = NotebookClient(
        nb,
        timeout=300,
        kernel_name="dl-lab2",
        allow_errors=False,
        resources={"metadata": {"path": str(paths.NOTEBOOK_FILE.parent)}},
    )
    client.execute()

    manifests = list(out_dir.rglob("manifest.json"))
    assert len(manifests) == 1
    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    assert manifest["status"] == "COMPLETED"
    assert manifest["checks"]["source_data_intact"] is True
    assert manifest["checks"]["checkpoint_parity"] is True

    tb_events = list(manifests[0].parent.rglob("events.out.tfevents.*"))
    assert len(tb_events) >= 7
