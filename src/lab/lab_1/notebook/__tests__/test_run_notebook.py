import json
import nbformat
from nbclient import NotebookClient

from lab_1.config import paths


def test_run_notebook_end_to_end_smoke(monkeypatch, tmp_path):
    data_dir = tmp_path / "data_smoke"
    out_dir = tmp_path / "output_smoke"
    ipython_dir = tmp_path / ".ipython"
    runtime_dir = tmp_path / ".jupyter_runtime"
    data_dir.mkdir()
    ipython_dir.mkdir()
    runtime_dir.mkdir()
    monkeypatch.setenv("DL_LAB1_DATA_DIR", str(data_dir))
    monkeypatch.setenv("DL_LAB1_OUTPUT_ROOT", str(out_dir))
    monkeypatch.setenv("DL_LAB1_SMOKE_TEST", "1")
    monkeypatch.setenv("IPYTHONDIR", str(ipython_dir))
    monkeypatch.setenv("JUPYTER_RUNTIME_DIR", str(runtime_dir))

    nb = nbformat.read(paths.NOTEBOOK_FILE, as_version=4)
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None

    client = NotebookClient(
        nb,
        timeout=120,
        kernel_name="dl-lab1",
        allow_errors=False,
        resources={"metadata": {"path": str(paths.NOTEBOOK_FILE.parent)}},
    )
    client.execute()

    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert all(c.execution_count is not None for c in code_cells)

    run_dirs = [p for p in out_dir.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    manifest = json.loads((run_dirs[0] / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "COMPLETED"
    assert manifest["parity_check"]["passed"] is True
    assert (run_dirs[0] / "experiments.csv").is_file()
    assert (run_dirs[0] / "test_summary.csv").is_file()
    assert (run_dirs[0] / "checkpoints" / "best_baseline.pt").is_file()
    assert (run_dirs[0] / "figures" / "confusion_matrix.png").is_file()
