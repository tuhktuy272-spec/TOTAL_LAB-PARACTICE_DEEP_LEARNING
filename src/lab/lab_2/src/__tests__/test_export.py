import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from lab_2.src.export import (
    create_run_dir,
    ensure_inside_run_dir,
    export_csv,
    export_figure,
    read_manifest,
    write_manifest,
)


def test_export_lifecycle_and_safety(tmp_path):
    protected = tmp_path / "protected_data"
    protected.mkdir()
    with pytest.raises(ValueError):
        create_run_dir(protected, protected_dirs=(protected,))

    out_root = tmp_path / "out"
    run_id_1, run_dir_1 = create_run_dir(out_root, protected_dirs=(protected,))
    run_id_2, run_dir_2 = create_run_dir(out_root, protected_dirs=(protected,))
    assert run_id_1 != run_id_2
    assert run_dir_1.is_dir() and run_dir_2.is_dir()

    with pytest.raises(ValueError):
        ensure_inside_run_dir(run_dir_1, "../escape.txt")

    write_manifest(run_dir_1, {"run_id": run_id_1, "status": "RUNNING"})
    assert read_manifest(run_dir_1)["status"] == "RUNNING"
    write_manifest(run_dir_1, {"run_id": run_id_1, "status": "COMPLETED"})
    assert read_manifest(run_dir_1)["status"] == "COMPLETED"

    csv_path = export_csv(run_dir_1, "metrics.csv", ["a", "b"], [{"a": 1, "b": 2}])
    assert csv_path.is_file()

    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    img_path = export_figure(run_dir_1, "figures/plot.png", fig)
    plt.close(fig)
    assert img_path.is_file()
