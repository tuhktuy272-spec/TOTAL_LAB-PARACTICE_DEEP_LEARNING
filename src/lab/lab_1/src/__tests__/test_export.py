import json
import matplotlib.pyplot as plt
import pytest

from lab_1.src import export


def test_create_run_dir_rejects_equal_protected_dir(tmp_path):
    protected = tmp_path / "data_protected"
    protected.mkdir()
    with pytest.raises(ValueError):
        export.create_run_dir(protected, [protected])


def test_create_run_dir_rejects_inside_and_parent_of_protected_dir(tmp_path):
    protected = tmp_path / "data_protected"
    protected.mkdir()
    with pytest.raises(ValueError):
        export.create_run_dir(protected / "sub", [protected])
    with pytest.raises(ValueError):
        export.create_run_dir(tmp_path, [protected])


def test_create_run_dir_generates_unique_ids_and_rejects_duplicate(tmp_path):
    protected = tmp_path / "data_protected"
    protected.mkdir()
    out_root = tmp_path / "outputs"
    run_id_1, run_dir_1 = export.create_run_dir(out_root, [protected])
    run_id_2, run_dir_2 = export.create_run_dir(out_root, [protected])
    assert run_id_1 != run_id_2
    assert run_dir_1.is_dir() and run_dir_2.is_dir()
    with pytest.raises(FileExistsError):
        export.create_run_dir(out_root, [protected], run_id=run_id_1)


@pytest.mark.parametrize("bad_rel", ["../escape.txt", "/abs/path.txt", "a/../../b.txt"])
def test_resolve_run_path_blocks_traversal_and_absolute(tmp_path, bad_rel):
    run_dir = tmp_path / "run_01"
    run_dir.mkdir()
    with pytest.raises(ValueError):
        export.resolve_run_path(run_dir, bad_rel)


def test_write_manifest_atomic_update_and_rejects_nan_inf(tmp_path):
    run_dir = tmp_path / "run_02"
    run_dir.mkdir()
    m_path = export.write_manifest(run_dir, {"status": "RUNNING"})
    assert json.loads(m_path.read_text(encoding="utf-8"))["status"] == "RUNNING"
    export.write_manifest(run_dir, {"status": "COMPLETED"})
    assert json.loads(m_path.read_text(encoding="utf-8"))["status"] == "COMPLETED"
    with pytest.raises(ValueError):
        export.write_manifest(run_dir, {"bad": float("nan")})
    with pytest.raises(ValueError):
        export.write_manifest(run_dir, {"bad": float("inf")})


def test_write_csv_prevents_overwrite_and_rejects_nan(tmp_path):
    run_dir = tmp_path / "run_03"
    run_dir.mkdir()
    csv_path = export.write_csv(
        run_dir,
        "summary.csv",
        ["col_a", "col_b"],
        [{"col_a": 1, "col_b": 0.5}],
    )
    assert csv_path.is_file()
    with pytest.raises(FileExistsError):
        export.write_csv(run_dir, "summary.csv", ["col_a", "col_b"], [])
    with pytest.raises(ValueError):
        export.write_csv(run_dir, "bad.csv", ["col_a"], [{"col_a": float("nan")}])


def test_save_figure_verifies_png_and_prevents_overwrite(tmp_path):
    run_dir = tmp_path / "run_04"
    run_dir.mkdir()
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    info = export.save_figure(run_dir, "figures/sample.png", fig)
    assert info["width"] > 0 and info["height"] > 0
    with pytest.raises(FileExistsError):
        export.save_figure(run_dir, "figures/sample.png", fig)
    plt.close(fig)
