import os
from pathlib import Path
import pytest

from lab_1.config import paths, settings


def test_default_lab_and_repo_roots():
    assert paths.LAB_DIR.name == "lab_1"
    assert paths.ROOT.name == "TOTAL_LAB-PARACTICE_DEEP_LEARNING"
    assert paths.NOTEBOOK_FILE == paths.LAB_DIR / "notebook" / "notebook_lab1.ipynb"


def test_default_data_root_without_env(monkeypatch):
    monkeypatch.delenv("DL_LAB1_DATA_DIR", raising=False)
    assert paths.data_root() == (paths.ROOT / ".data" / "lab" / "lab1").resolve()


def test_default_output_root_without_env(monkeypatch):
    monkeypatch.delenv("DL_LAB1_OUTPUT_ROOT", raising=False)
    assert paths.output_root() == (paths.LAB_DIR / "output").resolve()


def test_paths_independent_of_cwd(monkeypatch, tmp_path):
    monkeypatch.delenv("DL_LAB1_DATA_DIR", raising=False)
    monkeypatch.delenv("DL_LAB1_OUTPUT_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)
    assert paths.data_root() == (paths.ROOT / ".data" / "lab" / "lab1").resolve()
    assert paths.output_root() == (paths.LAB_DIR / "output").resolve()


def test_data_root_override_at_call_time(monkeypatch, tmp_path):
    custom = tmp_path / "data_override"
    monkeypatch.setenv("DL_LAB1_DATA_DIR", str(custom))
    assert paths.data_root() == custom.resolve()


def test_output_root_override_at_call_time(monkeypatch, tmp_path):
    custom = tmp_path / "out_override"
    monkeypatch.setenv("DL_LAB1_OUTPUT_ROOT", str(custom))
    assert paths.output_root() == custom.resolve()


def test_relative_data_override_raises(monkeypatch):
    monkeypatch.setenv("DL_LAB1_DATA_DIR", "relative/data")
    with pytest.raises(ValueError):
        paths.data_root()


def test_relative_output_override_raises(monkeypatch):
    monkeypatch.setenv("DL_LAB1_OUTPUT_ROOT", "relative/output")
    with pytest.raises(ValueError):
        paths.output_root()


def test_class_names_and_dimensions():
    assert len(settings.CLASS_NAMES) == settings.NUM_CLASSES == 10
    assert len(set(settings.CLASS_NAMES)) == 10
    assert settings.INPUT_SHAPE == (1, 28, 28)
    assert settings.INPUT_DIM == 784


def test_experiment_specs_immutable_and_unique():
    assert len(settings.EXPERIMENT_SPECS) == 5
    ids = [spec.exp_id for spec in settings.EXPERIMENT_SPECS]
    assert ids == ["EXP-00", "EXP-01", "EXP-02", "EXP-03", "EXP-04"]
    assert settings.EXPERIMENT_SPECS[0] == settings.BASELINE_SPEC
    with pytest.raises(AttributeError):
        settings.BASELINE_SPEC.lr = 0.5
