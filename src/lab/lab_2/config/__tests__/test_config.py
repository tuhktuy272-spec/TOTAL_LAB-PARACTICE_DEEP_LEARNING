from pathlib import Path
import pytest

from lab_2.config import paths, settings as cfg


def test_default_paths_are_resolved():
    assert paths.data_root().is_absolute()
    assert paths.output_root().is_absolute()
    assert paths.NOTEBOOK_FILE.name == "notebook_lab2.ipynb"


def test_env_override_after_import(monkeypatch, tmp_path):
    custom_data = tmp_path / "custom_data"
    custom_out = tmp_path / "custom_out"
    monkeypatch.setenv("DL_LAB2_DATA_DIR", str(custom_data))
    monkeypatch.setenv("DL_LAB2_OUTPUT_ROOT", str(custom_out))
    assert paths.data_root() == custom_data.resolve()
    assert paths.output_root() == custom_out.resolve()


def test_env_override_rejects_relative(monkeypatch):
    monkeypatch.setenv("DL_LAB2_DATA_DIR", "relative/data")
    with pytest.raises(ValueError):
        paths.data_root()
    monkeypatch.delenv("DL_LAB2_DATA_DIR", raising=False)
    monkeypatch.setenv("DL_LAB2_OUTPUT_ROOT", "relative/out")
    with pytest.raises(ValueError):
        paths.output_root()


def test_settings_constants_and_specs():
    assert len(cfg.CLASS_NAMES) == 10
    assert cfg.NUM_CLASSES == 10
    assert cfg.IMG_SIZE == 128
    assert len(cfg.ARCH_SPECS) == 4
    assert [s.exp_id for s in cfg.ARCH_SPECS] == [
        "EXP-TL-RESNET",
        "EXP-FT-RESNET",
        "EXP-FT-VGG",
        "EXP-FT-DENSENET",
    ]
    assert len(cfg.HPARAM_DELTAS) == 3
    assert [d.exp_id for d in cfg.HPARAM_DELTAS] == [
        "HP-LR-HIGH",
        "HP-BS-32",
        "HP-REG",
    ]
