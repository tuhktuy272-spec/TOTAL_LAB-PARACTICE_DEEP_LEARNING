import os
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parents[1]
ROOT = LAB_DIR.parents[2]
DATA_DIR = ROOT / ".data" / "lab" / "lab2"
NOTEBOOK_FILE = LAB_DIR / "notebook" / "notebook_lab2.ipynb"
DEFAULT_OUTPUT = LAB_DIR / "output"


def data_root():
    value = os.environ.get("DL_LAB2_DATA_DIR")
    if value is None:
        return DATA_DIR.resolve()
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        raise ValueError("DL_LAB2_DATA_DIR must be an absolute path")
    return candidate.resolve()


def output_root():
    value = os.environ.get("DL_LAB2_OUTPUT_ROOT")
    if value is None:
        return DEFAULT_OUTPUT.resolve()
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        raise ValueError("DL_LAB2_OUTPUT_ROOT must be an absolute path")
    return candidate.resolve()
