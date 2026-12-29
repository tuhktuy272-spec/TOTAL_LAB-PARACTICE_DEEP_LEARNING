# 04 · Test Execution Log (Lab 2)

- **Date**: 2026-12-29
- **Command**:
  ```powershell
  python -m pytest -o pythonpath=src/lab --import-mode=importlib -ra src/lab/lab_2/config/__tests__ src/lab/lab_2/src/__tests__ src/lab/lab_2/notebook/__tests__ src/lab/lab_2/__tests__
  ```
- **Result**: **`28 passed, 0 failed, 0 skipped`** (`40.83s`)
  - `config/__tests__/test_config.py`: 4 passed
  - `src/__tests__/test_data.py`: 5 passed
  - `src/__tests__/test_experiments.py`: 1 passed
  - `src/__tests__/test_export.py`: 1 passed
  - `src/__tests__/test_metrics.py`: 2 passed
  - `src/__tests__/test_models.py`: 9 passed
  - `src/__tests__/test_trainer.py`: 1 passed
  - `src/__tests__/test_visuals.py`: 1 passed
  - `notebook/__tests__/test_notebook.py`: 2 passed (gồm kiểm tra tự động 0 comment / 0 docstring / 0 icon)
  - `notebook/__tests__/test_run_notebook.py`: 1 passed (chạy sạch 12/12 cells qua `NotebookClient`, kernel `dl-lab2`)
  - `__tests__/test_lab2_flow.py`: 1 passed
