# Lab 2 · `notebook/__tests__/`

Kiểm thử tầng 3 cho notebook và quy chuẩn mã sạch:
- `test_notebook.py`: kiểm tra `nbformat` v4, đủ 12 tag `C01–C12`, AST hợp lệ, không wildcard import, 0 comment / 0 docstring / 0 icon trên toàn bộ `.py`, `.css` và code cell.
- `test_run_notebook.py`: chạy đầu-cuối `notebook_lab2.ipynb` bằng `NotebookClient` (`kernel_name="dl-lab2"`, `allow_errors=False`, `DL_LAB2_SMOKE=1`) và xác minh `manifest.json` chốt `COMPLETED` cùng ≥ 7 event files TensorBoard.
