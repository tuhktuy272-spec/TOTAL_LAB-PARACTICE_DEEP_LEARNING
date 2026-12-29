# 05 · Error Remediation Log (Lab 2)

1. **Matplotlib `TkAgg` `TclError` trong `pytest` sandbox (Windows Python 3.14):**
   - *Nguyên nhân:* `src/figures.py` không ép `matplotlib.use("Agg")` để giữ inline PNG hoạt động trong JupyterLab, khiến `pytest` chạy headless thử mở `TkAgg`.
   - *Khắc phục:* Thêm `matplotlib.use("Agg")` ở đầu các file test vẽ hình (`test_visuals.py`, `test_export.py`, `test_lab2_flow.py`), giữ nguyên `src/figures.py` sạch cho notebook.
2. **Lỗi dấu ngoặc kép trong `C06` (`SyntaxError` bắt bởi `test_notebook.py`):**
   - *Nguyên nhân:* Chuỗi `f"TensorBoard command: tensorboard --logdir \"{tb_root}\""` trong script sinh notebook mất ký tự escape `\"`.
   - *Khắc phục:* Đổi sang `f'TensorBoard command: tensorboard --logdir "{tb_root}"'` và sinh lại notebook.
3. **`PermissionError` trên `C:\Users\ThisPC\.ipython\profile_default\history.sqlite` khi chạy `test_run_notebook.py` trong sandbox:**
   - *Nguyên nhân:* Kernel IPython mặc định mở SQLite history ngoài thư mục workspace.
   - *Khắc phục:* Thiết lập `IPYTHONDIR` và `JUPYTER_RUNTIME_DIR` trỏ vào `tmp_path` bằng `monkeypatch.setenv`.
