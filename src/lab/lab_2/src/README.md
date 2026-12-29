# Lab 2 · `src/`

Chứa toàn bộ mã nguồn xử lý của Lab 2 (một tệp một trách nhiệm, 0 comment / 0 docstring / 0 icon):

- `data.py`: nạp CIFAR-10, tách phân tầng `Train ∩ Val = ∅`, chuẩn hóa ImageNet và kiểm kê SHA-256.
- `models.py`: factory 3 kiến trúc (`resnet18`, `vgg11_bn`, `densenet121`), `set_frozen_bn_eval` và đếm tham số.
- `trainer.py`: vòng lặp train/val, ghi 4 loại log TensorBoard (`SummaryWriter`), lưu/tải checkpoint `weights_only=True`.
- `metrics.py`: suy luận không gradient, Accuracy/Precision/Recall/F1, Confusion Matrix 10×10 và trích mẫu đúng/sai.
- `experiments.py`: điều phối 4 cấu hình P04 và 3 biến thể siêu tham số P05.
- `figures.py` & `html_visualize/`: vẽ 6 biểu đồ Matplotlib và bảng HTML cô lập CSS (`.lab2-table`).
- `export.py`: quản lý vòng đời `output/<run_id>/`, manifest nguyên tử và xác minh đọc lại CSV/PNG.
