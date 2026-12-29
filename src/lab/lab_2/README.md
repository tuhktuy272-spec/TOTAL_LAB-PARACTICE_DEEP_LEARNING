# Lab 2 · Pretrained CNNs, Transfer Learning, Fine-tuning & TensorBoard (CIFAR-10)

- **Motivation/Background**: Thực hành Chương 3 môn Deep Learning — tái sử dụng 3 họ kiến trúc có sẵn từ `torchvision.models`, phân biệt Transfer Learning (đóng băng backbone) với Fine-tuning (mở khóa khối cuối), khảo sát siêu tham số và theo dõi huấn luyện bằng TensorBoard.
- **Purpose**: Cung cấp package `lab_2` tự chứa, bộ kiểm thử 4 tầng (`28/28 passed`) và notebook `notebook_lab2.ipynb` chạy lại được từ kernel sạch trên dữ liệu CIFAR-10.
- **Overview Pipeline**: Nạp CIFAR-10 → tách phân tầng `Train ∩ Val = ∅` → khảo sát 3 kiến trúc (`ResNet-18`, `VGG-11-BN`, `DenseNet-121`) → so sánh 4 cấu hình TL/FT (P04) → khảo sát 3 biến thể siêu tham số (P05) + TensorBoard → lưu/tải checkpoint `weights_only=True` & đánh giá Test (P06) → xuất artifact & xác minh SHA-256 (P07).
- **References**: [Plan Overview](../../../docs/plan/plan_overview/lab/lab2/plan_overview_lab2.md) · [Plan Detail](../../../docs/plan/plan_detail/lab/lab2/plan_detail_lab2.md) · [Architecture](../../../docs/description&report/architecture/adr/lab/lab2/architecture_lab2.md) · [Audit](../../../docs/description&report/audit/lab/lab2/code_base_audit.md) · [Report HTML](../../../docs/description&report/report/lab/lab2/lab2_report.html) · [Agent Logs](../../../docs/save_log_agents/lab/lab2/README.md)
- **Created**: 2026-12-29T10:58:00+07:00
- **Last Updated**: 2026-12-29T11:36:00+07:00

---

## 1. Project overview

Lab 2 triển khai bài toán phân loại 10 lớp ảnh màu **CIFAR-10** bằng 3 họ kiến trúc pretrained trên ImageNet (`ResNet-18`, `VGG-11-BN`, `DenseNet-121`), so sánh có kiểm soát giữa **Transfer Learning** và **Fine-tuning**, khảo sát siêu tham số (`lr`, `batch_size`, `dropout + weight_decay`) và tích hợp đầy đủ **TensorBoard** (`scalars`, `graph`, `images`, `histograms`).

---

## 2. Problem statement

1. Ảnh CIFAR-10 gốc `32×32` bị co quá sớm qua các tầng pooling/stride của backbone ImageNet → chuẩn hóa về `128×128` (hoặc `224×224` khi có GPU) kèm chuẩn hóa `IMAGENET_MEAN`/`IMAGENET_STD`.
2. Đóng băng backbone nhưng giữ `BatchNorm2d` ở chế độ `train()` sẽ làm lệch `running_mean`/`running_var` ImageNet → bắt buộc gọi `set_frozen_bn_eval(model)` sau `model.train()`.
3. Đảm bảo toàn bộ quá trình huấn luyện có thể giám sát qua TensorBoard và tái lập được bằng checkpoint an toàn `weights_only=True`.

---

## 3. Main features

- Factory thống nhất cho `resnet18`, `vgg11_bn`, `densenet121` ở hai chế độ `freeze` và `partial_unfreeze`.
- Bảo toàn thống kê `BatchNorm2d` đóng băng qua `set_frozen_bn_eval`.
- Tích hợp `SummaryWriter` ghi đủ 4 hạng mục (`add_scalar`, `add_graph`, `add_image`, `add_histogram`).
- So sánh có kiểm soát P04 (4 cấu hình) và P05 (3 biến thể đơn biến) chỉ trên `val`; tập `test` giữ kín đến P06.
- Lưu/tải checkpoint an toàn (`weights_only=True`) kèm kiểm chứng parity (`max_abs_diff < 1e-6`).
- Hệ thống bảng HTML tiếng Việt có dấu (`.lab2-table`) và 6 biểu đồ trực quan lưu trong `output/<run_id>/`.

---

## 4. System architecture

Kiến trúc phân lớp một chiều không vòng (chi tiết tại [architecture_lab2.md](../../../docs/description&report/architecture/adr/lab/lab2/architecture_lab2.md)):
`config/` → `src/data.py`, `src/models.py` → `src/trainer.py`, `src/metrics.py` → `src/experiments.py` → `src/figures.py`, `src/html_visualize/`, `src/export.py` → `notebook/notebook_lab2.ipynb`.

---

## 5. Folder structure

```text
src/lab/lab_2/
├── README.md
├── __init__.py
├── config/                  # paths.py, settings.py, __tests__/test_config.py
├── src/                     # data, models, trainer, metrics, experiments, figures, export, html_visualize/
├── notebook/                # notebook_lab2.ipynb, __tests__/{test_notebook.py, test_run_notebook.py}
├── __tests__/               # test_lab2_flow.py
└── output/                  # <run_id>/ (gitignored)
```

---

## 6. Installation / Run / Test

```powershell
# 1. Kích hoạt môi trường ảo
.\.venv\Scripts\Activate.ps1

# 2. Chạy bộ kiểm thử 4 tầng (offline, pretrained=False)
python -m pytest -o pythonpath=src/lab --import-mode=importlib -ra src/lab/lab_2/config/__tests__ src/lab/lab_2/src/__tests__ src/lab/lab_2/notebook/__tests__ src/lab/lab_2/__tests__

# 3. Mở JupyterLab và chọn kernel "Python 3 (DL Lab 2)" (dl-lab2)
python -m jupyterlab

# 4. Mở TensorBoard xem biểu đồ huấn luyện sau khi chạy notebook
tensorboard --logdir src/lab/lab_2/output/<run_id>/tensorboard
```

---

## 7. Example input → output

- **Input:** Tensor ảnh CIFAR-10 chuẩn hóa ImageNet shape `[B, 3, 128, 128]`, nhãn `int64` trong `0..9`.
- **Output:** Logits `[B, 10]`, 4 tệp CSV (`arch_comparison.csv`, `hparam_comparison.csv`, `class_metrics.csv`, `test_summary.csv`), 6 tệp PNG, 2 cặp checkpoint `.pt`/`.meta.json`, 7 tệp sự kiện TensorBoard và `manifest.json` (`COMPLETED`).

---

## 8. Results

Kết quả thực nghiệm từ phiên chạy xác minh (`CPU_STRATIFIED_PRETRAINED`, `800 train / 300 val / 500 test`, `128×128`, `2 epochs`, `pretrained=True`):

| Mô hình / Cấu hình | Val Acc | Test Acc | Macro F1 | Ghi chú |
| --- | ---: | ---: | ---: | --- |
| `EXP-TL-RESNET` (`resnet18`, `freeze`) | 61.00% | 66.20% | 65.70% | Baseline Transfer Learning |
| `EXP-FT-RESNET` (`resnet18`, `partial_unfreeze`) | 78.33% | — | — | Mở khóa `layer4 + fc` |
| `EXP-FT-VGG` (`vgg11_bn`, `partial_unfreeze`) | 76.00% | — | — | `128.8M` tham số |
| `EXP-FT-DENSENET` (`densenet121`, `partial_unfreeze`) | 81.00% | — | — | Thắng P04 (`6.96M` tham số) |
| **`HP-BS-32` (`densenet121`, `batch_size=32`)** | **85.33%** | **81.80%** | **81.90%** | **Tốt nhất (+15.60% so với Baseline TL)** |

---

## 9. Limitations

- Trên máy chỉ có CPU (`torch 2.16.0+cpu`), cấu hình mặc định chạy trên tập con phân tầng thật của CIFAR-10 để hoàn tất 7 lần huấn luyện trong ~3 phút. Để chạy đủ `40.000 / 10.000 / 10.000 × 8 epochs`, chạy trên GPU CUDA hoặc đặt `DL_LAB2_FULL_CPU=1`.

---

## 10. Future improvements

- Bổ sung `CosineAnnealingLR` và tăng cường dữ liệu (RandomCrop, ColorJitter) khi chạy full epochs trên GPU.
- So sánh thêm với kiến trúc nhẹ hiện đại (`MobileNetV3`, `ConvNeXt-Tiny`).

---

## 11. Troubleshooting

- Lỗi `TclError` khi chạy `pytest` trên Windows → các file test vẽ hình đã tự đặt `matplotlib.use("Agg")`.
- Không thấy biểu đồ trên TensorBoard → đảm bảo trỏ `--logdir` vào đúng `src/lab/lab_2/output/<run_id>/tensorboard`.
