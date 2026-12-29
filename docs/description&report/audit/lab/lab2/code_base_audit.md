# Code Base Audit · Deep Learning Lab 2

- **Audit Date**: 2026-12-29
- **Scope**: `src/lab/lab_2/` (11 source/CSS files · 10 test files · 9 READMEs · 1 notebook · 6 figures · 4 CSVs)
- **Related Architecture**: [architecture_lab2.md](../../architecture/adr/lab/lab2/architecture_lab2.md) (11 sections) · [lab2_report.html](../../report/lab/lab2/lab2_report.html) · [Agent Logs](../../../save_log_agents/lab/lab2/README.md)
- **Pytest Verification**: `28 passed, 0 failed, 0 skipped` (`40.83s`, 4 tiers)
- **Real Run Verification**: `20261229T040639333715Z_a78b7c` (`COMPLETED`, `12/12` code cells, `0` errors, `12` inline PNGs, `11` HTML tables, `7` TensorBoard event files)

---

## 01. Module Inventory & Compliance

| File | Vai trò | Hygiene (0 comment / 0 docstring / 0 icon) | Trạng thái |
| --- | --- | --- | --- |
| [config/paths.py](../../../../../src/lab/lab_2/config/paths.py) | Giải đường dẫn & env overrides | PASS | Verified |
| [config/settings.py](../../../../../src/lab/lab_2/config/settings.py) | Hằng số, `ExperimentSpec`, `HParamDelta` | PASS | Verified |
| [src/data.py](../../../../../src/lab/lab_2/src/data.py) | Tải CIFAR-10, `StratifiedShuffleSplit`, SHA-256 inventory | PASS | Verified |
| [src/models.py](../../../../../src/lab/lab_2/src/models.py) | Factory `ResNet-18` / `VGG-11-BN` / `DenseNet-121` & `set_frozen_bn_eval` | PASS | Verified |
| [src/metrics.py](../../../../../src/lab/lab_2/src/metrics.py) | Inference, Accuracy/Precision/Recall/F1, CM 10×10, mẫu đúng/sai | PASS | Verified |
| [src/trainer.py](../../../../../src/lab/lab_2/src/trainer.py) | Train/Val, `SummaryWriter` 4 loại log, checkpoint `weights_only=True` | PASS | Verified |
| [src/experiments.py](../../../../../src/lab/lab_2/src/experiments.py) | Điều phối P04 (4 cấu hình) & P05 (3 biến thể siêu tham số) | PASS | Verified |
| [src/figures.py](../../../../../src/lab/lab_2/src/figures.py) | 5 hàm vẽ Matplotlib (không ép `Agg`) | PASS | Verified |
| [src/html_visualize/tables.py](../../../../../src/lab/lab_2/src/html_visualize/tables.py) | Render bảng HTML escape an toàn (`.lab2-table`) | PASS | Verified |
| [src/html_visualize/theme.css](../../../../../src/lab/lab_2/src/html_visualize/theme.css) | CSS phạm vi `.lab2-table` (4 badge trạng thái) | PASS | Verified |
| [src/export.py](../../../../../src/lab/lab_2/src/export.py) | Quản lý `output/<run_id>/`, manifest nguyên tử, CSV/PNG verify | PASS | Verified |

---

## 02. Four-Tier Test Coverage

| Tầng | Tệp kiểm thử | Số test | Kết quả |
| --- | --- | ---: | --- |
| Tier 1 (`config`) | [test_config.py](../../../../../src/lab/lab_2/config/__tests__/test_config.py) | 4 | PASS |
| Tier 2 (`src`) | [test_data.py](../../../../../src/lab/lab_2/src/__tests__/test_data.py), [test_models.py](../../../../../src/lab/lab_2/src/__tests__/test_models.py), [test_metrics.py](../../../../../src/lab/lab_2/src/__tests__/test_metrics.py), [test_trainer.py](../../../../../src/lab/lab_2/src/__tests__/test_trainer.py), [test_experiments.py](../../../../../src/lab/lab_2/src/__tests__/test_experiments.py), [test_export.py](../../../../../src/lab/lab_2/src/__tests__/test_export.py), [test_visuals.py](../../../../../src/lab/lab_2/src/__tests__/test_visuals.py) | 20 | PASS |
| Tier 3 (`notebook`) | [test_notebook.py](../../../../../src/lab/lab_2/notebook/__tests__/test_notebook.py), [test_run_notebook.py](../../../../../src/lab/lab_2/notebook/__tests__/test_run_notebook.py) | 3 | PASS |
| Tier 4 (Integration) | [test_lab2_flow.py](../../../../../src/lab/lab_2/__tests__/test_lab2_flow.py) | 1 | PASS |
| **Tổng** | **10 tệp** | **28** | **28/28 PASS** |

---

## 03. Notebook Cell Audit (`notebook_lab2.ipynb`)

| Cell | Pha | Nội dung chính | Output xác minh |
| --- | --- | --- | --- |
| `C01` | P00–P01 | Kiểm tra môi trường, TensorBoard, mở `run_dir`, ghi manifest `RUNNING` | Stream + 1 bảng HTML |
| `C02` | P02 | Nạp CIFAR-10, kiểm chứng `Train ∩ Val = ∅`, phân bố 10 lớp | Stream + 1 bảng HTML |
| `C03` | P02 | Lưới 2×5 ảnh mẫu 10 lớp CIFAR-10 đúng màu | Inline PNG |
| `C04` | P03 | Khảo sát `ResNet-18`, `VGG-11-BN`, `DenseNet-121` (`freeze` vs `partial_unfreeze`) | 1 bảng HTML |
| `C05` | P04 | Chạy 4 cấu hình TL/FT kèm TensorBoard + vẽ đường cong `Val Loss/Acc` | Stream + 1 bảng HTML + Inline PNG |
| `C06` | P05 | Chạy 3 biến thể siêu tham số (`HP-LR-HIGH`, `HP-BS-32`, `HP-REG`) | Stream + 1 bảng HTML + Inline PNG |
| `C07` | P05 | Kiểm chứng 7 tệp `events.out.tfevents.*` trong `tensorboard/` | 1 bảng HTML |
| `C08` | P06 | Lưu/tải checkpoint (`weights_only=True`), parity `max_abs_diff = 0.0` | 1 bảng HTML |
| `C09` | P06 | Đánh giá Test Baseline TL (`66.20%`) vs Best FT (`81.80%`) + 10 lớp | 2 bảng HTML |
| `C10` | P06 | Ma trận nhầm lẫn 10×10 + lưới dự đoán đúng/sai | 3 Inline PNGs |
| `C11` | P07 | Xuất 4 CSV + 6 PNG và xác minh đọc lại | 1 bảng HTML |
| `C12` | P07 | Đối chiếu SHA-256 nguồn trước/sau (`intact=True`), chốt `COMPLETED` | 1 bảng HTML |

---

## 04. Security, Hygiene & Reproducibility Checklist

- **0 comment / 0 docstring / 0 icon:** Đã xác minh tự động bằng `ast` + `tokenize` trong `test_notebook.py` trên toàn bộ `.py`, `.css` và 12 code cells.
- **No hardcoded user paths:** Tất cả đường dẫn giải động từ `Path(__file__)` hoặc env override tuyệt đối.
- **Safe deserialization:** Toàn bộ nạp trọng số dùng `torch.load(..., weights_only=True)`.
- **Git hygiene:** `git check-ignore -v src/lab/lab_2/output/probe.png` xác nhận `.gitignore:59:output/` chặn commit artifact đầu ra.

---

## 05. Known Limitations & Notes

- Trên máy không có GPU (`torch 2.16.0+cpu`), chế độ mặc định `CPU_STRATIFIED_PRETRAINED` dùng tập phân tầng thật CIFAR-10 (`800 train / 300 val / 500 test`, `128×128`, `2 epochs`) để hoàn thành cả 7 lượt huấn luyện trong ~3 phút. Để chạy đủ `40.000 / 10.000 / 10.000 × 8 epochs`, chạy trên máy có CUDA hoặc đặt biến môi trường `DL_LAB2_FULL_CPU=1`.
