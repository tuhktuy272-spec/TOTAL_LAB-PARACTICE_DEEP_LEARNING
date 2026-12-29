# 🔍 Code Base Audit · Lab 1

![Lab 1](https://img.shields.io/badge/Deep%20Learning-Lab%201-16324F?style=for-the-badge)![code audit](https://img.shields.io/badge/type-code%20audit-B60205?style=for-the-badge)![cells](https://img.shields.io/badge/cells-12%20code%20%C2%B7%209%20markdown-6E40C9?style=for-the-badge)![modules](https://img.shields.io/badge/modules-10%20%C2%B7%201119%20d%C3%B2ng-1F6FEB?style=for-the-badge)![pytest](https://img.shields.io/badge/tests-83%20passed-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)

**Đối chiếu notebook ↔ mã nguồn: mỗi cell output của** [`notebook_lab1.ipynb`](../../../../../src/lab/lab_1/notebook/notebook_lab1.ipynb) **do file** `.py` **nào sinh ra và nó làm gì**

---

## 📌 Phạm vi & phương pháp

| Hạng mục            | Nội dung                                                                                                                                              |
| ------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| Đối tượng audit     | [`src/lab/lab_1`](../../../../../src/lab/lab_1) (config · src · notebook · \_\_tests\_\_)                                                             |
| Notebook nguồn      | [`src/lab/lab_1/notebook/notebook_lab1.ipynb`](../../../../../src/lab/lab_1/notebook/notebook_lab1.ipynb) — 21 cell: 9 Markdown + 12 Code (C01–C12)   |
| Trạng thái thực thi | Chạy sạch kernel `dl-lab1` với FashionMNIST thật, `execution_count` 1 → 12 liên tục, **0 cell lỗi**                                                   |
| Cách quy chiếu      | Mỗi cell output được gắn neo `#cell-Cxx`; ánh xạ sang hàm trong file `.py` tương ứng                                                                  |
| Kết quả kiểm thử    | `83 tests collected` khi chạy `pytest lab_1` từ thư mục `src/lab`                                                                                     |

---

## 1. Bản đồ cell code → output

Ký hiệu output: `image` = hình ảnh/plot, `html` = bảng HTML có style, `exec` = thứ tự thực thi.

| Cell  | exec | Output       | Dòng đầu của cell                                                               | Neo            |
| ----- | ---- | ------------ | ------------------------------------------------------------------------------- | -------------- |
| `C01` | 1    | html         | `import os` · khởi tạo môi trường, seed, mở `run_dir` & `manifest.json`         | [↗](#cell-C01) |
| `C02` | 2    | html ×2      | `from torch.utils.data import TensorDataset` · tải FashionMNIST & chia 48k/12k  | [↗](#cell-C02) |
| `C03` | 3    | image        | `sample_imgs = []` · lưới 2×5 ảnh mẫu đại diện 10 lớp (`plot_sample_grid`)      | [↗](#cell-C03) |
| `C04` | 4    | html ×2      | `trainer.seed_everything(cfg.SEED)` · dựng `FashionMLP` (235.146 tham số)       | [↗](#cell-C04) |
| `C05` | 5    | html · image | `from dataclasses import replace` · huấn luyện Baseline `EXP-00` (15 epoch)     | [↗](#cell-C05) |
| `C06` | 6    | html         | `base_w_path = ...` · lưu & tải lại checkpoint (`weights_only=True`, parity=0)  | [↗](#cell-C06) |
| `C07` | 7    | html · image | `EXP_SUITE = experiments.run_experiment_suite(...)` · so sánh `EXP-00..EXP-04`  | [↗](#cell-C07) |
| `C08` | 8    | html ×2      | `base_preds = metrics.predict_loader(...)` · đánh giá cuối trên 10.000 ảnh Test | [↗](#cell-C08) |
| `C09` | 9    | image        | `fig_cm = figures.plot_confusion_matrix(...)` · ma trận nhầm lẫn 10×10          | [↗](#cell-C09) |
| `C10` | 10   | image ×2     | `correct_samples, error_samples = ...` · lưới mẫu dự đoán đúng & sai tiêu biểu  | [↗](#cell-C10) |
| `C11` | 11   | html         | `export.write_csv(...)` · xuất 4 CSV + 6 PNG & kiểm chứng đọc lại bằng Pillow   | [↗](#cell-C11) |
| `C12` | 12   | html         | `DATA_AFTER = data.inventory_data_dir(DATA_DIR)` · đối chiếu SHA-256 & manifest | [↗](#cell-C12) |

---

## 2. Audit chi tiết từng cell

<a id="cell-C01"></a>
### 🔧 C01 · Khởi tạo môi trường, import & mở lượt chạy

| Thuộc tính         | Giá trị                                                                                                                               |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------- |
| File .py liên quan | [`config/paths.py`](../../../../../src/lab/lab_1/config/paths.py), [`config/settings.py`](../../../../../src/lab/lab_1/config/settings.py), [`src/trainer.py`](../../../../../src/lab/lab_1/src/trainer.py), [`src/export.py`](../../../../../src/lab/lab_1/src/export.py), [`src/data.py`](../../../../../src/lab/lab_1/src/data.py) |
| Hàm / API chính    | `paths.data_root()`, `paths.output_root()`, `trainer.resolve_device()`, `trainer.seed_everything()`, `export.create_run_dir()`, `export.write_manifest()` |
| Output             | html: bảng môi trường Python, PyTorch/torchvision, thiết bị, đường dẫn dữ liệu và `run_id`                                            |
| Làm gì (ngắn)      | Định vị gốc repo, nạp package `lab_1`, chụp SHA-256 nguồn trước chạy và mở thư mục `output/<run_id>/`.                                |
| Ghi chú audit      | Kiểm chứng bởi [`test_config.py`](../../../../../src/lab/lab_1/config/__tests__/test_config.py) (10 test); chặn ghi vào `.data/` và `src/`. |

<a id="cell-C02"></a>
### 📦 C02 · Tải FashionMNIST, chia phân tầng & kiểm tra Tensor

| Thuộc tính         | Giá trị                                                                                                                             |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------------------- |
| File .py liên quan | [`src/data.py`](../../../../../src/lab/lab_1/src/data.py), [`src/html_visualize/tables.py`](../../../../../src/lab/lab_1/src/html_visualize/tables.py) |
| Hàm / API chính    | `data.build_dataloaders()`, `data.build_dataloaders_from_datasets()`                                                                |
| Output             | html ×2: bảng phân bố 10 lớp (`Train/Val/Test`) và bảng kiểm tra shape `[64, 1, 28, 28]`, `float32`, dải `[-1, 1]`, `Train ∩ Val = ∅` |
| Làm gì (ngắn)      | Tải FashionMNIST, tách phân tầng 48.000/12.000/10.000 và xác minh bất biến tensor đầu vào.                                          |
| Ghi chú audit      | Kiểm chứng bởi [`test_data.py`](../../../../../src/lab/lab_1/src/__tests__/test_data.py) (16 test).                                 |

<a id="cell-C03"></a>
### 🖼️ C03 · Lưới 10 ảnh mẫu FashionMNIST

| Thuộc tính         | Giá trị                                                                                                                             |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------------------- |
| File .py liên quan | [`src/figures.py`](../../../../../src/lab/lab_1/src/figures.py)                                                                     |
| Hàm / API chính    | `figures.plot_sample_grid()`, `figures.denormalize_image()`                                                                         |
| Output             | image: lưới 2×5 ảnh mẫu đại diện đúng 10 lớp theo thứ tự `0..9` (lưu `figures/sample_grid.png`)                                     |
| Làm gì (ngắn)      | Giải chuẩn hóa ngược `img * 0.5 + 0.5` về `[0, 1]` và ghép lưới 10 nhãn mẫu.                                                        |
| Ghi chú audit      | Kiểm chứng bởi [`test_visuals.py`](../../../../../src/lab/lab_1/src/__tests__/test_visuals.py) (5 test).                            |

<a id="cell-C04"></a>
### 🧱 C04 · Dựng `FashionMLP` Baseline & kiểm tra khởi tạo (Epoch 0)

| Thuộc tính         | Giá trị                                                                                                                             |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------------------- |
| File .py liên quan | [`src/models.py`](../../../../../src/lab/lab_1/src/models.py), [`src/trainer.py`](../../../../../src/lab/lab_1/src/trainer.py), [`src/html_visualize/tables.py`](../../../../../src/lab/lab_1/src/html_visualize/tables.py) |
| Hàm / API chính    | `models.FashionMLP`, `models.init_weights()`, `models.count_parameters()`, `models.model_layer_summary()`, `trainer.evaluate_loss_acc()` |
| Output             | html ×2: bảng chi tiết 3 tầng Linear (`235.146` tham số) và kiểm tra logits `[B, 10]`, tổng Softmax sai số `< 1e-5`, loss/acc epoch 0 |
| Làm gì (ngắn)      | Khởi tạo mô hình baseline, kiểm tra shape đầu ra và xác nhận loss/acc ban đầu trước khi huấn luyện.                                 |
| Ghi chú audit      | Kiểm chứng bởi [`test_models.py`](../../../../../src/lab/lab_1/src/__tests__/test_models.py) (19 test).                             |

<a id="cell-C05"></a>
### 🏋️ C05 · Huấn luyện Baseline (`EXP-00`, 15 epoch)

| Thuộc tính         | Giá trị                                                                                                                             |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------------------- |
| File .py liên quan | [`src/models.py`](../../../../../src/lab/lab_1/src/models.py), [`src/trainer.py`](../../../../../src/lab/lab_1/src/trainer.py), [`src/figures.py`](../../../../../src/lab/lab_1/src/figures.py) |
| Hàm / API chính    | `trainer.train_model()`, `figures.plot_baseline_curves()`                                                                           |
| Output             | html: bảng lịch sử 15 epoch (`train_loss`, `train_acc`, `val_loss`, `val_acc`, `elapsed_sec`) · image: `figures/baseline_curves.png` |
| Làm gì (ngắn)      | Huấn luyện cấu hình nền 15 epoch và lưu lại trạng thái tốt nhất theo tập `val`.                                                     |
| Ghi chú audit      | Đạt `Val Acc = 89.32%`, `Val Loss = 0.3090` tại epoch 9.                                                                            |

<a id="cell-C06"></a>
### 💾 C06 · Lưu và tải lại Checkpoint (`weights_only=True`)

| Thuộc tính         | Giá trị                                                                                                                             |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------------------- |
| File .py liên quan | [`src/trainer.py`](../../../../../src/lab/lab_1/src/trainer.py), [`src/export.py`](../../../../../src/lab/lab_1/src/export.py)      |
| Hàm / API chính    | `trainer.save_checkpoint()`, `trainer.load_checkpoint()`, `trainer.verify_checkpoint_parity()`                                      |
| Output             | html: bảng kiểm chứng nạp lại `best_baseline.pt` + `.meta.json`                                                                     |
| Làm gì (ngắn)      | Lưu riêng trọng số và metadata rồi nạp lại an toàn với `weights_only=True` để so khớp logits.                                       |
| Ghi chú audit      | Đạt `PASS` với `max_abs_diff = 0.0` (kiểm chứng bởi [`test_trainer.py`](../../../../../src/lab/lab_1/src/__tests__/test_trainer.py), 11 test). |

<a id="cell-C07"></a>
### 🧪 C07 · So sánh 5 cấu hình (`EXP-00` → `EXP-04`)

| Thuộc tính         | Giá trị                                                                                                                             |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------------------- |
| File .py liên quan | [`src/experiments.py`](../../../../../src/lab/lab_1/src/experiments.py), [`src/trainer.py`](../../../../../src/lab/lab_1/src/trainer.py), [`src/figures.py`](../../../../../src/lab/lab_1/src/figures.py) |
| Hàm / API chính    | `experiments.run_experiment_suite()`, `figures.plot_experiments_curves()`                                                           |
| Output             | html: bảng so sánh 5 cấu hình trên cùng `train`/`val` · image: đồ thị `figures/experiments_curves.png`                              |
| Làm gì (ngắn)      | Chạy tuần tự 5 cấu hình thử nghiệm trên cùng phân hoạch `train`/`val` và chọn mô hình tốt nhất theo `val`.                          |
| Ghi chú audit      | Chọn `EXP-04 (SGD lr=1e-2, m=0.9)` với `Val Acc = 89.86%`, `Val Loss = 0.3016`; tuyệt đối không chạm `test_loader`.                 |

<a id="cell-C08"></a>
### 📊 C08 · Đánh giá cuối trên 10.000 ảnh Test

| Thuộc tính         | Giá trị                                                                                                                             |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------------------- |
| File .py liên quan | [`src/metrics.py`](../../../../../src/lab/lab_1/src/metrics.py), [`src/html_visualize/tables.py`](../../../../../src/lab/lab_1/src/html_visualize/tables.py) |
| Hàm / API chính    | `metrics.predict_loader()`, `metrics.compute_classification_metrics()`                                                              |
| Output             | html ×2: bảng tổng hợp `EXP-00` (`88.44%`) vs `EXP-04` (`88.51%`) và bảng Precision/Recall/F1 của 10 lớp                            |
| Làm gì (ngắn)      | Đánh giá duy nhất một lần trên tập `test` sau khi đã chốt mô hình thắng theo tập `val`.                                             |
| Ghi chú audit      | Kiểm chứng bởi [`test_metrics.py`](../../../../../src/lab/lab_1/src/__tests__/test_metrics.py) (8 test).                            |

<a id="cell-C09"></a>
### 🟦 C09 · Ma trận nhầm lẫn 10×10

| Thuộc tính         | Giá trị                                                                                                                             |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------------------- |
| File .py liên quan | [`src/figures.py`](../../../../../src/lab/lab_1/src/figures.py)                                                                     |
| Hàm / API chính    | `figures.plot_confusion_matrix()`                                                                                                   |
| Output             | image: heatmap 10×10 ghi rõ trục `Actual Label (Row)` và `Predicted Label (Col)` (lưu `figures/confusion_matrix.png`)               |
| Làm gì (ngắn)      | Trực quan hóa phân bố dự đoán đúng/nhầm giữa 10 lớp quần áo FashionMNIST.                                                           |
| Ghi chú audit      | Hướng trục được khóa bằng unit test `test_confusion_matrix_orientation_true_row_pred_col`.                                          |

<a id="cell-C10"></a>
### 🔎 C10 · Lưới ảnh dự đoán đúng & sai tiêu biểu

| Thuộc tính         | Giá trị                                                                                                                             |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------------------- |
| File .py liên quan | [`src/metrics.py`](../../../../../src/lab/lab_1/src/metrics.py), [`src/figures.py`](../../../../../src/lab/lab_1/src/figures.py)    |
| Hàm / API chính    | `metrics.select_prediction_samples()`, `figures.plot_prediction_grid()`                                                             |
| Output             | image ×2: lưới 10 ảnh dự đoán đúng (`figures/correct_predictions.png`) và lưới 12 ảnh sai độ tự tin cao (`figures/error_predictions.png`) |
| Làm gì (ngắn)      | Trích xuất và hiển thị các mẫu đúng/sai tiêu biểu để phân tích lỗi phân loại.                                                       |
| Ghi chú audit      | Chỉ ra nhóm lớp áo dễ nhầm nhất (`Shirt`, `T-shirt/top`, `Pullover`, `Coat`).                                                       |

<a id="cell-C11"></a>
### 📤 C11 · Xuất toàn bộ CSV & PNG kèm kiểm chứng đọc lại

| Thuộc tính         | Giá trị                                                                                                                             |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------------------- |
| File .py liên quan | [`src/export.py`](../../../../../src/lab/lab_1/src/export.py), [`src/html_visualize/tables.py`](../../../../../src/lab/lab_1/src/html_visualize/tables.py) |
| Hàm / API chính    | `export.write_csv()`, `export.save_figure()`                                                                                        |
| Output             | html: bảng kiểm chứng kích thước đọc lại bằng Pillow cho 6 tệp PNG                                                                  |
| Làm gì (ngắn)      | Ghi 4 tệp CSV và 6 tệp PNG vào `output/<run_id>/`, đồng thời đọc lại xác minh kích thước ảnh.                                       |
| Ghi chú audit      | Không ghi đè tệp đã tồn tại; chặn `NaN`/`Inf` (kiểm chứng bởi [`test_export.py`](../../../../../src/lab/lab_1/src/__tests__/test_export.py), 9 test). |

<a id="cell-C12"></a>
### ✅ C12 · Đối chiếu SHA-256 dữ liệu nguồn & chốt `manifest.json`

| Thuộc tính         | Giá trị                                                                                                                             |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------------------- |
| File .py liên quan | [`src/data.py`](../../../../../src/lab/lab_1/src/data.py), [`src/export.py`](../../../../../src/lab/lab_1/src/export.py), [`src/html_visualize/tables.py`](../../../../../src/lab/lab_1/src/html_visualize/tables.py) |
| Hàm / API chính    | `data.inventory_data_dir()`, `export.write_manifest()`                                                                              |
| Output             | html: bảng tổng kết trạng thái nghiệm thu (`PASS`)                                                                                  |
| Làm gì (ngắn)      | So khớp SHA-256 8 tệp FashionMNIST trước/sau chạy và chốt nguyên tử `manifest.json` = `COMPLETED`.                                  |
| Ghi chú audit      | Khẳng định `DATA_BEFORE == DATA_AFTER` trước khi đóng phiên chạy.                                                                   |

---

## 3. Audit module mã nguồn

| File | Dòng | Public API | Trách nhiệm | Cell dùng | Test |
| --- | ---: | --- | --- | --- | --- |
| [`config/paths.py`](../../../../../src/lab/lab_1/config/paths.py) | 28 | `data_root`, `output_root`, `LAB_DIR`, `ROOT`, `DATA_DIR`, `NOTEBOOK_FILE` | Điểm duy nhất khai báo đường dẫn & env | C01, C11, C12 | [`test_config.py`](../../../../../src/lab/lab_1/config/__tests__/test_config.py) |
| [`config/settings.py`](../../../../../src/lab/lab_1/config/settings.py) | 102 | `ExperimentSpec`, `CLASS_NAMES`, `BASELINE_SPEC`, `EXPERIMENT_SPECS`, `SEED` | Hằng số canonical & 5 cấu hình thử nghiệm | C01–C12 | [`test_config.py`](../../../../../src/lab/lab_1/config/__tests__/test_config.py) |
| [`src/data.py`](../../../../../src/lab/lab_1/src/data.py) | 198 | `DataBundle`, `build_transforms`, `split_train_val`, `sha256_file`, `inventory_data_dir`, `build_dataloaders_from_datasets`, `build_dataloaders` | Tải FashionMNIST, chia phân tầng & SHA-256 | C01, C02, C12 | [`test_data.py`](../../../../../src/lab/lab_1/src/__tests__/test_data.py) |
| [`src/models.py`](../../../../../src/lab/lab_1/src/models.py) | 102 | `build_activation`, `FashionMLP`, `init_weights`, `count_parameters`, `model_layer_summary` | Định nghĩa MLP, khởi tạo trọng số & đếm tham số | C04, C05, C07 | [`test_models.py`](../../../../../src/lab/lab_1/src/__tests__/test_models.py) |
| [`src/trainer.py`](../../../../../src/lab/lab_1/src/trainer.py) | 233 | `TrainResult`, `seed_everything`, `resolve_device`, `build_optimizer`, `train_one_epoch`, `evaluate_loss_acc`, `train_model`, `save_checkpoint`, `load_checkpoint`, `verify_checkpoint_parity` | Vòng lặp huấn luyện & checkpoint an toàn | C01, C04–C07 | [`test_trainer.py`](../../../../../src/lab/lab_1/src/__tests__/test_trainer.py) |
| [`src/metrics.py`](../../../../../src/lab/lab_1/src/metrics.py) | 111 | `predict_loader`, `compute_classification_metrics`, `select_prediction_samples` | Suy luận, tính chỉ số & trích mẫu đúng/sai | C08, C10 | [`test_metrics.py`](../../../../../src/lab/lab_1/src/__tests__/test_metrics.py) |
| [`src/experiments.py`](../../../../../src/lab/lab_1/src/experiments.py) | 58 | `run_experiment_suite` | Điều phối 5 cấu hình `EXP-00..EXP-04` | C07 | [`test_experiments.py`](../../../../../src/lab/lab_1/src/__tests__/test_experiments.py) |
| [`src/figures.py`](../../../../../src/lab/lab_1/src/figures.py) | 133 | `denormalize_image`, `plot_sample_grid`, `plot_baseline_curves`, `plot_experiments_curves`, `plot_confusion_matrix`, `plot_prediction_grid` | Trực quan Matplotlib | C03, C05, C07, C09, C10 | [`test_visuals.py`](../../../../../src/lab/lab_1/src/__tests__/test_visuals.py) |
| [`src/html_visualize/tables.py`](../../../../../src/lab/lab_1/src/html_visualize/tables.py) | 43 | `load_theme_css`, `render_table` | Dựng bảng HTML có theme `.lab1-table` | C01–C12 | [`test_visuals.py`](../../../../../src/lab/lab_1/src/__tests__/test_visuals.py) |
| [`src/export.py`](../../../../../src/lab/lab_1/src/export.py) | 111 | `generate_run_id`, `create_run_dir`, `resolve_run_path`, `write_manifest`, `write_csv`, `save_figure` | Vòng đời run, xuất tệp & xác minh | C01, C06, C11, C12 | [`test_export.py`](../../../../../src/lab/lab_1/src/__tests__/test_export.py) |

**Tổng:** 10 module Python · 1,119 dòng (chưa kể [`theme.css`](../../../../../src/lab/lab_1/src/html_visualize/theme.css) và các `__init__.py` rỗng). Mọi module đều "import không side effect", 0 comment, 0 docstring, 0 icon.

---

## 4. Audit kiểm thử

| Tệp test | Số test collected | Tầng được kiểm | Phạm vi chính |
| --- | ---: | --- | --- |
| [`config/__tests__/test_config.py`](../../../../../src/lab/lab_1/config/__tests__/test_config.py) | 10 | config | Độc lập cwd, override env tuyệt đối, chặn tương đối, 5 cấu hình |
| [`src/__tests__/test_data.py`](../../../../../src/lab/lab_1/src/__tests__/test_data.py) | 16 | data | Transform, chia phân tầng 48k/12k/10k không giao nhau, SHA-256 |
| [`src/__tests__/test_models.py`](../../../../../src/lab/lab_1/src/__tests__/test_models.py) | 19 | models | Shape logits, khởi tạo He/Xavier, đếm tham số, lỗi đầu vào |
| [`src/__tests__/test_trainer.py`](../../../../../src/lab/lab_1/src/__tests__/test_trainer.py) | 11 | trainer | Seed tất định, 1 epoch, lưu/nạp `weights_only=True`, parity = 0.0 |
| [`src/__tests__/test_export.py`](../../../../../src/lab/lab_1/src/__tests__/test_export.py) | 9 | export | Run dir duy nhất, chặn traversal/NaN/Inf, chống ghi đè, lưu PNG/CSV |
| [`src/__tests__/test_metrics.py`](../../../../../src/lab/lab_1/src/__tests__/test_metrics.py) | 8 | metrics | Accuracy/Precision/Recall/F1, hướng trục ma trận nhầm lẫn, chọn mẫu |
| [`src/__tests__/test_visuals.py`](../../../../../src/lab/lab_1/src/__tests__/test_visuals.py) | 5 | figures · tables | Escape HTML, CSS `.lab1-table`, dựng figure Matplotlib |
| [`src/__tests__/test_experiments.py`](../../../../../src/lab/lab_1/src/__tests__/test_experiments.py) | 1 | experiments | Chạy suite nhiều cấu hình và chọn mô hình tốt nhất theo `val` |
| [`notebook/__tests__/test_notebook.py`](../../../../../src/lab/lab_1/notebook/__tests__/test_notebook.py) | 2 | notebook | `nbformat` v4, AST + `tokenize` 0 comment/docstring/icon, CSS scope |
| [`notebook/__tests__/test_run_notebook.py`](../../../../../src/lab/lab_1/notebook/__tests__/test_run_notebook.py) | 1 | notebook | Chạy sạch kernel `dl-lab1` bằng `nbclient` |
| [`__tests__/test_lab1_flow.py`](../../../../../src/lab/lab_1/__tests__/test_lab1_flow.py) | 1 | end-to-end | Pipeline đầu-cuối, duy nhất `run_id`, không ghi ngoài `tmp_path` |

**Tổng:** `83 tests collected` · **83 passed · 0 failed · 0 skipped**. Chạy: `cd src/lab && pytest lab_1`.

---

## 5. Audit artifact sinh ra

| Nhóm tệp | Gốc tên | Sinh bởi | Ghi chú |
| --- | --- | --- | --- |
| Manifest phiên chạy | `manifest.json` | C01, C12 | Trạng thái `COMPLETED` & snapshot 8 tệp nguồn |
| Checkpoint mô hình | `checkpoints/best_baseline.{pt,meta.json}`, `checkpoints/best_selected.{pt,meta.json}` | C06, C07 | Tách `state_dict` để nạp an toàn `weights_only=True` |
| Bảng CSV thực nghiệm | `history_baseline.csv`, `experiments.csv`, `test_summary.csv`, `class_metrics.csv` | C11 | 4 bảng số liệu huấn luyện & đánh giá |
| Biểu đồ PNG | `figures/sample_grid.png`, `baseline_curves.png`, `experiments_curves.png`, `confusion_matrix.png`, `correct_predictions.png`, `error_predictions.png` | C03–C11 | 6 hình Matplotlib đã kiểm chứng đọc lại bằng Pillow |

**Đo thực tế:** `src/lab/lab_1/output/` giữ 1 thư mục chạy (`20261229T022616900439Z_6bc834`), gồm **15 tệp** (đã `.gitignore`, không lẫn vào source).

![PASS](https://img.shields.io/badge/verdict-PASS-2EA44F?style=for-the-badge)![coverage](https://img.shields.io/badge/coverage-notebook%20%E2%86%94%20modules-brightgreen?style=for-the-badge)

*Audit sinh ngày 2026-12-29 · phạm vi* [`src/lab/lab_1`](../../../../../src/lab/lab_1) *· không sửa mã nguồn, chỉ đọc.*
