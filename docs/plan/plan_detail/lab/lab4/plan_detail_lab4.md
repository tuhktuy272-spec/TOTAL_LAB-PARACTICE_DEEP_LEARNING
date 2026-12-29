# Lab 4 · Kế hoạch triển khai chi tiết CNNs Phân loại ảnh và Phát hiện vật thể (Object Detection)

**DEEP_LEARNING · Plan Detail · V1.0 · 28/12/2026**

**Mục tiêu.** Mở `src/lab/lab_4/notebook/notebook_lab4.ipynb`, chọn kernel `dl-lab4` và chạy từ đầu đến cuối để hoàn thành hai phần của Chương 5: (A) tự dựng và so sánh 4 kiến trúc CNN trên CIFAR-10; (B) cài đặt lõi toán Object Detection (`IoU`/`GIoU`/`DIoU`/`CIoU`, `Focal Loss`, `NMS`, `AP`/`mAP`) và so sánh **YOLOv8** với **Faster R-CNN**.

**Căn cứ.** Kế thừa P00–P07 của `plan_overview_lab4.md` V1.0 (Chương 5 Phần 1 & Phần 2). Đây là thiết kế đích; chỉ viết mã sau khi thống nhất kế hoạch.

[01. Phạm vi](#scope) · [02. Kiến trúc](#architecture) · [03. Danh mục tệp](#files) · [04. Cấu hình](#config) · [05. Môi trường & import](#setup) · [06. Hàm xử lý](#functions) · [07. Bảng HTML](#html) · [08. Notebook](#notebook) · [09. Đầu ra](#outputs) · [10. Kiểm thử](#tests) · [11. Thứ tự triển khai](#delivery) · [12. Tra cứu](#refs)

<a id="scope"></a>

## 01. Phạm vi và quyết định theo 5W1H

| Câu hỏi | Quyết định triển khai |
|---|---|
| **What · Làm gì?** | Xây dựng package `lab_4` gồm nhánh phân loại ảnh CNN tự dựng (4 kiến trúc trên CIFAR-10) và nhánh phát hiện vật thể (lõi toán học + so sánh YOLOv8n/s vs Faster R-CNN). |
| **Why · Vì sao chia như vậy?** | Tách riêng `cnn_models.py`, `detection_core.py` (100% hàm thuần toán học, dễ test giải tích) và `detectors.py` (bọc YOLO/Faster R-CNN) giúp kiểm thử toàn bộ lõi toán học độc lập với trọng số lớn. |
| **Who · Ai sử dụng?** | Sinh viên thực hành và đối chiếu hiệu năng/tốc độ; người chấm chạy lại notebook và bộ `pytest` 4 tầng. |
| **Where · Ở đâu?** | Mã nguồn tại `src/lab/lab_4/`, dữ liệu tại `.data/lab/lab4/`, đầu ra tại `src/lab/lab_4/output/<run_id>/`. |
| **When · Theo thứ tự nào?** | Triển khai tuần tự `IMP-00` → `IMP-09`. |
| **How · Gọi thế nào?** | Notebook import qua tiền tố `lab_4`, truyền cấu hình tường minh và hiển thị bằng Matplotlib + HTML. |

### Đường dẫn cần phân biệt

| Thành phần | Vị trí tính từ gốc repository | Quyền sử dụng trong Lab 4 |
|---|---|---|
| Dữ liệu gốc | `.data/lab/lab4/` | Gồm `cifar10/` và `detection/` (COCO128), chỉ đọc sau khi tải. |
| Mã nguồn Lab 4 | `src/lab/lab_4/` | Package tự chứa, import qua `lab_4`. |
| Notebook chính thức | `src/lab/lab_4/notebook/notebook_lab4.ipynb` | Một notebook duy nhất cho Lab 4. |
| Đầu ra chạy thử | `src/lab/lab_4/output/<run_id>/` | Tạo mới theo từng lần chạy, không commit. |

<a id="architecture"></a>

## 02. Kiến trúc và ranh giới công việc

### 2.1. Luồng dữ liệu của một lần chạy

```mermaid
flowchart TD
    A["config · Đường dẫn, cấu hình CNN & Detection"] --> B["data · CIFAR-10 & tập ảnh Detection"]
    B --> C["cnn_models · SimpleCNN, +BN, MiniResNet, DepthwiseSepCNN"]
    C --> D["trainer · Huấn luyện CNN & trích feature maps"]
    B --> E["detection_core · IoU/GIoU/DIoU/CIoU, Focal Loss, NMS, mAP"]
    B --> F["detectors · Adapter YOLOv8 & Faster R-CNN"]
    D --> G["experiments · So sánh 4 CNN + Benchmark 3 Detectors"]
    E --> G
    F --> G
    G --> H["figures & html_visualize · Feature maps, Focal, PR curve, Box overlays"]
    H --> I["export · Lưu manifest, CSV, PNG, checkpoints"]
```

### 2.2. Quyền phụ thuộc giữa các module

| Thành phần | Được phép import | Giới hạn trách nhiệm (bị cấm) |
|---|---|---|
| `notebook/` | `lab_4.config`, `lab_4.src.*`, `IPython.display` | Chỉ điều phối, hiển thị và nhận xét. Không viết công thức IoU/NMS hay vòng train. |
| `config/` | Thư viện chuẩn | Đọc `DL_LAB4_DATA_DIR`, `DL_LAB4_OUTPUT_DIR` lúc gọi. Không import `torch` hay `ultralytics`. |
| `src/data.py` | `torch`, `torchvision`, `PIL`, `numpy` | Tải CIFAR-10 và đọc cặp ảnh–nhãn khung bao sang tọa độ `[x1, y1, x2, y2]`. |
| `src/cnn_models.py` | `torch`, `torch.nn` | Định nghĩa 4 kiến trúc CNN tự dựng và trích feature maps tầng đầu. Không đọc file. |
| `src/detection_core.py` | `torch`, `numpy` | **100% hàm thuần**: `box_iou`, `giou_loss`, `diou_loss`, `ciou_loss`, `focal_loss`, `non_max_suppression`, `compute_map`. |
| `src/detectors.py` | `torch`, `torchvision.models.detection`, `ultralytics`, `time` | Bọc YOLOv8 và Faster R-CNN về chung hợp đồng đầu ra `DetectionResult(boxes, scores, class_names, latency_ms)`. |
| `src/trainer.py` | `torch`, `src/metrics.py` | Huấn luyện CNN Phần A, lưu/tải checkpoint. |
| `src/metrics.py` | `numpy`, `sklearn.metrics`, `src/detection_core.py` | Tính Accuracy, F1, Confusion Matrix cho Phần A và tổng hợp `AP@0.5`/`mAP` cho Phần B. |
| `src/experiments.py` | `src/data.py`, `src/cnn_models.py`, `src/trainer.py`, `src/detectors.py`, `src/metrics.py` | Điều phối so sánh 4 CNN và benchmark 3 detector. Không vẽ hay ghi file. |
| `src/figures.py`, `src/html_visualize/` | `matplotlib`, `numpy`, `html` | Trả `Figure` hoặc chuỗi HTML (`.lab4-table`). Không tính lại metrics. |
| `src/export.py` | Thư viện chuẩn, `json`, `csv`, `torch` | Quản lý `output/<run_id>/`, chặn ghi vào `.data`/`src`, ghi và đọc kiểm chứng. |

**Quy tắc trình bày bắt buộc.** 0 comment, 0 docstring giải thích, 0 icon/emoji trong toàn bộ mã `.py`, test, `.css` và code cell notebook. Không import chéo giữa các lab.

<a id="files"></a>

## 03. Cây thư mục đích và trách nhiệm từng tệp

```text
src/lab/lab_4/
├── README.md
├── __init__.py
├── __tests__/
│   └── test_lab4_flow.py
├── config/
│   ├── __init__.py
│   ├── paths.py
│   ├── settings.py
│   └── __tests__/
│       └── test_config.py
├── notebook/
│   ├── notebook_lab4.ipynb
│   └── __tests__/
│       ├── test_notebook.py
│       └── test_run_notebook.py
└── src/
    ├── __init__.py
    ├── data.py
    ├── cnn_models.py
    ├── detection_core.py
    ├── detectors.py
    ├── trainer.py
    ├── metrics.py
    ├── experiments.py
    ├── figures.py
    ├── export.py
    ├── html_visualize/
    │   ├── __init__.py
    │   ├── tables.py
    │   └── theme.css
    └── __tests__/
        ├── test_data.py
        ├── test_cnn_models.py
        ├── test_detection_core.py
        ├── test_detectors.py
        ├── test_trainer.py
        ├── test_metrics.py
        ├── test_experiments.py
        ├── test_export.py
        └── test_visuals.py
```

<a id="config"></a>

## 04. Cấu hình (`config/paths.py`, `config/settings.py`)

- `paths.py`: `repo_root()`, `data_root()` (`DL_LAB4_DATA_DIR`), `output_root()` (`DL_LAB4_OUTPUT_DIR`), yêu cầu đường dẫn tuyệt đối khi override.
- `settings.py`:
  - `CIFAR10_CLASSES`: tuple 10 lớp; `CNN_SPECS`: tuple 4 kiến trúc `CNN-00..CNN-03`.
  - `DETECTION_CONFIG`: `conf_thresh=0.25`, `nms_iou=0.45`, `warmup_runs=3`, `benchmark_repeats=5`, `max_eval_images=32` (CPU) hoặc `128` (GPU).
  - `DETECTOR_NAMES = ("yolov8n", "yolov8s", "fasterrcnn_resnet50_fpn_v2")`.

<a id="setup"></a>

## 05. Môi trường và cơ chế import

- Cố định seed bằng `seed_everything(seed)`.
- Với `ultralytics`, luôn truyền `verbose=False, save=False` để không tạo thư mục rác ngoài `output/<run_id>/`.

<a id="functions"></a>

## 06. Đặc tả hàm xử lý (`src/`)

| Module | Hàm / Lớp chính | Hợp đồng vào → ra |
|---|---|---|
| `src/cnn_models.py` | `build_cnn(spec_name, num_classes=10)` & `extract_first_layer_features(model, x)` | Nhận `[B, 3, 32, 32]`, trả logits `[B, 10]` và feature maps tầng đầu. |
| `src/detection_core.py` | `box_iou`, `giou_loss`, `diou_loss`, `ciou_loss`, `focal_loss`, `non_max_suppression`, `compute_map` | Các hàm thuần toán học kiểm chứng trực tiếp bằng giá trị giải tích. |
| `src/detectors.py` | `run_detector_benchmark(detector_name, images, cfg, device)` | Trả danh sách dự đoán đã chuẩn hóa tên lớp + `median_ms_per_image`. |
| `src/trainer.py` | `train_cnn(model, loaders, cfg, device, seed)` | Huấn luyện CNN Phần A và trả lịch sử + `best_state_dict`. |
| `src/experiments.py` | `run_cnn_comparison(...)` & `run_detection_benchmark(...)` | Điều phối thực nghiệm Phần A & B. |

<a id="html"></a>

## 07. Hình vẽ và bảng HTML (`src/figures.py`, `src/html_visualize/`)

- `plot_feature_maps`, `plot_cnn_comparison`, `plot_focal_loss_curves`, `plot_nms_before_after`, `plot_pr_curves`, `plot_detection_overlays`.
- `html_visualize/tables.py` + `theme.css` (`.lab4-table`) với 4 trạng thái `PASS`, `SKIP`, `FAIL`, `UNVERIFIED`.

<a id="notebook"></a>

## 08. Kịch bản từng cell của `notebook_lab4.ipynb`

| Pha | Cell | Thao tác | Bằng chứng cần hiện |
|---|---|---|---|
| P00–P01 | C01 | Kiểm tra môi trường `torch`, `torchvision`, `ultralytics`, device | Bảng môi trường |
| P02 | C02 | Tải CIFAR-10 và kiểm kê tập ảnh Detection | Bảng số lượng ảnh và số khung bao GT |
| P03 | C03 | Huấn luyện `SimpleCNN` trên CIFAR-10 + vẽ feature maps | Biểu đồ loss/acc + lưới feature maps |
| P04 | C04 | So sánh 4 kiến trúc CNN (`CNN-00..CNN-03`) và đánh giá Test CIFAR-10 | Bảng so sánh + ma trận nhầm lẫn 10×10 |
| P05 | C05 | Kiểm chứng `IoU`/`GIoU`/`DIoU`/`CIoU`, `Focal Loss` và `NMS` | Bảng 4 hàm box loss, đồ thị Focal Loss, hình trước/sau NMS |
| P06 | C06 | So sánh `YOLOv8n`, `YOLOv8s` và `Faster R-CNN` trên cùng tập ảnh | Bảng `AP@0.5`, `mAP`, `median ms/ảnh`, đường cong PR |
| P06 | C07 | Hiển thị lưới ảnh khung bao đối chiếu (GT vs YOLOv8 vs Faster R-CNN) | Lưới ảnh + nhận xét |
| P07 | C08 | Xuất PNG, CSV, checkpoint, chốt `manifest.json` | Danh mục đầu ra đã kiểm chứng |

<a id="outputs"></a>

## 09. Xuất tệp và quản lý đầu ra (`src/export.py`)

| Đích trong `src/lab/lab_4/output/<run_id>/` | Nội dung |
|---|---|
| `manifest.json` | Phiên bản gói, thiết bị, cấu hình Phần A & B, danh mục đầu ra |
| `cnn_comparison.csv` | So sánh 4 kiến trúc CNN (Accuracy, tham số, latency) |
| `detection_core_check.csv` | Giá trị `IoU`, `GIoU`, `DIoU`, `CIoU` trên các cặp hộp mẫu |
| `detector_benchmark.csv` | So sánh `YOLOv8n`, `YOLOv8s`, `Faster R-CNN` (`AP@0.5`, `mAP`, `median_ms`) |
| `checkpoints/` | `best_simple_cnn.pt`, `best_selected_cnn.pt` |
| `figures/` | PNG feature maps, Focal Loss, NMS, PR curve, Confusion Matrix, detection overlays |

<a id="tests"></a>

## 10. Kế hoạch kiểm thử 4 tầng

| Nhóm và tệp | Ca bắt buộc và giá trị kỳ vọng |
|---|---|
| `config/__tests__/test_config.py` | Override env var tuyệt đối, chặn đường dẫn tương đối, đủ 4 `CNN_SPECS`. |
| `src/__tests__/test_data.py` | Chuyển đổi hộp YOLO `[cx, cy, w, h]` sang `[x1, y1, x2, y2]` chính xác trong `1e-5`. |
| `src/__tests__/test_cnn_models.py` | Cả 4 kiến trúc nhận `[2, 3, 32, 32]` trả `[2, 10]`; `DepthwiseSepCNN` ít tham số hơn `SimpleCNN`. |
| `src/__tests__/test_detection_core.py` | Hai hộp trùng nhau cho `IoU = 1.0`, `GIoU/DIoU/CIoU loss = 0.0`; hai hộp tách rời cho `IoU = 0.0` và `GIoU/DIoU/CIoU loss > 1.0`; `Focal Loss` với `gamma=0` trùng `BCE`; `non_max_suppression` khớp `torchvision.ops.nms`; `compute_map` cho `1.0` khi dự đoán trùng GT. |
| `src/__tests__/test_detectors.py` | Ánh xạ tên lớp COCO chuẩn hóa và cấu trúc `DetectionResult` trên adapter giả lập. |
| `src/__tests__/test_trainer.py` | Loss CNN giảm trên mini-batch tổng hợp và lưu/tải checkpoint khớp `< 1e-6`. |
| `src/__tests__/test_metrics.py` | Dự đoán hoàn hảo cho `Accuracy = F1 = 1.0`. |
| `src/__tests__/test_experiments.py` | Chạy thử nghiệm mini trên dữ liệu giả lập. |
| `src/__tests__/test_export.py` | Chặn ghi vào `.data`/`src`, xác minh `manifest.json` và CSV/PNG. |
| `src/__tests__/test_visuals.py` | Trả `Figure` hợp lệ và escape HTML an toàn. |
| `notebook/__tests__/test_notebook.py` | `nbformat` v4, AST, `tokenize` xác nhận **0 comment / 0 docstring / 0 icon**, import qua `lab_4`. |
| `notebook/__tests__/test_run_notebook.py` | Chạy qua `NotebookClient` (`kernel_name="dl-lab4"`, `allow_errors=False`) ở chế độ smoke test trên `tmp_path`. |
| `__tests__/test_lab4_flow.py` | Tích hợp end-to-end trên fixture nhỏ cho cả Phần A & B, hai lần chạy khác `run_id`. |

```powershell
python -m pytest -o pythonpath=src/lab --import-mode=importlib --collect-only -q src/lab/lab_4/config/__tests__ src/lab/lab_4/src/__tests__ src/lab/lab_4/notebook/__tests__ src/lab/lab_4/__tests__
python -m pytest -o pythonpath=src/lab --import-mode=importlib -ra src/lab/lab_4/config/__tests__ src/lab/lab_4/src/__tests__ src/lab/lab_4/notebook/__tests__ src/lab/lab_4/__tests__
```

<a id="delivery"></a>

## 11. Thứ tự triển khai tuần tự

1. **IMP-00:** `config/paths.py`, `config/settings.py`, `test_config.py`.
2. **IMP-01:** `src/detection_core.py`, `test_detection_core.py`.
3. **IMP-02:** `src/data.py`, `test_data.py`.
4. **IMP-03:** `src/cnn_models.py`, `test_cnn_models.py`.
5. **IMP-04:** `src/detectors.py`, `test_detectors.py`.
6. **IMP-05:** `src/metrics.py`, `src/trainer.py`, `test_metrics.py`, `test_trainer.py`.
7. **IMP-06:** `src/experiments.py`, `test_experiments.py`.
8. **IMP-07:** `src/figures.py`, `src/html_visualize/`, `test_visuals.py`, `src/export.py`, `test_export.py`.
9. **IMP-08:** `notebook_lab4.ipynb`, `test_notebook.py`, `test_run_notebook.py`, `test_lab4_flow.py`.
10. **IMP-09:** Chạy toàn bộ `pytest`, chạy sạch notebook trên dữ liệu thật và hoàn thiện README.

<a id="refs"></a>

## 12. Tài liệu chính thức để tra cứu

| Nội dung | Nguồn |
|---|---|
| Phạm vi & đề bài | Chương 5 Phần 1 & Phần 2 (`Chapter 5 - CNNs (Phan 1) (VI).pdf`, `Chapter 5 - CNNs (Phan 2) - PHAT HIEN VAT THE (VI).pdf`) và `plan_overview_lab4.md` |
| PyTorch & Ultralytics | [PyTorch Docs](https://pytorch.org/docs/stable/) · [torchvision.ops.nms](https://pytorch.org/vision/stable/generated/torchvision.ops.nms.html) · [Ultralytics YOLOv8](https://docs.ultralytics.com/) |
| Kiểm thử | [pytest](https://docs.pytest.org/) · [nbclient](https://nbclient.readthedocs.io/en/latest/client.html) |
