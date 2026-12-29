# Lab 2 · Kế hoạch triển khai chi tiết Kiến trúc Pretrained, Transfer Learning, Fine-tuning và TensorBoard

**DEEP_LEARNING · Plan Detail · V1.0 · 28/12/2026**

**Mục tiêu.** Mở `src/lab/lab_2/notebook/notebook_lab2.ipynb`, chọn kernel `dl-lab2` và chạy từ đầu đến cuối. Người đọc nhìn thấy quy trình tải và đối chiếu 3 họ kiến trúc có sẵn (`ResNet-18`, `VGG-11-BN`, `DenseNet-121`) trên CIFAR-10, so sánh Transfer Learning (freeze) với Fine-tuning (unfreeze), khảo sát siêu tham số, ghi đủ 4 loại log lên TensorBoard, kiểm chứng lưu–tải checkpoint và đánh giá trên 10.000 ảnh `test`.

**Căn cứ.** Kế thừa P00–P07 của `plan_overview_lab2.md` V1.0 (Thực hành 2 · Chương 3: Huấn luyện mạng nơ-ron sâu). Đây là thiết kế đích; chỉ viết mã khi nhóm thống nhất kế hoạch. Mọi con số hiệu năng và trạng thái kiểm thử trích từ lần chạy thật.

[01. Phạm vi](#scope) · [02. Kiến trúc](#architecture) · [03. Danh mục tệp](#files) · [04. Cấu hình](#config) · [05. Môi trường & import](#setup) · [06. Hàm xử lý](#functions) · [07. Bảng HTML](#html) · [08. Notebook](#notebook) · [09. Đầu ra](#outputs) · [10. Kiểm thử](#tests) · [11. Thứ tự triển khai](#delivery) · [12. Tra cứu](#refs)

**Đọc nhanh khi bắt tay vào làm.** Mở [danh mục tệp](#files) để biết cần tạo gì, [kịch bản notebook](#notebook) để biết gọi ở đâu và [thứ tự triển khai](#delivery) để biết làm bước nào trước. Khi cần chạy kiểm thử, dùng lệnh ở [mục 10.2](#tests).

<a id="scope"></a>

## 01. Phạm vi và quyết định theo 5W1H

| Câu hỏi | Quyết định triển khai |
|---|---|
| **What · Làm gì?** | Tổ chức package `lab_2` cho bài toán phân loại 10 lớp CIFAR-10 bằng 3 kiến trúc `torchvision.models` (`ResNet-18`, `VGG-11-BN`, `DenseNet-121`), so sánh Transfer Learning vs Fine-tuning, khảo sát siêu tham số, tích hợp TensorBoard và đánh giá trên tập `test`. |
| **Why · Vì sao chia như vậy?** | Tách dữ liệu, factory mô hình, vòng huấn luyện + `SummaryWriter`, metrics, thí nghiệm, hình vẽ/HTML và xuất tệp giúp chạy unit test và integration test hoàn toàn offline với `pretrained=False` và dữ liệu giả lập nhỏ mà không cần tải trọng số nặng. |
| **Who · Ai sử dụng?** | Sinh viên thực hành, theo dõi biểu đồ trên TensorBoard và viết nhận xét; người chấm chạy lại notebook từ kernel sạch và kiểm chứng bộ `pytest` 4 tầng. |
| **Where · Ở đâu?** | Dự án `TOTAL_LAB-PARACTICE_DEEP_LEARNING`, dùng các đường dẫn tương đối bên dưới. |
| **When · Theo thứ tự nào?** | Xây dựng tuần tự `IMP-00` → `IMP-09`. Khi chạy bài, giữ đúng thứ tự P00–P07 của Overview. |
| **How · Gọi thế nào?** | Notebook import gói `lab_2`, truyền cấu hình tường minh vào từng hàm rồi trình bày bằng Matplotlib, bảng HTML và đường dẫn mở TensorBoard. |

### Đường dẫn cần phân biệt

| Thành phần | Vị trí tính từ gốc repository | Quyền sử dụng trong Lab 2 |
|---|---|---|
| Dữ liệu gốc | `.data/lab/lab2/` | Chỉ đọc sau khi tải CIFAR-10. Không ghi log hay checkpoint vào đây. |
| Mã nguồn Lab 2 | `src/lab/lab_2/` | Package Python tự chứa, import qua tiền tố `lab_2`. |
| Notebook chính thức | `src/lab/lab_2/notebook/notebook_lab2.ipynb` | Chỉ dùng một notebook chính thức duy nhất. |
| Môi trường Python | `.venv` tại gốc repository | Dùng chung môi trường Python 3, kernel `dl-lab2`. |
| Đầu ra & TensorBoard | `src/lab/lab_2/output/<run_id>/` | Tạo mới theo từng lần chạy (`tensorboard/`, `checkpoints/`, `figures/`, CSV, `manifest.json`), không commit lên Git. |

Lưu ý hai tên khác nhau trong đường dẫn: phần dữ liệu dùng `lab2`, phần mã nguồn dùng `lab_2`.

<a id="architecture"></a>

## 02. Kiến trúc và ranh giới công việc

### 2.1. Luồng dữ liệu của một lần chạy

```mermaid
flowchart TD
    A["config · Đường dẫn, danh sách model & siêu tham số"] --> B["data · Tải CIFAR-10 & tách 40k/10k/10k"]
    B --> C["models · Factory ResNet-18 / VGG-11-BN / DenseNet-121"]
    C --> D["trainer · Train/Val + giữ frozen BN eval + SummaryWriter"]
    D --> E["experiments · 4 cấu hình TL/FT + 3 biến thể siêu tham số"]
    E --> F["trainer · Lưu best_finetuned.pt & kiểm chứng weights_only=True"]
    E --> G["metrics · Chấm điểm Baseline TL & Best FT trên 10k test"]
    G --> H["figures & html_visualize · Biểu đồ, CM 10x10, lưới ảnh, bảng"]
    F --> H
    H --> I["export · Lưu manifest, CSV, PNG, .pt, TensorBoard logs"]
```

### 2.2. Quyền phụ thuộc giữa các module

| Thành phần | Được phép import | Giới hạn trách nhiệm (bị cấm) |
|---|---|---|
| `notebook/` | `lab_2.config`, `lab_2.src.*`, `IPython.display` | Chỉ chọn cấu hình, điều phối từng pha, hiển thị và diễn giải. Không viết vòng lặp train hay định nghĩa lại model trong cell. |
| `config/` | Chỉ thư viện chuẩn (`os`, `pathlib`, `dataclasses`) | Lưu hằng số bất biến và giải đường dẫn. Đọc biến môi trường **tại thời điểm gọi hàm**. Không import `torch`. |
| `src/data.py` | `torch`, `torchvision`, `numpy`, `sklearn.model_selection`, `hashlib` | Tải CIFAR-10, kiểm kê nguồn, chia `train`/`val`, tạo `DataLoader` riêng cho `train` và `eval`. Không huấn luyện. |
| `src/models.py` | `torch`, `torch.nn`, `torchvision.models` | Tạo 3 kiến trúc pretrained, thay đầu phân loại 10 lớp, thiết lập `requires_grad`, giữ `BatchNorm2d` đóng băng ở `eval()` và đếm tham số. Không đọc file. |
| `src/trainer.py` | `torch`, `torch.utils.tensorboard`, `random`, `numpy`, `time`, `src/models.py` | Khóa seed, chọn thiết bị, chạy train/val, ghi 4 loại log TensorBoard (`scalar`, `graph`, `image`, `histogram`), lưu/tải `state_dict` (`weights_only=True`) và kiểm chứng parity. Không chấm tập `test`. |
| `src/metrics.py` | `numpy`, `torch`, `sklearn.metrics` | Chạy suy luận trên `DataLoader`, tính Accuracy, Precision, Recall, F1, Confusion Matrix 10×10 và trích mẫu đúng/sai. Không ghi file. |
| `src/experiments.py` | `src/models.py`, `src/trainer.py`, `time` | Điều phối 4 cấu hình P04 (TL/FT) và 3 cấu hình siêu tham số P05 trên cùng `train`/`val`. Không vẽ hình, không ghi file ngoài `tb_dir`, không chạm `test`. |
| `src/figures.py`, `src/html_visualize/` | `matplotlib`, `numpy`, `html`, thư viện chuẩn | Chỉ trả `Figure` hoặc chuỗi HTML đã escape (`.lab2-table`). Không tính lại metrics. |
| `src/export.py` | Thư viện chuẩn, `json`, `csv`, `torch`, `PIL` | Tạo `output/<run_id>/`, chặn ghi vào `.data`/`src`, ghi và đọc lại kiểm chứng. Không gọi vòng huấn luyện. |

**Quy tắc trình bày bắt buộc.** Toàn bộ tệp `.py`, mã kiểm thử, cell code notebook và `.css` đều **không có chú thích (comment), docstring giải thích hay icon/emoji**. Lời giải thích đặt ở Markdown trong notebook và README. **Không import chéo** giữa `lab_2` với các bài lab khác (`lab_1`, `lab_3`, ...) hay `coursework`.

<a id="files"></a>

## 03. Cây thư mục đích và trách nhiệm từng tệp

Giữ nguyên các tệp README và `.gitkeep` hiện có. `output/` chỉ sinh khi chạy.

```text
src/lab/lab_2/
├── README.md
├── __init__.py
├── __tests__/
│   ├── .gitkeep
│   ├── README.md
│   └── test_lab2_flow.py
├── config/
│   ├── __init__.py
│   ├── paths.py
│   ├── settings.py
│   ├── README.md
│   └── __tests__/
│       ├── .gitkeep
│       ├── README.md
│       └── test_config.py
├── notebook/
│   ├── notebook_lab2.ipynb
│   ├── README.md
│   └── __tests__/
│       ├── .gitkeep
│       ├── test_notebook.py
│       └── test_run_notebook.py
└── src/
    ├── __init__.py
    ├── data.py
    ├── models.py
    ├── trainer.py
    ├── metrics.py
    ├── experiments.py
    ├── figures.py
    ├── export.py
    ├── README.md
    ├── html_visualize/
    │   ├── __init__.py
    │   ├── tables.py
    │   └── theme.css
    └── __tests__/
        ├── .gitkeep
        ├── README.md
        ├── test_data.py
        ├── test_models.py
        ├── test_trainer.py
        ├── test_metrics.py
        ├── test_experiments.py
        ├── test_export.py
        └── test_visuals.py
```

Giữ `__init__.py` để trống chỉ đánh dấu gói Python. Việc import `lab_2` không tự tải CIFAR-10, không tải trọng số ImageNet và không tạo thư mục `output/`.

<a id="config"></a>

## 04. Cấu hình dùng chung (`config/`)

### 4.1. `config/paths.py`

```python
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
        raise ValueError("DL_LAB2_DATA_DIR phải là đường dẫn tuyệt đối")
    return candidate.resolve()


def output_root():
    value = os.environ.get("DL_LAB2_OUTPUT_ROOT")
    if value is None:
        return DEFAULT_OUTPUT.resolve()
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        raise ValueError("DL_LAB2_OUTPUT_ROOT phải là đường dẫn tuyệt đối")
    return candidate.resolve()
```

### 4.2. `config/settings.py`

Lưu toàn bộ cấu hình bằng `tuple` và `@dataclass(frozen=True)`:

| Hằng số / Dataclass | Giá trị mặc định | Nơi dùng |
|---|---|---|
| `CLASS_NAMES` | `("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")` | P02, P06, lưới ảnh và ma trận nhầm lẫn |
| `NUM_CLASSES` | `10` | Lớp phân loại cuối của cả 3 kiến trúc |
| `IMG_SIZE` | `128` | `Resize((128, 128))` cân bằng tốc độ CPU/GPU (có thể tăng `224`) |
| `IMAGENET_MEAN` | `(0.485, 0.456, 0.406)` | `transforms.Normalize` và giải chuẩn hóa khi vẽ ảnh |
| `IMAGENET_STD` | `(0.229, 0.224, 0.225)` | `transforms.Normalize` và giải chuẩn hóa khi vẽ ảnh |
| `VAL_RATIO` | `0.2` | Tách 40.000 `train` / 10.000 `val` từ 50.000 mẫu gốc |
| `SEED` | `42` | Cố định chia tập, khởi tạo đầu phân loại và xáo trộn batch |
| `BATCH_SIZE` | `64` | `DataLoader` mặc định |
| `NUM_WORKERS` | `0` | Ổn định trên Windows |
| `DEFAULT_EPOCHS` | `8` | Số epoch mặc định khi fine-tune pretrained trên CIFAR-10 |
| `ARCH_SPECS` | Tuple 4 `ExperimentSpec`: `EXP-TL-RESNET`, `EXP-FT-RESNET`, `EXP-FT-VGG`, `EXP-FT-DENSENET` | P04 (So sánh kiến trúc & TL vs FT) |
| `HPARAM_DELTAS` | Tuple 3 biến thể P05: `HP-LR-HIGH (lr=1e-3)`, `HP-BS-32 (batch_size=32)`, `HP-REG (dropout=0.3, wd=1e-3)` | P05 (Khảo sát siêu tham số) |
| `PARITY_ATOL` | `1e-6` | Ngưỡng kiểm chứng lưu–tải `state_dict` |

<a id="setup"></a>

## 05. Từ Terminal đến lần import đầu tiên

### 5.1. P00–P01 · Chuẩn bị tại thư mục gốc

Windows PowerShell

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS hoặc Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Cài gói và đăng ký kernel `dl-lab2`:

```powershell
python -m pip install --upgrade pip
python -m pip install torch torchvision tensorboard numpy matplotlib scikit-learn jupyterlab ipykernel pytest nbclient nbformat
python -m pip check
python -c "import sys, torch, torchvision; from torch.utils.tensorboard import SummaryWriter; print(sys.executable, torch.__version__, torchvision.__version__, torch.cuda.is_available())"
python -m ipykernel install --prefix "$env:VIRTUAL_ENV" --name dl-lab2 --display-name "Python 3 (DL Lab 2)"
python -m jupyterlab
```

### 5.2. Xác định vị trí import một lần ở đầu notebook

```python
import sys
from pathlib import Path

cwd = Path.cwd().resolve()
marker = Path("src/lab/lab_2/notebook/notebook_lab2.ipynb")
root = next((p for p in (cwd, *cwd.parents) if (p / marker).is_file()), None)
if root is None:
    raise FileNotFoundError("Mở notebook từ bên trong thư mục dự án")
package_parent = str(root / "src" / "lab")
if package_parent not in sys.path:
    sys.path.insert(0, package_parent)

from lab_2.config import paths, settings as cfg
```

Mọi import trong notebook và test đều dùng tiền tố `lab_2`. Không dùng `import *`.

<a id="functions"></a>

## 06. Giao diện hàm và quy tắc xử lý

### Quy ước dữ liệu chung

- Tensor ảnh đầu vào luôn có shape `[B, 3, H, W]` (`H = W = 128` hoặc `224`), kiểu `torch.float32`, không chứa `NaN`/`Inf`.
- Tensor nhãn luôn có shape `[B]`, kiểu `torch.int64`, giá trị nguyên trong `0..9`.
- Kiểm tra tham số đầu vào trước khi khởi tạo: ném `ValueError` khi `arch` ngoài `("resnet18", "vgg11_bn", "densenet121")`, `mode` ngoài `("freeze", "partial_unfreeze")`, `dropout` ngoài `[0, 1)`, `lr <= 0`, `batch_size <= 0`, `epochs <= 0`; ném `TypeError` khi truyền `bool` thay `int`.

### 6.1. `src/data.py`

| Hàm | Trách nhiệm và hợp đồng |
|---|---|
| `build_transforms(img_size, mean, std)` | Trả `(train_transform, eval_transform)`. `eval_transform` phải 100% tất định (không có phép biến đổi ngẫu nhiên). |
| `split_train_val(targets, val_ratio, seed)` | Dùng `StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)`, trả `(train_indices, val_indices)` không giao nhau. |
| `build_cifar10_loaders(data_dir, img_size, batch_size, val_ratio, seed, num_workers, download=True)` | Tải CIFAR-10 vào `data_dir`, tách 40k/10k từ 50k gốc, giữ riêng 10k `test`. Trả `DataBundle(train_loader, val_loader, test_loader, train_indices, val_indices, class_counts, raw_files)`. |
| `build_loaders_from_datasets(train_ds, test_ds, batch_size, val_ratio, seed, num_workers)` | Biến thể nhận sẵn `Dataset` để unit test và smoke test chạy nhanh trên `TensorDataset` tổng hợp. |
| `inventory_data_dir(data_dir)` | Quét đệ quy tệp thực trong `data_dir` theo thứ tự POSIX ổn định, trả `(rel_path, size_bytes, sha256)`. |

### 6.2. `src/models.py`

| Hàm | Trách nhiệm và hợp đồng |
|---|---|
| `build_pretrained_model(arch, num_classes=10, mode="freeze", dropout=0.2, pretrained=True)` | Tải `resnet18`, `vgg11_bn` hoặc `densenet121` bằng `weights=..._Weights.DEFAULT` (khi `pretrained=True`) hoặc `weights=None` (khi test offline). Thay lớp phân loại cuối cho `num_classes`, đóng băng toàn bộ backbone trước rồi mở khóa đúng tầng theo `mode`. |
| `set_frozen_bn_eval(model)` | Duyệt mọi `nn.BatchNorm2d`; nếu toàn bộ tham số của lớp đó có `requires_grad == False` thì gọi `.eval()` để không làm lệch `running_mean`/`running_var` ImageNet. |
| `count_parameters(model)` | Trả `(total_params, trainable_params, frozen_params)` kiểu `int`. |
| `inspect_classifier_head(model, arch)` | Trả chuỗi mô tả cấu trúc đầu phân loại mới để in bảng kiểm chứng ở P03. |

### 6.3. `src/trainer.py`

| Hàm | Trách nhiệm và hợp đồng |
|---|---|
| `seed_everything(seed)` & `resolve_device(prefer_cuda=True)` | Khóa ngẫu nhiên `random`, `numpy`, `torch`, `cudnn`; trả `cuda` hoặc `cpu`. |
| `build_optimizer(model, name, lr, weight_decay, momentum)` | Chỉ truyền `params = [p for p in model.parameters() if p.requires_grad]` vào `AdamW` hoặc `SGD` để không lãng phí bộ nhớ trạng thái cho tham số đóng băng. |
| `train_one_epoch(model, loader, criterion, optimizer, device)` | Bật `model.train()`, ngay sau đó gọi `set_frozen_bn_eval(model)`, thực hiện đủ 6 bước train và trả `(mean_loss, accuracy)`. |
| `evaluate_loss_acc(model, loader, criterion, device)` | Bật `model.eval()` và `torch.no_grad()`, trả `(mean_loss, accuracy)`. |
| `train_with_tensorboard(model, train_loader, val_loader, spec, device, tb_dir, seed, img_size)` | Tạo `SummaryWriter(log_dir=str(tb_dir))` trong khối `try/finally` (luôn gọi `flush()` và `close()`). Ghi `add_graph` với tensor mẫu `[1, 3, img_size, img_size]` cùng `device`, `add_image` lưới mẫu đầu vào, `add_scalar` (`Loss/train`, `Loss/val`, `Accuracy/train`, `Accuracy/val`, `LR`) và `add_histogram` trọng số/gradient lớp cuối theo từng epoch. Trả `TrainResult(spec, history, best_state_dict, best_epoch, best_val_loss, best_val_acc, elapsed_sec, tb_dir)`. |
| `save_checkpoint(weights_path, meta_path, state_dict, spec, best_epoch, best_val_loss, best_val_acc)` | Lưu riêng `state_dict` vào `.pt` và metadata cấu hình vào `.meta.json`. |
| `load_checkpoint(weights_path, meta_path, device)` | Đọc metadata từ `.meta.json`, dựng lại kiến trúc với `pretrained=False`, nạp trọng số an toàn bằng `torch.load(weights_path, map_location=device, weights_only=True)` và chuyển sang `eval()`. |
| `verify_checkpoint_parity(model_before, weights_path, meta_path, sample_batch, device, atol=1e-6)` | So sánh logits trước và sau nạp lại, trả `(passed, max_abs_diff)`. |

### 6.4. `src/metrics.py`

| Hàm | Công thức / Xử lý |
|---|---|
| `predict_loader(model, loader, device)` | Bật `model.eval()` và `torch.no_grad()`, trả `(y_true, y_pred, y_prob)`. |
| `compute_classification_metrics(y_true, y_pred, class_names)` | Tính `accuracy`, `macro_precision`, `macro_recall`, `macro_f1`, bảng `per_class` 10 lớp và `confusion_matrix` shape `(10, 10)` với `cm[true, pred]`. |
| `select_prediction_samples(images, y_true, y_pred, y_prob, correct_k=10, error_k=12)` | Tách 10 mẫu đúng trải đều các lớp và 12 mẫu sai có xác suất dự đoán cao nhất. |

### 6.5. `src/experiments.py`

| Hàm | Trách nhiệm và hợp đồng |
|---|---|
| `run_arch_suite(train_loader, val_loader, specs, device, tb_root, seed, img_size, pretrained=True)` | Chạy 4 cấu hình P04 (`EXP-TL-RESNET`, `EXP-FT-RESNET`, `EXP-FT-VGG`, `EXP-FT-DENSENET`), mỗi cấu hình ghi log vào `tb_root / spec.exp_id`, chọn cấu hình tốt nhất theo `best_val_acc`. |
| `run_hparam_suite(base_spec, deltas, loaders_factory, device, tb_root, seed, img_size, pretrained=True)` | Chạy 3 biến thể siêu tham số P05 (`HP-LR-HIGH`, `HP-BS-32`, `HP-REG`) kế thừa kiến trúc thắng cuộc ở P04, chọn cấu hình cuối cùng tốt nhất trên `val`. Không chạm `test_loader`. |

<a id="html"></a>

## 07. Thiết kế bảng HTML và lưới hình

- **`src/figures.py`**:
  - `denormalize_rgb(tensor_chw, mean, std)` → chuyển về mảng `(H, W, 3)` trong `[0, 1]` để vẽ đúng màu.
  - `plot_cifar_samples(images, labels, class_names)` → lưới 2×5 ảnh mẫu 10 lớp.
  - `plot_arch_comparison(results_by_exp)` → 2 biểu đồ cạnh nhau: đường cong `val_loss` và `val_acc` của 4 cấu hình P04.
  - `plot_hparam_comparison(results_by_hp)` → biểu đồ cột/đường đối chiếu cấu hình gốc và 3 biến thể siêu tham số P05.
  - `plot_confusion_matrix(cm, class_names)` → heatmap 10×10 rõ trục `Nhãn thật (Hàng)` / `Nhãn dự đoán (Cột)`.
  - `plot_prediction_grid(samples, class_names, title, ncols=5)` → lưới ảnh dự đoán đúng và sai.
- **`src/html_visualize/tables.py` & `theme.css`**:
  - `render_table(title, columns, rows)` escape bằng `html.escape(str(value), quote=True)`.
  - Toàn bộ CSS giới hạn trong `.lab2-table`; hỗ trợ 4 trạng thái `PASS`, `SKIP`, `FAIL`, `UNVERIFIED`.

<a id="notebook"></a>

## 08. Kịch bản từng cell của `notebook_lab2.ipynb`

`M00` nêu đề bài và mục tiêu. `M01–M07` mở đầu từng pha. Mỗi mã `C` là một code cell có tag tương ứng.

| Pha | Cell | Yêu cầu và thao tác | Bằng chứng cần hiện |
|---|---|---|---|
| P00–P01 | C01 | Khởi tạo import `lab_2`, kiểm tra Python, PyTorch, torchvision, TensorBoard, mở `run_dir` và ghi manifest `RUNNING` | Bảng môi trường, kernel `dl-lab2`, `device`, `run_id` |
| P02 | C02 | Tải CIFAR-10, kiểm kê `.data/lab/lab2/`, tách 40k/10k/10k, tạo DataLoader | Bảng phân bố 10 lớp, `Train ∩ Val = ∅`, shape batch |
| P02 | C03 | Vẽ lưới 2×5 ảnh mẫu CIFAR-10 | Lưới 10 lớp mẫu đúng màu |
| P03 | C04 | Khởi tạo `ResNet-18`, `VGG-11-BN`, `DenseNet-121` ở hai chế độ `freeze` và `partial_unfreeze` | Bảng tổng tham số, trainable params và cấu trúc đầu phân loại mới |
| P04 | C05 | Chạy 4 cấu hình P04 kèm ghi log TensorBoard | Bảng so sánh 4 cấu hình trên `val` + đồ thị loss/acc |
| P05 | C06 | Chạy 3 biến thể siêu tham số P05 (`HP-LR-HIGH`, `HP-BS-32`, `HP-REG`) kèm TensorBoard | Bảng so sánh siêu tham số + lệnh `tensorboard --logdir=...` |
| P05 | C07 | Kiểm tra danh sách tệp `events.out.tfevents.*` đã sinh trong `output/<run_id>/tensorboard/` | Bảng kiểm tra sự tồn tại log TensorBoard (`PASS`) |
| P06 | C08 | Lưu `best_finetuned.pt` + `.meta.json`, nạp lại bằng `weights_only=True` và kiểm chứng parity | Trạng thái `PASS`, `max_abs_diff < 1e-6` |
| P06 | C09 | Đánh giá `EXP-TL-RESNET` (Baseline) và mô hình tốt nhất trên 10.000 ảnh `test` | Bảng Accuracy/Precision/Recall/F1 tổng và từng lớp |
| P06 | C10 | Vẽ ma trận nhầm lẫn 10×10 và hai lưới ảnh dự đoán đúng/sai | Heatmap 10×10 + hai lưới ảnh + nhận xét |
| P07 | C11 | Xuất toàn bộ PNG, CSV, checkpoints và xác minh đọc lại | Danh mục tệp xuất cùng trạng thái `PASS` |
| P07 | C12 | Đối chiếu lại kiểm kê `.data/lab/lab2/` trước/sau và chốt manifest `COMPLETED` | Bảng tổng kết 8 hạng mục đề bài |

<a id="outputs"></a>

## 09. Xuất tệp và quản lý đầu ra (`src/export.py`)

### 9.1. Vòng đời lần chạy

1. `create_run_dir(root, protected_dirs)` chuẩn hóa đường dẫn thực (`resolve()`), chặn ghi vào `.data/lab/lab2`, `ROOT/.data` hoặc cây mã nguồn `src/`.
2. Tạo `run_id` theo UTC microsecond + hậu tố ngẫu nhiên (`mkdir(exist_ok=False)`). Kiểm tra mọi đường dẫn con không chứa `..` và sau `resolve()` nằm trong đúng `run_dir`.
3. `C01` ghi `manifest.json` trạng thái `RUNNING` cùng snapshot `.data/lab/lab2/`. `C11` xuất ảnh/CSV/checkpoint. `C12` đối chiếu SHA-256 nguồn trước/sau rồi cập nhật `COMPLETED` nguyên tử qua tệp tạm (`os.replace`). Nếu lỗi, ghi `FAILED` và ném lại ngoại lệ.
4. Kiểm tra quy tắc Git bằng `git check-ignore -v src/lab/lab_2/output/probe.png`.

### 9.2. Hợp đồng tệp trong một run

| Đích trong `<run_id>/` | Nội dung và schema cột |
|---|---|
| `manifest.json` | `run_id`, `status`, `os`, `python_version`, `torch_version`, `torchvision_version`, `device`, `seed`, `img_size`, `data_before_sha256`, `data_after_sha256`, `selected_exp_id`, `tensorboard_dir`, `parity_check`, `artifacts`, `checks` |
| `arch_comparison.csv` | `exp_id, arch, mode, dropout, lr, weight_decay, batch_size, total_params, trainable_params, best_epoch, best_val_acc, best_val_loss, elapsed_sec` (4 dòng) |
| `hparam_comparison.csv` | Cùng schema cột với `arch_comparison.csv` (4 dòng: `BEST-P04` + 3 biến thể P05) |
| `class_metrics.csv` | `model_tag, class_id, class_name, support, precision, recall, f1` (20 dòng cho Baseline TL và Best FT) |
| `test_summary.csv` | `model_tag, accuracy, macro_precision, macro_recall, macro_f1` (2 dòng) |
| `tensorboard/<exp_id>/` | Event files `events.out.tfevents.*` cho `scalar`, `graph`, `image`, `histogram` |
| `checkpoints/` | `best_baseline_tl.pt`, `best_baseline_tl.meta.json`, `best_finetuned.pt`, `best_finetuned.meta.json` |
| `figures/` | `cifar_samples.png`, `arch_comparison.png`, `hparam_comparison.png`, `confusion_matrix.png`, `correct_predictions.png`, `error_predictions.png` |

<a id="tests"></a>

## 10. Kế hoạch kiểm thử 4 tầng

### 10.1. Ca kiểm thử và giá trị kỳ vọng

| Nhóm và tệp | Ca bắt buộc và giá trị kỳ vọng |
|---|---|
| `config/__tests__/test_config.py` | Override `DL_LAB2_DATA_DIR`/`DL_LAB2_OUTPUT_ROOT` sau import bằng `monkeypatch` + `tmp_path`, chặn đường dẫn tương đối (`ValueError`), đủ 10 `CLASS_NAMES` và 4 `ARCH_SPECS`. |
| `src/__tests__/test_data.py` | `split_train_val` không giao nhau, giữ tỷ lệ lớp; `eval_transform` gọi 2 lần trên cùng ảnh cho tensor giống hệt nhau (`torch.equal`). |
| `src/__tests__/test_models.py` | Với `pretrained=False`: cả 3 kiến trúc (`resnet18`, `vgg11_bn`, `densenet121`) nhận `[2, 3, 128, 128]` trả `[2, 10]` hữu hạn; chế độ `freeze` chỉ lớp phân loại cuối có `requires_grad=True`; `set_frozen_bn_eval` đặt đúng `m.training == False` cho mọi `BatchNorm2d` đóng băng; ném `ValueError` với `arch` hoặc `mode` lạ. |
| `src/__tests__/test_trainer.py` | Chạy 1 epoch trên `TensorDataset` tổng hợp nhỏ với `resnet18(pretrained=False)`, xác nhận thư mục `tb_dir` tạo ra ít nhất 1 tệp `events.out.tfevents.*`; `save_checkpoint` + `verify_checkpoint_parity` (`weights_only=True`) đạt `PASS` với `max_abs_diff < 1e-6`. |
| `src/__tests__/test_metrics.py` | Dự đoán hoàn hảo cho `accuracy = macro_f1 = 1.0`; khóa đúng trục `cm[true, pred]`; `select_prediction_samples` sắp xếp mẫu sai theo độ tự tin giảm dần. |
| `src/__tests__/test_experiments.py` | Chạy `run_arch_suite` và `run_hparam_suite` ở chế độ `pretrained=False`, 1 epoch trên dữ liệu giả lập nhỏ, xác nhận đủ khóa thí nghiệm và không chạm `test_loader`. |
| `src/__tests__/test_export.py` | Dùng `tmp_path`, chặn thoát thư mục (`..`), chặn ghi vào `.data`/`src`, xác minh `manifest.json` chuyển `RUNNING → COMPLETED` và đọc lại được CSV/PNG. |
| `src/__tests__/test_visuals.py` | Trả `Figure` hợp lệ, đóng sạch và `render_table` escape an toàn `<script>`. |
| `notebook/__tests__/test_notebook.py` | `nbformat.validate` v4, tag `C01–C12` duy nhất và đúng thứ tự, AST hợp lệ, import qua `lab_2`, không wildcard; `tokenize` và AST xác nhận **0 comment / 0 docstring giải thích / 0 icon** trong toàn bộ `.py`, code cell và `.css`. |
| `notebook/__tests__/test_run_notebook.py` | Chạy qua `NotebookClient` (`kernel_name="dl-lab2"`, `allow_errors=False`, timeout hữu hạn) với env override chế độ smoke test (`pretrained=False`, dữ liệu nhỏ trong `tmp_path`). Kiểm tra `manifest.json` chốt `COMPLETED` và có tệp event TensorBoard. |
| `__tests__/test_lab2_flow.py` | Tích hợp end-to-end trên dữ liệu giả lập nhỏ, kiểm tra đủ CSV, PNG, `.pt`, log TensorBoard, nguồn nguyên vẹn và hai lần chạy khác `run_id`. |

### 10.2. Chạy và báo cáo

```powershell
python -m pytest -o pythonpath=src/lab --import-mode=importlib --collect-only -q src/lab/lab_2/config/__tests__ src/lab/lab_2/src/__tests__ src/lab/lab_2/notebook/__tests__ src/lab/lab_2/__tests__
python -m pytest -o pythonpath=src/lab --import-mode=importlib -ra src/lab/lab_2/config/__tests__ src/lab/lab_2/src/__tests__ src/lab/lab_2/notebook/__tests__ src/lab/lab_2/__tests__
```

Sau khi 4 nhóm test đạt xanh, chạy **Restart Kernel and Run All Cells** trên CIFAR-10 thật với `pretrained=True` và ghi rõ hệ điều hành cùng thiết bị (CPU/CUDA) đã chạy.

<a id="delivery"></a>

## 11. Thứ tự triển khai tuần tự

1. **IMP-00:** Tạo package `lab_2`, `config/paths.py`, `config/settings.py` và `test_config.py`.
2. **IMP-01:** Triển khai `src/data.py` và `test_data.py`.
3. **IMP-02:** Triển khai `src/models.py` (3 kiến trúc + `set_frozen_bn_eval`) và `test_models.py`.
4. **IMP-03:** Triển khai `src/metrics.py` và `test_metrics.py`.
5. **IMP-04:** Triển khai `src/trainer.py` (tích hợp `SummaryWriter` + checkpoint `weights_only=True`) và `test_trainer.py`.
6. **IMP-05:** Triển khai `src/experiments.py` và `test_experiments.py`.
7. **IMP-06:** Triển khai `src/figures.py`, `src/html_visualize/` và `test_visuals.py`.
8. **IMP-07:** Triển khai `src/export.py` và `test_export.py`.
9. **IMP-08:** Ghép `notebook/notebook_lab2.ipynb` (`M00–M08`, `C01–C12`), viết `test_notebook.py`, `test_run_notebook.py` và `test_lab2_flow.py`.
10. **IMP-09:** Chạy toàn bộ bộ test 4 tầng, chạy sạch notebook trên CIFAR-10 thật, xác minh mở được TensorBoard từ `output/<run_id>/tensorboard`, kiểm tra `git check-ignore` và cập nhật `src/lab/lab_2/README.md`.

**Điều kiện bàn giao**

- [ ] Đủ 3 họ kiến trúc (`ResNet-18`, `VGG-11-BN`, `DenseNet-121`), so sánh Transfer Learning vs Fine-tuning và khảo sát 3 biến thể siêu tham số.
- [ ] Có đủ 4 loại log TensorBoard (`scalar`, `graph`, `image`, `histogram`) đọc được trên `localhost:6006`.
- [ ] Lưu và tải lại `best_finetuned.pt` (`weights_only=True`) đạt `max_abs_diff < 1e-6`.
- [ ] Bốn tầng kiểm thử `pytest` đạt xanh và notebook chạy sạch trên CIFAR-10 thật.
- [ ] 0 comment, 0 docstring giải thích, 0 icon/emoji trong mã nguồn, test, CSS và code cell notebook.

<a id="refs"></a>

## 12. Tài liệu chính thức để tra cứu

| Nội dung | Nguồn |
|---|---|
| Phạm vi & đề bài | Chương 3 (`Chapter 3 - HUAN LUYEN MANG NO-RON SAU (VI).pdf`, Slide 13–24) và `plan_overview_lab2.md` |
| Quy ước repository | Đối chiếu `README.md`, `.agents/rules/` và `docs/rule_for_human&AI/` trong repository |
| Cơ chế import & kiểm thử | [pytest import modes](https://docs.pytest.org/en/stable/explanation/pythonpath.html) · [nbclient](https://nbclient.readthedocs.io/en/latest/client.html) |
| Thư viện chính | [PyTorch Docs](https://pytorch.org/docs/stable/) · [torchvision.models](https://pytorch.org/vision/stable/models.html) · [PyTorch TensorBoard](https://pytorch.org/docs/stable/tensorboard.html) |
