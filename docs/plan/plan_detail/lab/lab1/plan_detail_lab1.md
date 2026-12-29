# Lab 1 · Kế hoạch triển khai chi tiết Phân loại ảnh FashionMNIST bằng PyTorch

**DEEP_LEARNING · Plan Detail · V1.0 · 28/12/2026**

**Mục tiêu.** Mở `src/lab/lab_1/notebook/notebook_lab1.ipynb`, chọn kernel `dl-lab1` và chạy từ đầu đến cuối. Người đọc nhìn thấy toàn bộ quy trình cơ bản của PyTorch trên FashionMNIST: tải dữ liệu và biến đổi tensor, xây dựng mạng MLP, vòng lặp huấn luyện và kiểm chứng, lưu/tải checkpoint có đối chiếu độ khớp, so sánh 5 cấu hình kiến trúc/siêu tham số, biểu đồ hàm mất mát, ma trận nhầm lẫn và lưới ảnh dự đoán.

**Căn cứ.** Kế thừa P00–P07 của `plan_overview_lab1.md` V1.0 (Thực hành 1 · Chương 2: Mạng nơ-ron nhân tạo). Đây là thiết kế đích; chỉ viết mã khi nhóm thống nhất kế hoạch. Mọi con số hiệu năng và trạng thái kiểm thử lấy từ lần chạy thực tế.

[01. Phạm vi](#scope) · [02. Kiến trúc](#architecture) · [03. Danh mục tệp](#files) · [04. Cấu hình](#config) · [05. Môi trường & import](#setup) · [06. Hàm xử lý](#functions) · [07. Bảng HTML](#html) · [08. Notebook](#notebook) · [09. Đầu ra](#outputs) · [10. Kiểm thử](#tests) · [11. Thứ tự triển khai](#delivery) · [12. Tra cứu](#refs)

**Đọc nhanh khi bắt tay vào làm.** Mở [danh mục tệp](#files) để biết cần tạo gì, [kịch bản notebook](#notebook) để biết gọi ở đâu và [thứ tự triển khai](#delivery) để biết làm bước nào trước. Khi cần chạy kiểm thử, dùng lệnh ở [mục 10.2](#tests).

<a id="scope"></a>

## 01. Phạm vi và quyết định theo 5W1H

| Câu hỏi | Quyết định triển khai |
|---|---|
| **What · Làm gì?** | Tổ chức package `lab_1` quanh bài toán phân loại 10 lớp FashionMNIST bằng MLP với PyTorch, gồm tải dữ liệu, huấn luyện baseline, lưu/tải checkpoint, so sánh 5 cấu hình thử nghiệm, đánh giá trên tập test và xuất báo cáo. |
| **Why · Vì sao chia như vậy?** | Giữ phần điều phối, hiển thị và giải thích dễ đọc ngay trong notebook. Tách dữ liệu, mô hình, vòng lặp huấn luyện, metrics, thí nghiệm, hình vẽ, bảng HTML và xuất tệp vào các module nhỏ để kiểm thử độc lập từng thành phần. |
| **Who · Ai sử dụng?** | Sinh viên chạy notebook, chỉnh cấu hình và viết nhận xét. Thành viên khác hoặc người chấm mở notebook, chạy lại từ kernel sạch và kiểm chứng qua bộ `pytest` 4 tầng. |
| **Where · Ở đâu?** | Dự án `TOTAL_LAB-PARACTICE_DEEP_LEARNING`, dùng các đường dẫn tương đối bên dưới. |
| **When · Theo thứ tự nào?** | Xây dựng tuần tự `IMP-00` → `IMP-09` từ `config`, `data`, `models`, `metrics`, `trainer`, `experiments`, `figures`/`html_visualize`, `export` tới notebook và kiểm thử 4 tầng. Khi chạy bài, giữ đúng thứ tự P00–P07 của Overview. |
| **How · Gọi thế nào?** | Notebook import gói `lab_1`, truyền cấu hình tường minh vào từng hàm, nhận kết quả chuẩn rồi trình bày bằng Matplotlib và bảng HTML. |

### Đường dẫn cần phân biệt

| Thành phần | Vị trí tính từ gốc repository | Quyền sử dụng trong Lab 1 |
|---|---|---|
| Dữ liệu gốc | `.data/lab/lab1/` | Chỉ đọc sau khi tải FashionMNIST. Không ghi checkpoint hay kết quả vào đây. |
| Mã nguồn Lab 1 | `src/lab/lab_1/` | Package Python tự chứa, import qua tiền tố `lab_1`. |
| Notebook chính thức | `src/lab/lab_1/notebook/notebook_lab1.ipynb` | Chỉ dùng một notebook chính thức duy nhất. |
| Môi trường Python | `.venv` tại gốc repository | Dùng chung môi trường Python 3, kernel `dl-lab1`. |
| Đầu ra mỗi lần chạy | `src/lab/lab_1/output/<run_id>/` | Tạo mới theo từng lần chạy, không commit lên Git. |

Lưu ý hai tên khác nhau trong đường dẫn: phần dữ liệu dùng `lab1`, phần mã nguồn dùng `lab_1`.

<a id="architecture"></a>

## 02. Kiến trúc và ranh giới công việc

### 2.1. Luồng dữ liệu của một lần chạy

```mermaid
flowchart TD
    A["config · Đường dẫn & cấu hình 5 thử nghiệm"] --> B["data · Tải FashionMNIST & tách 48k/12k/10k"]
    B --> C["models · Khởi tạo FashionMLP"]
    C --> D["trainer · Huấn luyện Baseline 15 epoch"]
    D --> E["trainer · Lưu best_baseline.pt & kiểm chứng nạp lại"]
    B --> F["experiments · Chạy 5 cấu hình EXP-00..EXP-04 trên val"]
    F --> G["metrics · Chấm điểm Baseline & Best trên 10k test"]
    G --> H["figures & html_visualize · Biểu đồ loss, CM 10x10, lưới ảnh, bảng"]
    E --> H
    H --> I["export · Lưu manifest, CSV, PNG, .pt & kiểm chứng đọc lại"]
```

Mũi tên biểu diễn chiều dữ liệu. Notebook đóng vai trò điều phối từng pha và trình bày kết quả. Các hàm xử lý, huấn luyện và đánh giá không tự ghi file hay tự vẽ đồ thị.

### 2.2. Quyền phụ thuộc giữa các module

| Thành phần | Được phép import | Giới hạn trách nhiệm (bị cấm) |
|---|---|---|
| `notebook/` | `lab_1.config`, `lab_1.src.*`, `IPython.display` | Chỉ chọn cấu hình, gọi từng pha, hiển thị và diễn giải. Không định nghĩa lại mạng, vòng lặp train hay công thức metric. |
| `config/` | Chỉ thư viện chuẩn (`os`, `pathlib`, `dataclasses`) | Lưu hằng số bất biến và giải đường dẫn. Đọc biến môi trường **tại thời điểm gọi hàm**. Không import `torch`, không ghi file. |
| `src/data.py` | `torch`, `torchvision`, `numpy`, `sklearn.model_selection`, `hashlib` | Tải dữ liệu, kiểm kê tệp nguồn, tách `train`/`val`, tạo `DataLoader`. Không huấn luyện, không ghi vào `.data` ngoài bước download chuẩn. |
| `src/models.py` | `torch`, `torch.nn` | Định nghĩa `FashionMLP`, khởi tạo trọng số, đếm tham số. Không đọc file hay config toàn cục. |
| `src/trainer.py` | `torch`, `random`, `numpy`, `time`, `src/models.py` | Khóa seed, chọn thiết bị, chạy train/val epoch, lưu/tải `state_dict` và kiểm chứng parity. Không vẽ hình, không chấm tập `test`. |
| `src/metrics.py` | `numpy`, `torch`, `sklearn.metrics` | Chạy suy luận trên `DataLoader`, tính Accuracy, Precision, Recall, F1, Confusion Matrix 10×10 và trích mẫu đúng/sai. Không ghi file. |
| `src/experiments.py` | `src/models.py`, `src/trainer.py`, `time` | Điều phối 5 cấu hình `EXP-00..EXP-04` trên cùng `train`/`val` và cùng seed. Không vẽ hình, không ghi file, không nhìn `test`. |
| `src/figures.py`, `src/html_visualize/` | `matplotlib`, `numpy`, `html`, thư viện chuẩn | Chỉ trả `Figure` hoặc chuỗi HTML đã escape (`.lab1-table`). Không tính lại metrics. |
| `src/export.py` | Thư viện chuẩn, `json`, `csv`, `torch`, `PIL` | Tạo thư mục `output/<run_id>/`, chặn ghi vào `.data`/`src`, ghi và đọc lại kiểm chứng. Không gọi vòng huấn luyện. |

**Quy tắc trình bày bắt buộc.** Toàn bộ tệp `.py`, mã kiểm thử, cell code notebook và `.css` đều **không có chú thích (comment), docstring giải thích hay icon/emoji**. Lời giải thích đặt ở Markdown trong notebook và các tệp README. **Không import chéo** giữa `lab_1` với các bài lab khác (`lab_2`, `lab_3`, ...) hay `coursework`.

<a id="files"></a>

## 03. Cây thư mục đích và trách nhiệm từng tệp

Giữ nguyên các tệp README và `.gitkeep` hiện có. `output/` chỉ sinh khi chạy.

```text
src/lab/lab_1/
├── README.md
├── __init__.py
├── __tests__/
│   ├── .gitkeep
│   ├── README.md
│   └── test_lab1_flow.py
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
│   ├── notebook_lab1.ipynb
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

Giữ `__init__.py` để trống chỉ đánh dấu gói Python. Việc import `lab_1` không tự tải dữ liệu, không tạo thư mục và không chạy huấn luyện.

<a id="config"></a>

## 04. Cấu hình dùng chung (`config/`)

### 4.1. `config/paths.py`

Đường dẫn được tính từ chính vị trí của tệp `config/paths.py` để chạy đúng bất kể Terminal mở ở thư mục nào:

```python
import os
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parents[1]
ROOT = LAB_DIR.parents[2]
DATA_DIR = ROOT / ".data" / "lab" / "lab1"
NOTEBOOK_FILE = LAB_DIR / "notebook" / "notebook_lab1.ipynb"
DEFAULT_OUTPUT = LAB_DIR / "output"


def data_root():
    value = os.environ.get("DL_LAB1_DATA_DIR")
    if value is None:
        return DATA_DIR.resolve()
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        raise ValueError("DL_LAB1_DATA_DIR phải là đường dẫn tuyệt đối")
    return candidate.resolve()


def output_root():
    value = os.environ.get("DL_LAB1_OUTPUT_ROOT")
    if value is None:
        return DEFAULT_OUTPUT.resolve()
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        raise ValueError("DL_LAB1_OUTPUT_ROOT phải là đường dẫn tuyệt đối")
    return candidate.resolve()
```

Khi chạy test, dùng `monkeypatch.setenv` trước khi khởi động kernel hoặc gọi hàm để chuyển cả dữ liệu lẫn đầu ra vào `tmp_path`.

### 4.2. `config/settings.py`

Lưu toàn bộ cấu hình bằng `tuple` và `@dataclass(frozen=True)` để bảo đảm bất biến:

| Hằng số / Dataclass | Giá trị mặc định | Nơi dùng |
|---|---|---|
| `CLASS_NAMES` | `("T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot")` | P02, P06, vẽ lưới ảnh và ma trận nhầm lẫn |
| `INPUT_SHAPE` | `(1, 28, 28)` | Kiểm tra shape đầu vào ở `data.py` và `models.py` |
| `INPUT_DIM` | `784` | Số chiều đầu vào sau `Flatten` |
| `NUM_CLASSES` | `10` | Số nơ-ron tầng đầu ra |
| `NORM_MEAN`, `NORM_STD` | `(0.5,)`, `(0.5,)` | `transforms.Normalize` ở P02 và giải chuẩn hóa khi vẽ ảnh |
| `VAL_RATIO` | `0.2` | Tách 48.000 `train` / 12.000 `val` từ 60.000 mẫu gốc |
| `SEED` | `42` | Cố định chia tập, khởi tạo trọng số và xáo trộn batch |
| `BATCH_SIZE` | `64` | `DataLoader` cho `train`, `val`, `test` |
| `NUM_WORKERS` | `0` | Giữ ổn định trên Windows và tránh lỗi multiprocessing |
| `DEFAULT_EPOCHS` | `15` | Số epoch mặc định cho P04 và P05 |
| `BASELINE_SPEC` | `ExperimentSpec("EXP-00", (256, 128), "relu", 0.0, "adam", 1e-3, 0.0, 0.0, 15)` | P03, P04 (Baseline) |
| `EXPERIMENT_SPECS` | Tuple 5 `ExperimentSpec`: `EXP-00`, `EXP-01`, `EXP-02`, `EXP-03`, `EXP-04` | P05 (So sánh 5 cấu hình có kiểm soát) |
| `CORRECT_GRID_COUNT` | `10` | Lưới 2×5 ảnh dự đoán đúng ở P06 |
| `ERROR_GRID_COUNT` | `12` | Lưới 2×6 ảnh dự đoán sai tiêu biểu ở P06 |
| `PARITY_ATOL` | `1e-6` | Ngưỡng sai số tuyệt đối khi kiểm chứng lưu–tải checkpoint |

<a id="setup"></a>

## 05. Từ Terminal đến lần import đầu tiên

### 5.1. P00–P01 · Chuẩn bị tại thư mục gốc

Mở Terminal tại `TOTAL_LAB-PARACTICE_DEEP_LEARNING`. Nếu đã có `.venv` dùng được, chỉ kích hoạt lại.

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

Cài gói và đăng ký kernel `dl-lab1`:

```powershell
python -m pip install --upgrade pip
python -m pip install torch torchvision numpy matplotlib scikit-learn jupyterlab ipykernel pytest nbclient nbformat
python -m pip check
python -c "import sys, torch, torchvision, numpy, matplotlib, sklearn; print(sys.executable, torch.__version__, torchvision.__version__, torch.cuda.is_available())"
python -m ipykernel install --prefix "$env:VIRTUAL_ENV" --name dl-lab1 --display-name "Python 3 (DL Lab 1)"
python -m jupyterlab
```

Chọn kernel **Python 3 (DL Lab 1)**. Đối chiếu `sys.executable` trong cell C01 với Terminal.

### 5.2. Xác định vị trí import một lần ở đầu notebook

Thư mục cần thêm vào `sys.path` là **`ROOT/src/lab`**, nơi chứa package `lab_1`. Tìm ngược từ `Path.cwd()` theo tệp mốc để notebook chạy đúng dù mở từ gốc repo hay từ thư mục `notebook/`:

```python
import sys
from pathlib import Path

cwd = Path.cwd().resolve()
marker = Path("src/lab/lab_1/notebook/notebook_lab1.ipynb")
root = next((p for p in (cwd, *cwd.parents) if (p / marker).is_file()), None)
if root is None:
    raise FileNotFoundError("Mở notebook từ bên trong thư mục dự án")
package_parent = str(root / "src" / "lab")
if package_parent not in sys.path:
    sys.path.insert(0, package_parent)

from lab_1.config import paths, settings as cfg
```

Mọi import trong notebook và test đều dùng tiền tố `lab_1`. Không dùng `import *`.

<a id="functions"></a>

## 06. Giao diện hàm và quy tắc xử lý

### Quy ước dữ liệu chung

- Tensor ảnh đầu vào luôn có shape `[B, 1, 28, 28]` (hoặc `[B, 784]` khi đã duỗi phẳng), kiểu `torch.float32`, không chứa `NaN`/`Inf`.
- Tensor nhãn luôn có shape `[B]`, kiểu `torch.int64`, giá trị nguyên trong `0..9`.
- Không sửa trực tiếp tensor đầu vào hoặc trọng số đang dùng ngoài bước `optimizer.step()`.
- Kiểm tra tham số đầu vào trước khi khởi tạo hoặc tính toán: ném `ValueError` cho giá trị không hợp lệ (`batch_size <= 0`, `val_ratio` ngoài `(0, 1)`, `epochs <= 0`, `lr <= 0`, `dropout` ngoài `[0, 1)`, `hidden_dims` rỗng hoặc chứa số `<= 0`, `activation`/`optimizer` không hỗ trợ) và `TypeError` cho sai kiểu (không chấp nhận `bool` thay `int`).

### 6.1. `src/data.py`

| Hàm | Trách nhiệm và hợp đồng |
|---|---|
| `build_transforms(mean, std)` | Trả `transforms.Compose([ToTensor(), Normalize(mean, std)])`. |
| `split_train_val(targets, val_ratio, seed)` | Dùng `StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)`. Trả `(train_indices, val_indices)` là hai mảng `int64` không giao nhau. |
| `build_dataloaders(data_dir, batch_size, val_ratio, seed, num_workers, download=True)` | Tải FashionMNIST vào `data_dir`, tách `train`/`val` từ 60.000 mẫu gốc, giữ riêng 10.000 `test`. Dùng `torch.Generator().manual_seed(seed)` cho `train` DataLoader. Trả `DataBundle(train_loader, val_loader, test_loader, train_indices, val_indices, class_counts, raw_files)`. |
| `build_dataloaders_from_datasets(train_ds, test_ds, batch_size, val_ratio, seed, num_workers)` | Biến thể nhận sẵn đối tượng `Dataset` để unit test và integration test dùng `TensorDataset` tổng hợp mà không cần tải mạng. |
| `inventory_data_dir(data_dir)` | Quét tệp thực trong `data_dir` theo thứ tự POSIX ổn định, trả danh sách `(rel_path, size_bytes, sha256)` dùng đối chiếu toàn vẹn nguồn trước và sau lượt chạy. |

### 6.2. `src/models.py`

| Hàm / Lớp | Trách nhiệm và hợp đồng |
|---|---|
| `build_activation(name)` | Nhận `"relu"` → `nn.ReLU()`, `"tanh"` → `nn.Tanh()`, `"sigmoid"` → `nn.Sigmoid()`. Ném `ValueError` nếu tên lạ. |
| `FashionMLP(input_dim, hidden_dims, num_classes, activation, dropout)` | Kế thừa `nn.Module`. Dựng `nn.Flatten()` + chuỗi `Linear -> Activation -> Dropout(p)` (khi `p > 0`) + `Linear(last_hidden, num_classes)`. Không áp `Softmax` ở đầu ra. |
| `init_weights(model, activation)` | Khởi tạo `kaiming_uniform_` (nonlinearity `"relu"`) cho ReLU hoặc `xavier_uniform_` cho Tanh/Sigmoid; bias về `0.0`. |
| `count_parameters(model)` | Trả `(total_params, trainable_params)` kiểu `int`. |
| `model_layer_summary(model)` | Trả danh sách dict `(layer_name, layer_type, in_features, out_features, params)` để hiển thị bảng HTML. |

### 6.3. `src/trainer.py`

| Hàm | Trách nhiệm và hợp đồng |
|---|---|
| `seed_everything(seed)` | Khóa `random.seed`, `np.random.seed`, `torch.manual_seed`, `torch.cuda.manual_seed_all`; đặt `cudnn.deterministic = True`, `cudnn.benchmark = False`. |
| `resolve_device(prefer_cuda=True)` | Trả `torch.device("cuda")` nếu `prefer_cuda and torch.cuda.is_available()`, ngược lại `torch.device("cpu")`. |
| `build_optimizer(model, name, lr, weight_decay, momentum)` | Hỗ trợ `"adam"` (`torch.optim.Adam`) và `"sgd"` (`torch.optim.SGD`). Ném `ValueError` nếu tên lạ hoặc `lr <= 0`. |
| `train_one_epoch(model, loader, criterion, optimizer, device)` | Bật `model.train()`, thực hiện đủ 6 bước cập nhật trọng số, trả `(mean_loss, accuracy)` tính theo tổng mẫu thực tế (`total_loss / total_samples`). |
| `evaluate_loss_acc(model, loader, criterion, device)` | Bật `model.eval()` và `torch.no_grad()`, trả `(mean_loss, accuracy)` không tính gradient. |
| `train_model(model, train_loader, val_loader, spec, device, seed)` | Khóa seed, chạy `spec.epochs` vòng, theo dõi thời gian bằng `time.perf_counter_ns()`, sao chép `copy.deepcopy(model.state_dict())` mỗi khi `val_loss` tốt hơn. Trả `TrainResult(spec, history, best_state_dict, best_epoch, best_val_loss, best_val_acc, elapsed_sec)`. |
| `save_checkpoint(weights_path, meta_path, state_dict, spec, best_epoch, best_val_loss, best_val_acc)` | Lưu riêng `state_dict` vào tệp `.pt` bằng `torch.save(state_dict, weights_path)` và lưu metadata cấu hình vào tệp `.json` cạnh đó. |
| `load_checkpoint(weights_path, meta_path, device)` | Đọc metadata từ `.json`, khởi tạo `FashionMLP`, nạp trọng số an toàn bằng `torch.load(weights_path, map_location=device, weights_only=True)` và chuyển sang `eval()`. |
| `verify_checkpoint_parity(model_before, weights_path, meta_path, sample_batch, device, atol=1e-6)` | So sánh logits trước khi lưu và sau khi tải lại bằng `torch.allclose(..., atol=atol)`. Trả `(passed, max_abs_diff)`. |

### 6.4. `src/metrics.py`

| Hàm | Công thức / Xử lý |
|---|---|
| `predict_loader(model, loader, device)` | Bật `model.eval()` và `torch.no_grad()`, trả `(y_true, y_pred, y_prob)` kiểu `numpy.ndarray` (`int64`, `int64`, `float32` shape `[N, 10]`). |
| `compute_classification_metrics(y_true, y_pred, class_names)` | Tính `accuracy`, `macro_precision`, `macro_recall`, `macro_f1`, bảng `per_class` (10 dòng: `class_name`, `support`, `precision`, `recall`, `f1`) và `confusion_matrix` shape `(10, 10)` với `cm[true, pred]`. |
| `select_prediction_samples(images, y_true, y_pred, y_prob, correct_k=10, error_k=12)` | Tách nhóm dự đoán đúng (lấy đại diện trải đều 10 lớp nếu có) và nhóm dự đoán sai (sắp giảm dần theo xác suất dự đoán `max_prob` để thấy các ca nhầm tự tin nhất). |

### 6.5. `src/experiments.py`

| Hàm | Trách nhiệm và hợp đồng |
|---|---|
| `run_experiment_suite(train_loader, val_loader, specs, device, seed)` | Với mỗi `ExperimentSpec` trong `specs`, gọi `seed_everything(seed)` trước khi khởi tạo `FashionMLP` và `init_weights`, chạy `train_model`, thu gom bản ghi `(exp_id, hidden_dims, activation, dropout, optimizer, lr, weight_decay, total_params, best_epoch, final_train_acc, best_val_acc, best_val_loss, elapsed_sec)`. Chọn cấu hình thắng cuộc theo `best_val_acc` cao nhất (phá hòa theo `best_val_loss` thấp hơn). Không đụng tới `test_loader`. |

<a id="html"></a>

## 07. Thiết kế bảng HTML và lưới hình

- **`src/figures.py`**:
  - `denormalize_image(tensor_or_arr, mean=0.5, std=0.5)` → đưa ảnh về `[0, 1]` để hiển thị đúng độ sáng.
  - `plot_sample_grid(images, labels, class_names)` → lưới 2×5 ảnh mẫu FashionMNIST, ẩn trục, `cmap="gray"`, `vmin=0`, `vmax=1`.
  - `plot_baseline_curves(history)` → 2 biểu đồ cạnh nhau: Loss (`train` nét liền, `val` nét đứt) và Accuracy qua 15 epoch, đánh dấu mốc `best_epoch`.
  - `plot_experiments_curves(results_by_exp)` → so sánh đường cong `val_loss` và `val_acc` của cả 5 cấu hình `EXP-00..EXP-04` trên cùng trục tọa độ.
  - `plot_confusion_matrix(cm, class_names)` → heatmap 10×10 ghi rõ số đếm trong từng ô và nhãn trục `Nhãn thật (Hàng)` / `Nhãn dự đoán (Cột)`.
  - `plot_prediction_grid(samples, class_names, title, ncols=5)` → lưới ảnh dự đoán đúng hoặc sai, mỗi ô ghi rõ `T: <nhãn thật> | P: <nhãn đoán> (<xác suất>%)`.
  - Mọi hàm trả `matplotlib.figure.Figure`; notebook hiển thị rồi đóng figure (`plt.close(fig)`) sau khi lưu để tránh rò rỉ bộ nhớ.
- **`src/html_visualize/tables.py` & `theme.css`**:
  - `render_table(title, columns, rows)` escape toàn bộ giá trị bằng `html.escape(str(value), quote=True)`.
  - Toàn bộ selector CSS nằm trong lớp `.lab1-table`, không ảnh hưởng giao diện chung của JupyterLab.
  - Hỗ trợ 4 trạng thái chuẩn: `PASS`, `SKIP`, `FAIL`, `UNVERIFIED` (hiển thị cả màu lẫn nhãn chữ).

<a id="notebook"></a>

## 08. Kịch bản từng cell của `notebook_lab1.ipynb`

`M00` nêu đề bài và mục tiêu. `M01–M07` mở đầu từng pha bằng câu hỏi và điều cần quan sát. Mỗi mã `C` là một code cell có tag tương ứng. Khi thay đổi cấu hình, khởi động lại kernel và chạy từ `C01`.

| Pha | Cell | Yêu cầu và thao tác | Bằng chứng cần hiện |
|---|---|---|---|
| P00–P01 | C01 | Khởi tạo import `lab_1`, kiểm tra Python, PyTorch, thiết bị, mở `run_dir` và ghi manifest `RUNNING` | Bảng môi trường, kernel `dl-lab1`, `device`, `run_id` |
| P02 | C02 | Tải FashionMNIST, kiểm kê `.data/lab/lab1/`, tách 48k/12k/10k, tạo DataLoader | Bảng phân bố 10 lớp, xác nhận `Train ∩ Val = ∅`, shape batch |
| P02 | C03 | Vẽ lưới 2×5 ảnh mẫu cho 10 lớp FashionMNIST | Hình lưới 10 lớp mẫu |
| P03 | C04 | Khởi tạo `FashionMLP` baseline, kiểm tra forward shape và đếm tham số | Bảng kiến trúc từng tầng, tổng `235.146` tham số |
| P04 | C05 | Huấn luyện Baseline (`EXP-00`) 15 epoch | Bảng lịch sử từng epoch + biểu đồ Loss/Accuracy |
| P04 | C06 | Lưu `best_baseline.pt`, nạp lại vào model mới và kiểm chứng parity | Bảng trạng thái `PASS`, `max_abs_diff < 1e-6` |
| P05 | C07 | Chạy 5 cấu hình `EXP-00..EXP-04` trên cùng `train`/`val` | Bảng so sánh 5 cấu hình + đồ thị đối chiếu `val_loss`/`val_acc` |
| P06 | C08 | Đánh giá `EXP-00` và mô hình tốt nhất trên 10.000 ảnh `test` | Bảng Accuracy/Precision/Recall/F1 tổng và từng lớp |
| P06 | C09 | Vẽ ma trận nhầm lẫn 10×10 cho mô hình tốt nhất | Heatmap 10×10 rõ trục hàng/cột |
| P06 | C10 | Vẽ lưới 10 ảnh dự đoán đúng và 12 ảnh dự đoán sai tiêu biểu | Hai lưới ảnh + nhận xét cặp lớp hay nhầm |
| P07 | C11 | Lưu toàn bộ PNG, CSV, checkpoint và kiểm chứng đọc lại | Danh mục tệp xuất cùng trạng thái `PASS` |
| P07 | C12 | Đối chiếu lại kiểm kê `.data/lab/lab1/` trước/sau và chốt manifest `COMPLETED` | Bảng tổng kết 8 hạng mục đề bài và trạng thái nội bộ |

`M08` tổng kết dựa trên số liệu thực đo, so sánh Baseline với cấu hình tốt nhất và nêu hạn chế khi duỗi phẳng ảnh trong MLP (làm tiền đề cho CNN ở các lab sau). Không tự khẳng định `pytest` đạt trong notebook khi bộ test bên ngoài chưa chạy.

<a id="outputs"></a>

## 09. Xuất tệp và quản lý đầu ra (`src/export.py`)

### 9.1. Vòng đời lần chạy

1. `create_run_dir(root, protected_dirs)` chuẩn hóa đường dẫn thực (`resolve()`) trước khi tạo thư mục. Trong repository chỉ cho phép gốc xuất mặc định `LAB_DIR/output` không đi qua symlink ra ngoài. Khi test, override trỏ vào `tmp_path` nằm ngoài repository. Từ chối đích trùng, chứa hoặc nằm dưới `.data/lab/lab1`, `ROOT/.data` hoặc cây mã nguồn `src/`.
2. Tạo `run_id` theo thời gian UTC có microsecond kèm hậu tố ngẫu nhiên ngắn (`YYYYMMDDTHHMMSSffffffZ_<hex6>`), tạo thư mục bằng `mkdir(exist_ok=False)`. Mọi đường dẫn con là tương đối, không chứa `..`, kiểm tra đích sau `resolve()` nằm trong đúng `run_dir`.
3. `C01` ghi `manifest.json` với trạng thái `RUNNING` và snapshot tệp nguồn ban đầu. `C11` xuất ảnh/CSV/checkpoint. `C12` đối chiếu snapshot `.data/lab/lab1/` sau với trước theo tập đường dẫn và SHA-256; chỉ cập nhật `COMPLETED` qua tệp tạm rồi thay thế nguyên tử (`os.replace`) khi mọi kiểm tra đạt. Nếu phát sinh ngoại lệ, ghi `FAILED` kèm pha và lý do rồi ném lại lỗi.
4. Kiểm tra quy tắc Git từ gốc repo bằng `git check-ignore -v src/lab/lab_1/output/probe.png`. Không commit thư mục `output/`.

### 9.2. Hợp đồng tệp trong một run

| Đích trong `<run_id>/` | Nội dung và schema cột |
|---|---|
| `manifest.json` | `run_id`, `status`, `os`, `python_version`, `torch_version`, `torchvision_version`, `device`, `seed`, `config`, `data_before_sha256`, `data_after_sha256`, `selected_exp_id`, `parity_check`, `artifacts`, `checks` |
| `history_baseline.csv` | `epoch, train_loss, train_acc, val_loss, val_acc, elapsed_sec` (15 dòng) |
| `experiments.csv` | `exp_id, hidden_dims, activation, dropout, optimizer, lr, weight_decay, total_params, best_epoch, final_train_acc, best_val_acc, best_val_loss, elapsed_sec` (5 dòng) |
| `class_metrics.csv` | `model_tag, class_id, class_name, support, precision, recall, f1` (20 dòng cho Baseline và Best) |
| `test_summary.csv` | `model_tag, accuracy, macro_precision, macro_recall, macro_f1` (2 dòng) |
| `checkpoints/` | `best_baseline.pt`, `best_baseline.meta.json`, `best_selected.pt`, `best_selected.meta.json` |
| `figures/` | `sample_grid.png`, `baseline_curves.png`, `experiments_curves.png`, `confusion_matrix.png`, `correct_predictions.png`, `error_predictions.png` |

CSV dùng UTF-8, không ghi `NaN` hay `Inf`. Với `save_figure(fig, path)`, mở lại ảnh bằng Pillow để xác nhận tệp đọc được và có kích thước dương (`W > 0, H > 0`).

<a id="tests"></a>

## 10. Kế hoạch kiểm thử 4 tầng

### 10.1. Ca kiểm thử và giá trị kỳ vọng

| Nhóm và tệp | Ca bắt buộc và giá trị kỳ vọng |
|---|---|
| `config/__tests__/test_config.py` | Đổi `cwd`, override `DL_LAB1_DATA_DIR`/`DL_LAB1_OUTPUT_ROOT` sau khi import bằng `monkeypatch` + `tmp_path`, chặn đường dẫn tương đối (`ValueError`), xác nhận đủ 10 `CLASS_NAMES` và 5 `EXPERIMENT_SPECS`. |
| `src/__tests__/test_data.py` | `split_train_val` trên 200 nhãn cân bằng trả đúng 160 `train` / 40 `val`, giao bằng rỗng, mỗi lớp đúng 16/4; `build_dataloaders_from_datasets` trả batch shape `[B, 1, 28, 28]` và `inventory_data_dir` phát hiện thay đổi SHA-256 khi sửa tệp tạm. |
| `src/__tests__/test_models.py` | `FashionMLP` nhận `[4, 1, 28, 28]` và `[4, 784]` đều trả `[4, 10]` hữu hạn; cấu hình `(256, 128)` có đúng `235.146` tham số; `(64,)` có đúng `50.890` tham số; ném `ValueError` với `hidden_dims=()`, `dropout=1.0`, `activation="unknown"`. |
| `src/__tests__/test_trainer.py` | Khóa seed cho hai lần khởi tạo ra trọng số giống hệt nhau; huấn luyện 5 bước trên 1 mini-batch tổng hợp làm loss giảm rõ rệt; `save_checkpoint` + `verify_checkpoint_parity` đạt `PASS` với `max_abs_diff < 1e-6`. |
| `src/__tests__/test_metrics.py` | Dự đoán hoàn hảo cho `accuracy = macro_f1 = 1.0`; dự đoán lệch cố định kiểm chứng đúng trục `cm[true, pred]`; `select_prediction_samples` sắp xếp mẫu sai theo độ tự tin giảm dần. |
| `src/__tests__/test_experiments.py` | Chạy `run_experiment_suite` trên `TensorDataset` giả lập nhỏ 2 epoch, xác nhận trả đủ 5 mã `EXP-00..EXP-04` và chọn đúng cấu hình có `best_val_acc` cao nhất. |
| `src/__tests__/test_export.py` | Dùng `tmp_path`, chặn thoát thư mục (`..`), chặn ghi vào `.data` hoặc thư mục nguồn, chặn ghi đè `run_id` trùng, xác minh `manifest.json` cập nhật từ `RUNNING` sang `COMPLETED` và đọc lại được CSV/PNG. |
| `src/__tests__/test_visuals.py` | Kiểm tra các hàm `figures.py` trả `Figure` hợp lệ rồi đóng sạch; `render_table` escape an toàn `<script>` và hiển thị đủ 4 trạng thái `PASS/SKIP/FAIL/UNVERIFIED`. |
| `notebook/__tests__/test_notebook.py` | `nbformat.validate` v4, tag `C01–C12` duy nhất và đúng thứ tự, AST hợp lệ, import qua `lab_1`, không wildcard; dùng `tokenize` và AST xác nhận **0 comment / 0 docstring giải thích / 0 icon** trong toàn bộ `.py`, code cell và `.css`. |
| `notebook/__tests__/test_run_notebook.py` | Đọc notebook vào bộ nhớ, xóa output cũ trong bản thử, chạy bằng `NotebookClient` (`kernel_name="dl-lab1"`, `allow_errors=False`, timeout hữu hạn) với `DL_LAB1_DATA_DIR`, `DL_LAB1_OUTPUT_ROOT` và cờ smoke test trỏ vào `tmp_path`. Kiểm tra mọi cell đều chạy và `manifest.json` chốt `COMPLETED`. |
| `__tests__/test_lab1_flow.py` | Chạy tích hợp xuyên suốt trên dữ liệu tổng hợp nhỏ, đối chiếu đủ CSV, PNG, `.pt`, `manifest.json`, dữ liệu nguồn không đổi và hai lần chạy sinh hai `run_id` khác nhau. |

### 10.2. Chạy và báo cáo

Từ gốc repository, chạy thu thập và thực thi tường minh đủ 4 thư mục test:

```powershell
python -m pytest -o pythonpath=src/lab --import-mode=importlib --collect-only -q src/lab/lab_1/config/__tests__ src/lab/lab_1/src/__tests__ src/lab/lab_1/notebook/__tests__ src/lab/lab_1/__tests__
python -m pytest -o pythonpath=src/lab --import-mode=importlib -ra src/lab/lab_1/config/__tests__ src/lab/lab_1/src/__tests__ src/lab/lab_1/notebook/__tests__ src/lab/lab_1/__tests__
```

Kiểm tra đủ 4 nhóm đều được thu thập, không có test bắt buộc nào bị bỏ qua. Sau đó chạy **Restart Kernel and Run All Cells** trên FashionMNIST thật không đặt override và ghi rõ hệ điều hành cùng thiết bị (CPU/CUDA) đã chạy.

<a id="delivery"></a>

## 11. Thứ tự triển khai tuần tự

Chỉ bắt đầu viết mã sau khi hai tài liệu kế hoạch đã được thống nhất. Hoàn thành và chạy xanh test từng bước trước khi sang bước tiếp theo:

1. **IMP-00:** Tạo package `lab_1`, `config/paths.py`, `config/settings.py` và `test_config.py`. Xác nhận import từ gốc và từ thư mục `notebook/`.
2. **IMP-01:** Triển khai `src/data.py` và `test_data.py`.
3. **IMP-02:** Triển khai `src/models.py` và `test_models.py`.
4. **IMP-03:** Triển khai `src/metrics.py` và `test_metrics.py`.
5. **IMP-04:** Triển khai `src/trainer.py` (gồm lưu/tải và kiểm chứng parity) và `test_trainer.py`.
6. **IMP-05:** Triển khai `src/experiments.py` và `test_experiments.py`.
7. **IMP-06:** Triển khai `src/figures.py`, `src/html_visualize/` và `test_visuals.py`.
8. **IMP-07:** Triển khai `src/export.py` và `test_export.py`. Xác minh vòng đời `RUNNING → COMPLETED` trong `tmp_path`.
9. **IMP-08:** Ghép `notebook/notebook_lab1.ipynb` (`M00–M08`, `C01–C12`), viết `test_notebook.py`, `test_run_notebook.py` và `test_lab1_flow.py`.
10. **IMP-09:** Chạy toàn bộ bộ test 4 tầng, chạy sạch notebook trên FashionMNIST thật, kiểm tra `git check-ignore` cho `output/`, cập nhật `src/lab/lab_1/README.md` và lưu notebook kèm kết quả.

**Điều kiện bàn giao**

- [ ] Đủ toàn bộ yêu cầu bắt buộc và 3 yêu cầu mở rộng của Thực hành 1 (Chương 2) từ `C01` đến `C12`.
- [ ] Lưu và tải lại `best_baseline.pt` đạt `max_abs_diff < 1e-6`.
- [ ] Đủ 5 cấu hình `EXP-00..EXP-04` trên cùng tập `val`, ma trận nhầm lẫn 10×10 và hai lưới ảnh dự đoán đúng/sai trên 10.000 ảnh `test`.
- [ ] Bốn tầng kiểm thử `pytest` đạt xanh và notebook chạy sạch trên dữ liệu thật.
- [ ] 0 comment, 0 docstring giải thích, 0 icon/emoji trong mã nguồn, test, CSS và code cell notebook.

<a id="refs"></a>

## 12. Tài liệu chính thức để tra cứu

| Nội dung | Nguồn |
|---|---|
| Phạm vi & đề bài | Chương 2 (`Chapter 2 - MANG NO-RON NHAN TAO (VI).pdf`, Slide 18–19) và `plan_overview_lab1.md` |
| Quy ước repository | Đối chiếu `README.md`, `.agents/rules/` và `docs/rule_for_human&AI/` trong repository |
| Cơ chế import & kiểm thử | [pytest import modes](https://docs.pytest.org/en/stable/explanation/pythonpath.html) · [nbclient](https://nbclient.readthedocs.io/en/latest/client.html) |
| Thư viện chính | [PyTorch Docs](https://pytorch.org/docs/stable/) · [torchvision Docs](https://pytorch.org/vision/stable/) · [NumPy Docs](https://numpy.org/doc/stable/) · [scikit-learn Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html) · [Matplotlib Docs](https://matplotlib.org/stable/) |
