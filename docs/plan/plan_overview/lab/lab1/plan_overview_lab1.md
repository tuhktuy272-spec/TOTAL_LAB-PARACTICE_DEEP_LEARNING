# Lab 1 · Phân loại ảnh FashionMNIST bằng PyTorch

**DEEP_LEARNING · Plan Overview · V1.0 · 28/12/2026**

**Kết quả cần đạt** là một notebook chạy lại được từ đầu trên Windows và macOS. Người xem thấy trọn vẹn quy trình cơ bản của PyTorch trên bộ dữ liệu FashionMNIST: Tensor, `Dataset`/`DataLoader`, `Transforms`, xây dựng mạng nơ-ron nhiều lớp (MLP), vòng lặp huấn luyện (`Autograd` + lan truyền ngược), đánh giá độ chính xác trên tập kiểm tra, lưu và tải lại trọng số kiểm chứng độ khớp, kèm thử nghiệm thay đổi kiến trúc/siêu tham số, biểu đồ hàm mất mát và lưới ảnh so sánh nhãn dự đoán với nhãn thật.

Đề bài (Thực hành 1 · Chương 2) yêu cầu thực hiện trọn vẹn các bước cơ bản của PyTorch trên FashionMNIST cùng ba yêu cầu mở rộng (đổi kiến trúc/siêu tham số, vẽ biểu đồ loss, hiển thị ảnh so sánh nhãn). Các kịch bản thử nghiệm 5 cấu hình, vòng đời xuất tệp và bộ kiểm thử 4 tầng là quy chuẩn thực hành của nhóm. **Plan Detail** phụ trách tổ chức module, giao diện hàm, bảng HTML và kịch bản từng cell.

**Cách đọc kết quả.** Với mỗi pha, trình bày rõ mục tiêu, đầu vào, cấu hình, đầu ra đo được và nhận xét bám số liệu. Không viết sẵn kết quả dự đoán hay con số độ chính xác trước khi chạy thật.

[5W1H](#scope) · [Môi trường & dữ liệu](#setup) · [Dữ liệu & Transform](#data) · [Kiến trúc MLP](#model) · [Huấn luyện & lưu tải](#train) · [Thử nghiệm siêu tham số](#tuning) · [Đánh giá & hiển thị](#eval) · [Nghiệm thu](#verify) · [Tra lỗi](#trouble) · [Tài liệu](#sources)

<a id="scope"></a>

## 01. Tổng quan theo 5W1H

| Câu hỏi | Trả lời cho Lab 1 |
|---|---|
| **What · Làm gì?** | Tải FashionMNIST, áp dụng `transforms`, xây dựng mạng nơ-ron MLP bằng PyTorch, viết vòng lặp huấn luyện (forward, loss, backward, update), đánh giá độ chính xác, lưu và tải lại mô hình kiểm chứng, thử nghiệm thay đổi kiến trúc/siêu tham số, vẽ biểu đồ loss và hiển thị ảnh đối chiếu nhãn dự đoán với nhãn thật. |
| **Why · Vì sao?** | Nắm chắc 7 thành phần cốt lõi của PyTorch (Tensor, Dataset/DataLoader, Transforms, `nn.Module`, Autograd, Optimization Loop, Save/Load) và hiểu trực quan ưu, nhược điểm khi duỗi phẳng ảnh 28×28 thành vector 784 chiều đưa vào MLP. |
| **Who · Ai làm?** | Sinh viên thực hiện kế hoạch, chạy thử nghiệm, đọc biểu đồ và giải thích kết quả. Giảng viên hoặc thành viên khác có thể chạy lại notebook từ kernel sạch, đối chiếu biểu đồ, lưới ảnh và bảng số liệu. |
| **Where · Ở đâu?** | Terminal (Windows PowerShell hoặc macOS/Linux) để tạo môi trường ảo `.venv` và chạy kiểm thử `pytest`. Notebook chạy trong JupyterLab hoặc VS Code; dữ liệu FashionMNIST lưu cục bộ tại `.data/lab/lab1/`. |
| **When · Thứ tự nào?** | P00–P01 chuẩn bị môi trường, P02 tải dữ liệu & tạo DataLoader, P03 xây dựng kiến trúc MLP, P04 huấn luyện + kiểm chứng + lưu/tải mô hình, P05 thử nghiệm thay đổi kiến trúc & siêu tham số, P06 đánh giá trên tập test + biểu đồ loss + lưới ảnh dự đoán, P07 xuất kết quả và chạy lại toàn bộ. |
| **How · Bằng cách nào?** | Dùng PyTorch (`torch`, `torchvision`) cho dữ liệu, mô hình và vòng lặp huấn luyện; NumPy và scikit-learn cho chia tập và chỉ số phân loại; Matplotlib cho biểu đồ và lưới ảnh; pytest và nbclient cho kiểm thử tự động. |

### Đối chiếu với đề bài (Thực hành 1 · Chương 2)

| Yêu cầu | Giai đoạn | Bằng chứng cần có |
|---|---|---|
| Chuẩn bị của nhóm | P00–P01 | Đường dẫn Python, kernel `dl-lab1`, phiên bản `torch`/`torchvision`, thiết bị CPU/CUDA và kết quả `pip check`. |
| 1. Tải bộ dữ liệu FashionMNIST | P02 | Số lượng mẫu thực tế (60.000 gốc + 10.000 test), danh sách tệp gốc trong `.data/lab/lab1/` và lưới 10 ảnh mẫu. |
| 2. Áp dụng phép biến đổi (`transforms`) & `DataLoader` | P02 | Shape tensor `[64, 1, 28, 28]`, kiểu `float32`, khoảng giá trị sau chuẩn hóa `[-1.0, 1.0]` và bảng phân bố 10 lớp. |
| 3. Xây dựng một mạng nơ-ron (MLP) | P03 | Cấu trúc `FashionMLP`, bảng kích thước từng tầng, tổng số tham số (`235.146`) và kiểm tra logits `[B, 10]`. |
| 4. Viết vòng lặp huấn luyện (`Autograd`, `Backpropagation`) | P04 | Bảng lịch sử `train_loss`, `val_loss`, `train_acc`, `val_acc` qua từng epoch và thời gian chạy. |
| 5. Đánh giá độ chính xác của mô hình | P04, P06 | Bảng Accuracy, Precision, Recall, F1 theo từng lớp và ma trận nhầm lẫn 10×10 trên tập `test`. |
| 6. Lưu mô hình và tải lại để kiểm tra | P04 | Tệp `.pt` (`state_dict`), đối chiếu dự đoán trước khi lưu và sau khi nạp lại trên cùng batch (`max_abs_diff < 1e-6`). |
| 7. Yêu cầu thêm: Thử thay đổi kiến trúc & siêu tham số | P05 | Bảng so sánh 5 cấu hình (`EXP-00..EXP-04`) trên cùng tập `val`, mỗi lượt chỉ đổi 1 yếu tố. |
| 8. Yêu cầu thêm: Biểu đồ loss & ảnh so sánh nhãn | P05–P06 | Biểu đồ đường cong loss/accuracy qua các epoch và lưới ảnh đối chiếu nhãn dự đoán với nhãn thật (đúng & sai). |

### Theo dõi một mẫu ảnh từ đầu đến cuối

**Luồng dữ liệu chính** bắt đầu từ bộ FashionMNIST gồm 60.000 ảnh huấn luyện và 10.000 ảnh kiểm tra (ảnh xám `28 × 28`, 10 lớp trang phục). Tập 60.000 ảnh huấn luyện được tách cố định theo seed `42` thành **48.000 ảnh `train` (80%)** và **12.000 ảnh `val` (20%)**. Tập `10.000 test` giữ riêng và chỉ chấm điểm ở P06 sau khi đã chọn xong cấu hình tốt nhất ở P05.

**Một ảnh mẫu đi qua toàn bộ đường ống** theo thứ tự: ảnh PIL `28 × 28` (giá trị `0..255`) → `ToTensor()` về `[1, 28, 28]` (`float32`, `[0, 1]`) → `Normalize((0.5,), (0.5,))` về `[-1, 1]` → `nn.Flatten()` thành vector 784 chiều → các lớp ẩn `Linear + Activation` → 10 điểm logit cho `CrossEntropyLoss`.

| Tập dữ liệu | Số mẫu | Vai trò trong Lab 1 |
|---|---:|---|
| `train` (tách từ 60.000 gốc) | 48.000 | Cập nhật trọng số trong vòng lặp huấn luyện (`shuffle=True`) |
| `val` (tách từ 60.000 gốc) | 12.000 | Theo dõi overfitting, chọn checkpoint tốt nhất và so sánh 5 cấu hình |
| `test` (chính thức) | 10.000 | Đánh giá cuối cùng Baseline và cấu hình tốt nhất, vẽ ma trận nhầm lẫn và lưới ảnh |

<a id="setup"></a>

## 02. P00–P01 · Từ Terminal đến notebook

### P00 · Chọn đúng thư mục và tạo môi trường

| 5W1H | Quyết định |
|---|---|
| What / Why | Kiểm tra Python 3 và tạo môi trường ảo `.venv` riêng tại gốc dự án để tránh xung đột thư viện với Python hệ thống. |
| Who / Where | Sinh viên thực hiện trong Terminal (Windows PowerShell hoặc macOS/Linux) tại `TOTAL_LAB-PARACTICE_DEEP_LEARNING`. |
| When / How | Thực hiện trước khi cài gói. Chạy từng khối lệnh và dừng lại ngay nếu có lỗi. |

**Bước 1.** Mở Terminal tại thư mục gốc của dự án và kiểm tra phiên bản Python (khuyến nghị Python 3.10–3.12).

Windows PowerShell

```powershell
Set-Location -LiteralPath "TOTAL_LAB-PARACTICE_DEEP_LEARNING"
Get-Location
py -3 --version
```

macOS hoặc Linux

```bash
cd "TOTAL_LAB-PARACTICE_DEEP_LEARNING"
pwd
python3 --version
```

**Bước 2.** Tạo môi trường `.venv` tại thư mục dự án và kích hoạt. Nếu `.venv` đã tồn tại và chạy bình thường, bỏ qua lệnh tạo mới và chỉ kích hoạt lại.

Windows PowerShell

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -c "import sys; print(sys.executable); print(sys.prefix); assert sys.prefix != sys.base_prefix"
```

macOS hoặc Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -c "import sys; print(sys.executable); print(sys.prefix); assert sys.prefix != sys.base_prefix"
```

**Đạt P00** khi `sys.prefix` trỏ đúng vào `.venv` nằm trong thư mục dự án và `python -m pip --version` thuộc đúng môi trường này.

### P01 · Cài PyTorch, thư viện hỗ trợ và đăng ký kernel

| 5W1H | Quyết định |
|---|---|
| What / Why | Cài đặt các thư viện cần thiết và gắn JupyterLab/VS Code với đúng trình thông dịch trong `.venv`. |
| Who / Where | Terminal đã kích hoạt `.venv`, sau đó xác nhận thêm 1 lần ở cell đầu tiên của notebook. |
| When / How | Sau P00, trước mọi thao tác tải dữ liệu hay huấn luyện. |

**Bước 3.** Nâng cấp `pip`, cài thư viện và kiểm tra phụ thuộc.

```powershell
python -m pip install --upgrade pip
python -m pip install torch torchvision numpy matplotlib scikit-learn jupyterlab ipykernel pytest nbclient nbformat
python -m pip check
python -c "import torch, torchvision, numpy, matplotlib, sklearn; print('PyTorch', torch.__version__, 'CUDA:', torch.cuda.is_available())"
```

| Tên gói khi cài | Tên import | Công dụng trong Lab 1 |
|---|---|---|
| `torch` | `torch` | Tensor, xây dựng mạng `nn.Module`, `Autograd`, `CrossEntropyLoss`, optimizer và lưu/tải checkpoint. |
| `torchvision` | `torchvision` | Tải bộ FashionMNIST và áp dụng `transforms`. |
| `numpy` | `numpy` | Thao tác mảng kết quả, kiểm tra sai khác và thống kê. |
| `scikit-learn` | `sklearn` | Chia tập phân tầng `train`/`val` và tính Precision, Recall, F1, Confusion Matrix. |
| `matplotlib` | `matplotlib.pyplot` | Vẽ đường cong loss/accuracy, ma trận nhầm lẫn và lưới ảnh dự đoán. |
| `jupyterlab`, `ipykernel` | JupyterLab & kernel | Mở và thực thi `notebook_lab1.ipynb`. |
| `pytest`, `nbclient`, `nbformat` | Kiểm thử | Chạy bộ kiểm thử 4 tầng và xác minh notebook chạy sạch từ kernel mới. |

**Bước 4.** Đăng ký kernel `dl-lab1` trong `.venv` và khởi động JupyterLab.

```powershell
python -m ipykernel install --prefix "$env:VIRTUAL_ENV" --name dl-lab1 --display-name "Python 3 (DL Lab 1)"
jupyter kernelspec list
jupyter lab
```

*(Trên macOS/Linux thay `"$env:VIRTUAL_ENV"` bằng `"$VIRTUAL_ENV"`. Nếu dùng VS Code, chọn trực tiếp môi trường `.venv` ở góc trên bên phải notebook.)*

**Bước 5.** Dùng một cell kiểm tra ở đầu notebook (`C01`) để phát hiện sớm nếu chọn nhầm kernel hoặc sai đường dẫn dữ liệu. Đây là cell xác nhận môi trường duy nhất trong kế hoạch.

```python
from pathlib import Path
import hashlib
import platform
import sys
import torch
import torchvision
import numpy as np
import matplotlib

cwd = Path.cwd().resolve()
rel = Path(".data/lab/lab1")
root = next((p for p in (cwd, *cwd.parents) if (p / rel).is_dir()), None)
if root is None:
    raise FileNotFoundError(f"Không tìm thấy {rel} từ {cwd}")
data_dir = root / rel

def inventory():
    return {
        p.relative_to(data_dir).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(data_dir.rglob("*")) if p.is_file() and p.name != ".gitkeep"
    }

before = inventory()
print(platform.platform(), sys.executable, sys.version)
print("PyTorch", torch.__version__, "torchvision", torchvision.__version__, "CUDA:", torch.cuda.is_available())
print(data_dir, len(before), list(before.keys()))
```

Lưu `before` vào `manifest.json` của lần chạy trước khi xử lý. Nếu chưa có 4 tệp `.gz` của FashionMNIST, `download=True` ở P02 sẽ tải về rồi mới chốt snapshot gốc.

**Đạt P01** khi import thành công, `pip check` sạch, kernel đúng `dl-lab1` và đã xác định được `data_dir` từ thư mục gốc hoặc thư mục notebook.

<a id="data"></a>

## 03. P02 · Tải FashionMNIST, áp dụng Transforms và tạo DataLoader

| 5W1H | Quyết định |
|---|---|
| What / Why | Tải FashionMNIST về `.data/lab/lab1/`, kiểm kê kích thước/nhãn, chia `train`/`val` cố định và đóng gói thành `DataLoader`. |
| Who / Where | Gọi từ notebook thông qua `src/data.py`. Dữ liệu gốc trong `.data/lab/lab1/` chỉ đọc sau khi tải. |
| When / How | Sau P01, trước khi khởi tạo mô hình. |

**Bước 6.** Tải `torchvision.datasets.FashionMNIST(root=data_root, train=True/False, download=True)` và kiểm kê các tệp nén/nhị phân trong `FashionMNIST/raw/`. Xác nhận đúng 60.000 ảnh gốc và 10.000 ảnh test, mỗi ảnh `28 × 28` kiểu `uint8`.

**Bước 7.** Tách 60.000 ảnh huấn luyện bằng chia phân tầng (`StratifiedShuffleSplit`, `val_ratio=0.2`, `seed=42`) thành 48.000 `train` và 12.000 `val`. Kiểm tra giao giữa tập chỉ số `train` và `val` bằng rỗng và số mẫu mỗi lớp cân bằng (4.800 `train`, 1.200 `val`, 1.000 `test`).

| Nhãn | Tên lớp FashionMNIST | Nhãn | Tên lớp FashionMNIST |
|---:|---|---:|---|
| 0 | T-shirt/top | 5 | Sandal |
| 1 | Trouser | 6 | Shirt |
| 2 | Pullover | 7 | Sneaker |
| 3 | Dress | 8 | Bag |
| 4 | Coat | 9 | Ankle boot |

**Bước 8.** Áp dụng chuỗi `transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])` và tạo `DataLoader` (`batch_size=64`, `shuffle=True` cho `train`, `shuffle=False` cho `val` và `test`, `num_workers=0` để ổn định trên Windows). Lấy ra 1 batch đầu tiên để kiểm tra `shape == (64, 1, 28, 28)`, `dtype == torch.float32`, giá trị nằm trong `[-1.0, 1.0]`, đồng thời vẽ lưới 2×5 ảnh mẫu cho 10 lớp. Kiểm chứng mốc biên số học: pixel gốc `0` sau biến đổi phải cho `-1.0`, pixel gốc `255` phải cho `+1.0`.

**Quy ước dữ liệu**

| Đối tượng | Quy ước |
|---|---|
| Tensor ảnh đầu vào | Shape `[B, 1, 28, 28]`, `torch.float32`, dải giá trị `[-1.0, 1.0]` sau `Normalize((0.5,), (0.5,))`. Không chứa `NaN`/`Inf`. |
| Tensor nhãn | Shape `[B]`, `torch.int64`, giá trị nguyên từ `0` đến `9`. |
| Hiển thị ảnh | Giải chuẩn hóa ngược `img * 0.5 + 0.5` về `[0, 1]` rồi vẽ bằng `imshow(..., cmap="gray", vmin=0, vmax=1)`. |
| Bảo toàn nguồn | Thư mục `.data/lab/lab1/FashionMNIST/raw/` là chỉ đọc sau khi tải; đối chiếu SHA-256 trước và sau lượt chạy. |

**Điều cần quan sát:** Các lớp áo (`T-shirt/top`, `Pullover`, `Coat`, `Shirt`) có hình dáng tổng thể khá giống nhau ở độ phân giải `28 × 28`, nên dự kiến sẽ là nhóm dễ gây nhầm lẫn nhất khi dùng MLP.

**Đạt P02** khi có bảng số lượng mẫu theo từng lớp, kiểm tra batch shape/dtype đạt yêu cầu và lưới 10 ảnh mẫu hiển thị rõ.

<a id="model"></a>

## 04. P03 · Xây dựng kiến trúc mạng nơ-ron MLP bằng `torch.nn.Module`

| 5W1H | Quyết định |
|---|---|
| What / Why | Xây dựng mạng MLP nền tảng (`784 -> 256 -> 128 -> 10`) kế thừa `torch.nn.Module` để làm mốc so sánh cho toàn bài. |
| Who / Where | Khai báo `FashionMLP` trong `src/models.py`, khởi tạo và kiểm tra trực tiếp trong notebook. |
| When / How | Sau P02, trước vòng lặp huấn luyện. |

**Bước 9.** Định nghĩa `FashionMLP(input_dim=784, hidden_dims=(256, 128), num_classes=10, activation="relu", dropout=0.0)` với các tầng nối tiếp:

| Tầng | Phép toán | Kích thước đầu ra | Số tham số (Weight + Bias) |
|---|---|---|---:|
| Flatten | `nn.Flatten()` | `[B, 784]` | 0 |
| Hidden 1 | `nn.Linear(784, 256)` + `ReLU` | `[B, 256]` | 784 × 256 + 256 = 200.960 |
| Hidden 2 | `nn.Linear(256, 128)` + `ReLU` | `[B, 128]` | 256 × 128 + 128 = 32.896 |
| Output | `nn.Linear(128, 10)` | `[B, 10]` | 128 × 10 + 10 = 1.290 |
| **Tổng cộng** | | | **235.146** |

**Bước 10.** Không đặt `nn.Softmax` ở tầng cuối vì `nn.CrossEntropyLoss` của PyTorch tự tính `LogSoftmax + NLLLoss` ổn định số học hơn. Chỉ áp `torch.softmax(logits, dim=1)` khi cần hiển thị xác suất dự đoán.

**Bước 11.** Chạy thử một batch `[64, 1, 28, 28]` qua mô hình ở chế độ `torch.no_grad()`, xác nhận đầu ra có shape `[64, 10]`, `dtype == float32` và không chứa `NaN`/`Inf`. Kiểm chứng mốc trước khi huấn luyện (epoch 0): trên 10 lớp cân bằng, loss khởi đầu kỳ vọng quanh $\ln(10) \approx 2.30$ và độ chính xác quanh `10%`; tổng xác suất `torch.softmax(logits, dim=1)` từng hàng phải bằng `1.0` trong sai số `1e-5`.

> [!WARNING]
> **Lưu ý dễ nhầm:** Không đặt `nn.Softmax` ở tầng cuối khi dùng `nn.CrossEntropyLoss` (sẽ làm áp Softmax hai lần và triệt tiêu gradient). Luôn gọi `optimizer.zero_grad()` đầu mỗi batch và chuyển `model.eval()` trước khi đánh giá để tắt `Dropout`.

**Đạt P03** khi bảng kiến trúc khớp đúng `235.146` tham số và lượt forward thử nghiệm không có lỗi.

<a id="train"></a>

## 05. P04 · Vòng lặp huấn luyện, kiểm chứng và lưu/tải mô hình

| 5W1H | Quyết định |
|---|---|
| What / Why | Huấn luyện `FashionMLP` baseline bằng quy trình 6 bước chuẩn của PyTorch, theo dõi `val` sau mỗi epoch, lưu trọng số tốt nhất và xác minh tải lại khớp hoàn toàn. |
| Who / Where | `src/trainer.py`; tệp checkpoint lưu tại `src/lab/lab_1/output/<run_id>/checkpoints/best_baseline.pt`. |
| When / How | Sau P03. Chạy 15 epoch với `Adam(lr=1e-3)`, `CrossEntropyLoss`, `batch_size=64`, seed `42`. |

**Bước 12.** Thực thi vòng lặp huấn luyện theo đúng 6 bước cho từng batch trong mỗi epoch:
1. Đưa `images`, `labels` sang `device` (`cuda` hoặc `cpu`).
2. Gọi `optimizer.zero_grad()` để xóa gradient tích lũy từ batch trước.
3. Lan truyền xuôi `logits = model(images)`.
4. Tính sai số `loss = criterion(logits, labels)`.
5. Lan truyền ngược `loss.backward()`.
6. Cập nhật trọng số `optimizer.step()`.

Sau mỗi epoch huấn luyện (`model.train()`), chuyển sang `model.eval()` kết hợp `torch.no_grad()` để tính `val_loss` và `val_acc` trên 12.000 ảnh `val`. Lưu lại `state_dict` mỗi khi `val_loss` đạt mức thấp nhất mới.

**Bước 13.** Lưu bản trọng số tốt nhất (`best_baseline.pt`) gồm `state_dict`, `model_config`, `best_epoch`, `best_val_loss`, `best_val_acc`. Khởi tạo một đối tượng `FashionMLP` mới hoàn toàn, nạp lại bằng `load_state_dict`, chuyển sang `model.eval()` và đối chiếu đầu ra trên cùng một batch kiểm chứng. Xác nhận `max_abs_diff = (logits_before - logits_after).abs().max().item() < 1e-6`.

**Điều cần quan sát:** Đường cong `train_loss` giảm đều qua các epoch; khoảng cách giữa `train_acc` và `val_acc` ở các epoch cuối cho thấy mức độ bắt đầu học vẹt (overfitting) của MLP khi chưa có Dropout hay Weight Decay.

**Đạt P04** khi có đủ bảng lịch sử 15 epoch, tệp `best_baseline.pt` tồn tại và bài kiểm tra lưu–tải đạt `PASS` (`max_abs_diff < 1e-6`).

<a id="tuning"></a>

## 06. P05 · Thử nghiệm thay đổi kiến trúc và siêu tham số

| 5W1H | Quyết định |
|---|---|
| What / Why | Đáp ứng yêu cầu mở rộng của Thực hành 1: thay đổi kiến trúc mạng và siêu tham số có kiểm soát (mỗi lượt chỉ đổi **1 yếu tố** so với Baseline) để quan sát rõ tác động. |
| Who / Where | `src/experiments.py`; toàn bộ 5 cấu hình chạy trên cùng tập `train`/`val` và cùng seed `42`. |
| When / How | Sau P04. Chọn cấu hình tốt nhất dựa trên `best_val_acc` (phá hòa theo `best_val_loss` nhỏ hơn). |

| Mã thử nghiệm | Kiến trúc `hidden_dims` | Activation | Dropout | Optimizer & LR | Weight Decay | Yếu tố khảo sát |
|---|---|---|---|---|---:|---|
| `EXP-00` (Baseline) | `(256, 128)` | `relu` | `0.0` | `Adam (1e-3)` | `0.0` | Mốc chuẩn ban đầu |
| `EXP-01` (Nông) | `(64,)` | `relu` | `0.0` | `Adam (1e-3)` | `0.0` | Giảm sức chứa mạng |
| `EXP-02` (Sâu + Reg) | `(512, 256, 128)` | `relu` | `0.2` | `Adam (1e-3)` | `1e-4` | Tăng chiều sâu + Dropout & L2 |
| `EXP-03` (Tanh) | `(256, 128)` | `tanh` | `0.0` | `Adam (1e-3)` | `0.0` | So sánh `Tanh` với `ReLU` |
| `EXP-04` (SGD) | `(256, 128)` | `relu` | `0.0` | `SGD (1e-2, m=0.9)` | `0.0` | So sánh `SGD + Momentum` với `Adam` |

Mẫu bảng kết quả ghi nhận sau khi chạy thật (dấu gạch ngang dành cho giá trị chờ đo):

| Mã thử nghiệm | Tổng tham số | Best Epoch | Train Acc | Val Acc | Val Loss | Thời gian (s) |
|---|---:|---:|---:|---:|---:|---:|
| `EXP-00` | 235.146 | — | — | — | — | — |
| `EXP-01` | 50.890 | — | — | — | — | — |
| `EXP-02` | 567.434 | — | — | — | — | — |
| `EXP-03` | 235.146 | — | — | — | — | — |
| `EXP-04` | 235.146 | — | — | — | — | — |

**Đạt P05** khi có đầy đủ số liệu 5 cấu hình trên cùng tập `val`, biểu đồ đường cong loss/accuracy chồng lớp và xác định rõ cấu hình thắng cuộc.

<a id="eval"></a>

## 07. P06 · Đánh giá trên tập Test, biểu đồ loss và lưới ảnh dự đoán

| 5W1H | Quyết định |
|---|---|
| What / Why | Chấm điểm công bằng Baseline (`EXP-00`) và mô hình tốt nhất trên 10.000 ảnh `test`, vẽ ma trận nhầm lẫn và hiển thị ảnh đối chiếu nhãn dự đoán với nhãn thật. |
| Who / Where | `src/metrics.py` và `src/figures.py`. |
| When / How | Sau khi đã chọn cấu hình tốt nhất ở P05. |

**Các bước thực hiện:**
1. Chạy suy luận trên 10.000 ảnh `test` ở chế độ `model.eval()` và `torch.no_grad()` cho cả `EXP-00` và mô hình tốt nhất.
2. Tính `Accuracy`, `Macro Precision`, `Macro Recall`, `Macro F1` và bảng điểm riêng cho từng lớp trong 10 lớp FashionMNIST.
3. Vẽ ma trận nhầm lẫn 10×10 với quy ước rõ ràng: **hàng = nhãn thật (Actual), cột = nhãn dự đoán (Predicted)**.
4. Vẽ 2 lưới ảnh trực quan:
   - Lưới 2×5 gồm 10 ảnh dự đoán đúng tiêu biểu kèm nhãn thật, nhãn dự đoán và xác suất Softmax.
   - Lưới 2×6 gồm 12 ảnh dự đoán sai tiêu biểu (ưu tiên các mẫu sai có độ tự tin cao) để phân tích các cặp lớp hay nhầm lẫn và liên hệ với hạn chế duỗi phẳng ảnh của MLP.

**Đạt P06** khi có đủ bảng điểm trên tập `test`, biểu đồ loss/accuracy, ma trận nhầm lẫn 10×10 và hai lưới ảnh dự đoán đúng/sai kèm nhận xét.

<a id="verify"></a>

## 08. P07 · Xuất kết quả và nghiệm thu

| 5W1H | Quyết định |
|---|---|
| What / Why | Lưu toàn bộ biểu đồ PNG, bảng CSV, trọng số `.pt` và `manifest.json` vào thư mục riêng theo `run_id`; chạy kiểm thử 4 tầng và xác minh notebook chạy lại sạch từ đầu. |
| Who / Where | Kết quả lưu tại `src/lab/lab_1/output/<run_id>/` (không commit). Kiểm thử chạy bằng `pytest`. |
| When / How | Sau P06. Tuyệt đối không ghi đè hay sửa đổi dữ liệu trong `.data/lab/lab1/`. |

### 8.1. Những gì phải nhìn thấy sau một lần chạy

| Pha | Kết quả cần giữ | Kiểm tra chính |
|---|---|---|
| P00–P01 | Phiên bản Python, PyTorch, torchvision, thiết bị, kernel `dl-lab1` | Đúng môi trường `.venv` và kernel. |
| P02 | Số mẫu `48.000 / 12.000 / 10.000`, shape batch, lưới 10 ảnh mẫu | Không trùng chỉ số `train` và `val`, đủ 10 lớp cân bằng. |
| P03 | Kiến trúc `FashionMLP`, tổng `235.146` tham số | Đầu ra `[B, 10]` không có `NaN`/`Inf`. |
| P04 | Lịch sử 15 epoch, tệp `best_baseline.pt`, kiểm tra tải lại | `max_abs_diff < 1e-6`, trạng thái `PASS`. |
| P05 | Bảng so sánh 5 cấu hình `EXP-00..EXP-04` và đồ thị loss/acc | Đủ 5 cấu hình trên cùng split `val`. |
| P06 | Bảng điểm 10 lớp trên `test`, ma trận nhầm lẫn, lưới ảnh đúng/sai | Khớp 10.000 mẫu `test`, ghi rõ trục ma trận nhầm lẫn. |
| P07 | `manifest.json`, CSV, PNG, checkpoint đọc lại được | Hai lần chạy tạo hai `run_id` khác nhau, `.data` nguyên vẹn. |

**Kiểm thử 4 tầng của nhóm:**

| Nhóm | Ca kiểm tra chính |
|---|---|
| `config/__tests__` | Tìm gốc repo, override biến môi trường tuyệt đối, từ chối đường dẫn tương đối, kiểm tra 10 tên lớp và tham số hợp lệ. |
| `src/__tests__` | Chia tập không trùng chỉ số, forward shape và số tham số `FashionMLP`, loss giảm trên mini-batch tổng hợp, lưu–tải checkpoint khớp `< 1e-6`, metric chuẩn trên mảng mẫu, xuất tệp an toàn trong `tmp_path`. |
| `notebook/__tests__` | Kiểm tra `nbformat` v4, AST, `tokenize` xác nhận 0 comment / 0 docstring / 0 icon, chạy toàn bộ notebook qua `nbclient` với `allow_errors=False` trên dữ liệu giả lập nhỏ. |
| `__tests__` | Chạy tích hợp end-to-end trên fixture nhỏ, kiểm tra sinh đủ `manifest.json`, CSV, PNG, `.pt` và hai lần chạy tạo hai `run_id` khác nhau. |

### 8.2. Danh sách kiểm tra trước khi hoàn thành

- [ ] Khởi động lại kernel và chạy **Restart Kernel and Run All Cells** không lỗi (`allow_errors=False`).
- [ ] Bao phủ đủ tất cả yêu cầu bắt buộc và yêu cầu mở rộng của Thực hành 1 (Chương 2).
- [ ] Toàn bộ tệp `.py`, tệp test, `.css` và code cell notebook **không có chú thích (comment), docstring giải thích hay icon/emoji**.
- [ ] Bốn tầng kiểm thử (`config/__tests__`, `src/__tests__`, `notebook/__tests__`, `__tests__`) đều đạt xanh.
- [ ] Thư mục `src/lab/lab_1/output/` bị `.gitignore` bỏ qua (`git check-ignore`), dữ liệu trong `.data/lab/lab1/` nguyên vẹn.
- [ ] Mọi con số trong phần nhận xét đều trích từ lần chạy thật, không viết tay hay ước lượng.

**Kết thúc phiên.** Lưu notebook kèm đầu ra, dừng JupyterLab bằng `Ctrl+C` trong Terminal rồi gõ `deactivate` để thoát môi trường ảo.

<a id="trouble"></a>

## 09. Tra lỗi theo hiện tượng

| Hiện tượng | Thao tác xử lý |
|---|---|
| `No module named torch` trong notebook | Kiểm tra `sys.executable` ở C01, chọn lại đúng kernel `Python 3 (DL Lab 1)` thuộc `.venv`. |
| PowerShell báo chặn chạy `Activate.ps1` | Gọi trực tiếp `.\.venv\Scripts\python.exe` thay cho `python` hoặc đặt `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`. |
| Loss không giảm hoặc ra `NaN` | Kiểm tra có quên `optimizer.zero_grad()`, có lỡ đặt `Softmax` trước `CrossEntropyLoss` hay `lr` quá lớn không. |
| Dự đoán sau khi tải lại checkpoint bị lệch | Xác nhận đã gọi `model.eval()` trước khi suy luận để tắt `Dropout`. |
| `DataLoader` bị treo hoặc chậm bất thường trên Windows | Giữ `num_workers=0` trong `DataLoader`. |
| Lỗi tải FashionMNIST do mạng | Kiểm tra kết nối internet hoặc đặt sẵn 4 tệp `.gz` của FashionMNIST vào `.data/lab/lab1/FashionMNIST/raw/`. |
| Hình ảnh hiển thị bị tối hoặc sai dải màu | Giải chuẩn hóa ngược `img * 0.5 + 0.5` về `[0, 1]` trước khi gọi `imshow(..., cmap="gray")`. |
| Lỗi import `lab_1` khi chạy `pytest` | Chạy `pytest` từ gốc repository kèm `-o pythonpath=src/lab --import-mode=importlib`. |

<a id="sources"></a>

## 10. Tài liệu chính thức để tra cứu

| Nội dung | Nguồn |
|---|---|
| Tài liệu bài giảng | Chương 1 & Chương 2 (`Chapter 2 - MANG NO-RON NHAN TAO (VI).pdf`, Slide 18–19) — TS. Nguyễn Thị Khánh Tiên (UTH) |
| Môi trường & Notebook | [Python · venv](https://docs.python.org/3/library/venv.html) · [JupyterLab](https://jupyter.org/install) · [IPython · Kernel](https://ipython.readthedocs.io/en/stable/install/kernel_install.html) |
| PyTorch Basics | [PyTorch · Learn the Basics](https://pytorch.org/tutorials/beginner/basics/intro.html) · [torch.nn](https://pytorch.org/docs/stable/nn.html) · [torch.optim](https://pytorch.org/docs/stable/optim.html) |
| FashionMNIST & Transforms | [torchvision.datasets.FashionMNIST](https://pytorch.org/vision/stable/generated/torchvision.datasets.FashionMNIST.html) · [torchvision.transforms](https://pytorch.org/vision/stable/transforms.html) |
| Lưu & tải mô hình | [Saving and Loading Models](https://pytorch.org/tutorials/beginner/saving_loading_models.html) |
| Kiểm thử | [pytest](https://docs.pytest.org/) · [nbclient](https://nbclient.readthedocs.io/en/latest/client.html) |
