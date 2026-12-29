# Lab 2 · Làm quen với các Kiến trúc mạng có sẵn, Transfer Learning, Fine-tuning và TensorBoard trên CIFAR-10

**DEEP_LEARNING · Plan Overview · V1.0 · 28/12/2026**

**Kết quả cần đạt** là một notebook chạy lại được từ đầu trên Windows và macOS. Người xem thấy trọn vẹn quy trình tải và khảo sát các kiến trúc mạng có sẵn từ `torchvision.models` (`ResNet-18`, `VGG-11-BN`, `DenseNet-121`) trên bộ dữ liệu ảnh màu CIFAR-10, thay lớp phân loại cuối cho 10 lớp, so sánh **Transfer Learning (đóng băng backbone)** với **Fine-tuning (mở khóa các khối cuối)**, thử nghiệm siêu tham số (`learning rate`, `batch size`, `dropout`, `weight decay`) và theo dõi quá trình huấn luyện bằng **TensorBoard** (`scalars`, `graph`, `images`, `histograms`).

Đề bài (Thực hành 2 · Chương 3) yêu cầu thử nghiệm nhiều mô hình có sẵn (ResNet, VGG, DenseNet...), chỉnh siêu tham số, dùng TensorBoard theo dõi huấn luyện và đánh giá trên tập test CIFAR-10. Các cấu hình so sánh có kiểm soát, quy tắc bảo toàn dữ liệu nguồn, vòng đời xuất tệp và bộ kiểm thử 4 tầng là quy chuẩn thực hành của nhóm. **Plan Detail** phụ trách tổ chức module, giao diện hàm, bảng HTML và kịch bản từng cell.

**Cách đọc kết quả.** Với mỗi pha, trình bày rõ mục tiêu, đầu vào, cấu hình, đầu ra đo được và nhận xét bám số liệu. Không viết sẵn kết quả độ chính xác hay thời gian chạy trước khi thực thi thật.

[5W1H](#scope) · [Môi trường & dữ liệu](#setup) · [Dữ liệu CIFAR-10](#data) · [Kiến trúc Pretrained](#models) · [Transfer & Fine-tuning](#finetune) · [Siêu tham số & TensorBoard](#tensorboard) · [Đánh giá Test](#eval) · [Nghiệm thu](#verify) · [Tra lỗi](#trouble) · [Tài liệu](#sources)

<a id="scope"></a>

## 01. Tổng quan theo 5W1H

| Câu hỏi | Trả lời cho Lab 2 |
|---|---|
| **What · Làm gì?** | Tải 3 kiến trúc có sẵn từ `torchvision.models` (`ResNet-18`, `VGG-11-BN`, `DenseNet-121`), kiểm tra cấu trúc và số tham số, thay lớp phân loại cuối cho 10 lớp CIFAR-10, so sánh Transfer Learning (freeze) với Fine-tuning (unfreeze), khảo sát siêu tham số (`lr`, `batch_size`, `dropout`, `weight_decay`), ghi log đầy đủ lên TensorBoard và đánh giá trên tập `test`. |
| **Why · Vì sao?** | Hiểu cách tái sử dụng đặc trưng đã học sẵn từ ImageNet cho bài toán mới, phân biệt rõ Transfer Learning và Fine-tuning, nắm vai trò của Batch Normalization, Dropout, L2 Weight Decay và biết dùng TensorBoard để phát hiện sớm overfitting hoặc bất thường gradient. |
| **Who · Ai làm?** | Sinh viên thực hiện kế hoạch, chạy so sánh đa kiến trúc, kiểm tra log TensorBoard và giải thích kết quả. Giảng viên hoặc thành viên khác có thể chạy lại notebook từ kernel sạch, mở TensorBoard và đối chiếu bảng số liệu. |
| **Where · Ở đâu?** | Terminal (Windows PowerShell hoặc macOS/Linux) để kích hoạt `.venv`, chạy `tensorboard --logdir=...` và `pytest`. Notebook chạy trong JupyterLab hoặc VS Code; dữ liệu CIFAR-10 lưu cục bộ tại `.data/lab/lab2/`. |
| **When · Thứ tự nào?** | P00–P01 chuẩn bị môi trường & TensorBoard, P02 tải & chuẩn bị CIFAR-10, P03 khảo sát kiến trúc `torchvision.models`, P04 so sánh Transfer Learning vs Fine-tuning, P05 chỉnh siêu tham số & ghi log TensorBoard, P06 đánh giá trên tập `test` + lưới ảnh dự đoán, P07 xuất kết quả và chạy lại toàn bộ. |
| **How · Bằng cách nào?** | Dùng `torch`, `torchvision.models`, `torch.utils.tensorboard.SummaryWriter`, `numpy`, `scikit-learn`, `matplotlib`, `pytest` và `nbclient`. |

### Đối chiếu với đề bài (Thực hành 2 · Chương 3)

| Yêu cầu | Giai đoạn | Bằng chứng cần có |
|---|---|---|
| 1. Cài đặt môi trường (`torch`, `torchvision`, `tensorboard`) | P00–P01 | Đường dẫn Python, kernel `dl-lab2`, phiên bản gói, thiết bị CPU/CUDA, `SummaryWriter` hoạt động và `pip check`. |
| 2. Tải nhiều mô hình có sẵn (ResNet, VGG, DenseNet) | P03 | Bảng đối chiếu tổng số tham số và số tham số huấn luyện của `ResNet-18`, `VGG-11-BN`, `DenseNet-121`. |
| 3. Xem qua kiến trúc và thay lớp phân loại cuối | P03 | Bảng lớp đầu ra đã thay thế (`fc` / `classifier`) cho 10 lớp CIFAR-10 và kiểm tra logits `[B, 10]`. |
| 4. Đóng băng lớp đầu (Transfer Learning) & mở khóa lớp cuối (Fine-tuning) | P04 | Bảng so sánh 4 cấu hình (`EXP-TL-RESNET`, `EXP-FT-RESNET`, `EXP-FT-VGG`, `EXP-FT-DENSENET`) trên cùng tập `val`. |
| 5. Chuẩn bị dữ liệu CIFAR-10, `transforms` & `DataLoader` | P02 | Shape tensor `[B, 3, H, W]`, chuẩn hóa ImageNet, bảng phân bố 10 lớp và lưới ảnh mẫu. |
| 6. Chỉnh thử siêu tham số (`lr`, `batch_size`, `dropout`, `weight_decay`) | P05 | Bảng so sánh từng yếu tố (single-variable) trên cùng tập `val` và cùng seed. |
| 7. Dùng TensorBoard theo dõi quá trình huấn luyện | P04–P05 | Thư mục log `tensorboard/` chứa đầy đủ event files cho `add_scalar`, `add_graph`, `add_image`, `add_histogram`. |
| 8. Đánh giá trên tập kiểm tra (`test set`) | P06 | Bảng Accuracy, Precision, Recall, F1 theo 10 lớp, ma trận nhầm lẫn 10×10 và lưới ảnh dự đoán đúng/sai. |

### Theo dõi một mẫu ảnh từ đầu đến cuối

**Luồng dữ liệu chính** bắt đầu từ CIFAR-10 gồm 50.000 ảnh huấn luyện và 10.000 ảnh kiểm tra (ảnh màu RGB `32 × 32 × 3`, 10 lớp). Tập 50.000 ảnh gốc được tách phân tầng cố định theo seed `42` thành **40.000 ảnh `train` (80%)** và **10.000 ảnh `val` (20%)**. Tập `10.000 test` giữ riêng và chỉ đánh giá ở P06 sau khi chốt xong kiến trúc và siêu tham số.

**Lưu ý về kích thước đầu vào.** Ví dụ minh họa trong slide Chương 3 đưa thẳng ảnh `32 × 32` vào ResNet-18; tuy nhiên các backbone pretrained trên ImageNet (`ResNet-18`, `VGG-11-BN`, `DenseNet-121`) giảm kích thước không gian 32 lần qua các tầng stride/pooling, nên ảnh `32 × 32` sẽ bị co về `1 × 1` quá sớm (thậm chí một số tầng pooling của VGG/DenseNet mất chi tiết không gian). Do đó Lab 2 dùng `Resize(128)` làm cấu hình chuẩn cân bằng giữa độ chính xác và tốc độ trên cả CPU/GPU (có thể nâng lên `224` khi chạy GPU mạnh, ghi rõ vào `manifest.json`).

| Tập dữ liệu | Số mẫu | Transform áp dụng | Vai trò trong Lab 2 |
|---|---:|---|---|
| `train` | 40.000 | `Resize(H)` → `RandomHorizontalFlip(0.5)` → `ToTensor()` → `Normalize(ImageNet)` | Cập nhật trọng số (`shuffle=True`) |
| `val` | 10.000 | `Resize(H)` → `ToTensor()` → `Normalize(ImageNet)` | So sánh 3 kiến trúc, TL vs FT và chọn siêu tham số |
| `test` | 10.000 | `Resize(H)` → `ToTensor()` → `Normalize(ImageNet)` | Đánh giá cuối cùng Baseline TL và mô hình tốt nhất |

<a id="setup"></a>

## 02. P00–P01 · Từ Terminal đến notebook

### P00 · Chọn đúng thư mục và kích hoạt môi trường

| 5W1H | Quyết định |
|---|---|
| What / Why | Dùng chung môi trường ảo `.venv` tại gốc `TOTAL_LAB-PARACTICE_DEEP_LEARNING` để quản lý thống nhất PyTorch và các thư viện Deep Learning. |
| Who / Where | Sinh viên chạy trong Terminal (Windows PowerShell hoặc macOS/Linux) tại thư mục gốc repository. |
| When / How | Thực hiện trước khi cài bổ sung `tensorboard`. Nếu chưa có `.venv`, tạo mới theo khối lệnh bên dưới. |

**Bước 1.** Mở Terminal tại thư mục gốc dự án và kiểm tra Python.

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

**Bước 2.** Tạo (nếu chưa có) và kích hoạt `.venv`.

Windows PowerShell

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -c "import sys; print(sys.executable); assert sys.prefix != sys.base_prefix"
```

macOS hoặc Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -c "import sys; print(sys.executable); assert sys.prefix != sys.base_prefix"
```

**Đạt P00** khi `sys.prefix` trỏ đúng vào `.venv` nằm trong thư mục dự án.

### P01 · Cài đặt TensorBoard, thư viện hỗ trợ và đăng ký kernel

| 5W1H | Quyết định |
|---|---|
| What / Why | Bảo đảm có đủ `torch`, `torchvision`, `tensorboard`, `scikit-learn`, `matplotlib`, `pytest`, `nbclient` và đăng ký kernel `dl-lab2`. |
| Who / Where | Terminal đã kích hoạt `.venv`, sau đó xác nhận lại ở cell đầu tiên của notebook. |
| When / How | Sau P00, trước khi tải dữ liệu CIFAR-10. |

**Bước 3.** Cài đặt thư viện và kiểm tra phụ thuộc.

```powershell
python -m pip install --upgrade pip
python -m pip install torch torchvision tensorboard numpy matplotlib scikit-learn jupyterlab ipykernel pytest nbclient nbformat
python -m pip check
python -c "import torch, torchvision; from torch.utils.tensorboard import SummaryWriter; print('PyTorch', torch.__version__, 'torchvision', torchvision.__version__, 'TensorBoard OK')"
```

| Tên gói khi cài | Tên import | Công dụng trong Lab 2 |
|---|---|---|
| `torch` | `torch` | Tensor, `nn.Module`, vòng lặp huấn luyện, optimizer và lưu/tải `state_dict`. |
| `torchvision` | `torchvision` | Tải CIFAR-10, `transforms` và kho mô hình pretrained `torchvision.models`. |
| `tensorboard` | `torch.utils.tensorboard` | Ghi và trực quan hóa scalar, graph, image, histogram qua `SummaryWriter`. |
| `numpy`, `scikit-learn` | `numpy`, `sklearn` | Chia tập phân tầng, tính Accuracy/Precision/Recall/F1 và Confusion Matrix. |
| `matplotlib` | `matplotlib.pyplot` | Vẽ lưới ảnh mẫu, biểu đồ so sánh kiến trúc, ma trận nhầm lẫn và lưới dự đoán. |
| `jupyterlab`, `ipykernel`, `pytest`, `nbclient`, `nbformat` | Công cụ chạy & kiểm thử | Thực thi notebook và chạy bộ kiểm thử 4 tầng. |

**Bước 4.** Đăng ký kernel `dl-lab2` và mở JupyterLab.

```powershell
python -m ipykernel install --prefix "$env:VIRTUAL_ENV" --name dl-lab2 --display-name "Python 3 (DL Lab 2)"
jupyter kernelspec list
jupyter lab
```

*(Trên macOS/Linux thay `"$env:VIRTUAL_ENV"` bằng `"$VIRTUAL_ENV"`.)*

**Bước 5.** Dùng một cell kiểm tra ở đầu notebook (`C01`) để xác nhận đúng kernel, thiết bị và kiểm kê `.data/lab/lab2/`.

```python
from pathlib import Path
import hashlib
import platform
import sys
import torch
import torchvision
from torch.utils.tensorboard import SummaryWriter

cwd = Path.cwd().resolve()
rel = Path(".data/lab/lab2")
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
print(data_dir, len(before))
```

**Đạt P01** khi `SummaryWriter` import thành công, `pip check` sạch, kernel `dl-lab2` hiện trong danh sách và `C01` chạy không lỗi.

<a id="data"></a>

## 03. P02 · Chuẩn bị dữ liệu CIFAR-10 và biến đổi đầu vào

| 5W1H | Quyết định |
|---|---|
| What / Why | Tải CIFAR-10 về `.data/lab/lab2/`, chia `train`/`val`/`test` cố định, áp dụng chuẩn hóa ImageNet và tạo `DataLoader`. |
| Who / Where | Gọi từ notebook qua `src/data.py`. Dữ liệu gốc trong `.data/lab/lab2/` là chỉ đọc sau khi tải. |
| When / How | Sau P01, trước khi khởi tạo các kiến trúc pretrained. |

**Bước 6.** Tải `torchvision.datasets.CIFAR10(root=data_root, train=True/False, download=True)` và xác nhận đủ 50.000 ảnh gốc và 10.000 ảnh `test`, kích thước gốc `32 × 32 × 3`.

| Nhãn | Tên lớp CIFAR-10 | Nhãn | Tên lớp CIFAR-10 |
|---:|---|---:|---|
| 0 | airplane | 5 | dog |
| 1 | automobile | 6 | frog |
| 2 | bird | 7 | horse |
| 3 | cat | 8 | ship |
| 4 | deer | 9 | truck |

**Bước 7.** Tách 50.000 ảnh gốc bằng `StratifiedShuffleSplit(test_size=0.2, random_state=42)` thành `40.000 train` (4.000 ảnh/lớp) và `10.000 val` (1.000 ảnh/lớp). Kiểm tra `Train ∩ Val = ∅`.

**Bước 8.** Áp dụng hai pipeline transform độc lập (`train_transform` có `RandomHorizontalFlip(0.5)`, `eval_transform` tất định không ngẫu nhiên), kiểm tra batch đầu tiên có `shape == (B, 3, 128, 128)`, `dtype == torch.float32`, và vẽ lưới 2×5 ảnh mẫu cho 10 lớp.

**Quy ước dữ liệu**

| Đối tượng | Quy ước |
|---|---|
| Tensor ảnh đầu vào | Shape `[B, 3, H, W]` (`H = W = 128`), `torch.float32`, chuẩn hóa theo `IMAGENET_MEAN = (0.485, 0.456, 0.406)` và `IMAGENET_STD = (0.229, 0.224, 0.225)`. |
| Tensor nhãn | Shape `[B]`, `torch.int64`, giá trị nguyên từ `0` đến `9`. |
| Hiển thị ảnh | Giải chuẩn hóa ngược `img * std + mean`, cắt vào `[0, 1]`, chuyển trục `(C, H, W) -> (H, W, C)` trước khi vẽ Matplotlib hoặc `SummaryWriter.add_image`. |
| Bảo toàn nguồn | Thư mục `.data/lab/lab2/cifar-10-batches-py/` chỉ đọc sau khi tải; đối chiếu SHA-256 trước và sau lượt chạy. |

**Đạt P02** khi xác nhận `Train ∩ Val = ∅`, batch trả đúng shape `[B, 3, 128, 128]` và lưới 10 ảnh mẫu hiển thị đúng màu.

<a id="models"></a>

## 04. P03 · Tải và khảo sát các kiến trúc trong `torchvision.models`

| 5W1H | Quyết định |
|---|---|
| What / Why | Khởi tạo 3 họ kiến trúc tiêu biểu (`ResNet-18`, `VGG-11-BN`, `DenseNet-121`) với trọng số pretrained ImageNet và thay lớp phân loại cuối cho 10 lớp CIFAR-10. |
| Who / Where | Factory trong `src/models.py`, gọi và đối chiếu trực tiếp trong notebook. |
| When / How | Sau P02, trước vòng lặp huấn luyện. |

**Bước 9.** Dùng API chuẩn hiện đại của `torchvision.models` (`ResNet18_Weights.DEFAULT`, `VGG11_BN_Weights.DEFAULT`, `DenseNet121_Weights.DEFAULT`) thay cho tham số cũ `pretrained=True` đã bị cảnh báo lỗi thời.

| Kiến trúc | Lớp đầu ra gốc | Thay thế cho CIFAR-10 (10 lớp) | Khối mở khóa khi Fine-tuning |
|---|---|---|---|
| `resnet18` | `model.fc` (`512 -> 1000`) | `nn.Sequential(Dropout(p), Linear(512, 10))` | `layer4` + `fc` |
| `vgg11_bn` | `model.classifier[-1]` (`4096 -> 1000`) | `nn.Linear(4096, 10)` (giữ Dropout sẵn trong `classifier`) | 2 khối conv cuối của `features` + `classifier` |
| `densenet121` | `model.classifier` (`1024 -> 1000`) | `nn.Sequential(Dropout(p), Linear(1024, 10))` | `features.denseblock4` + `features.norm5` + `classifier` |

**Bước 10.** In bảng so sánh tổng số tham số và số tham số `requires_grad=True` ở hai chế độ `freeze` (Transfer Learning) và `partial_unfreeze` (Fine-tuning). Chạy thử một batch `[4, 3, 128, 128]` qua cả 3 mô hình để xác nhận đầu ra `[4, 10]` hữu hạn và tổng `softmax(logits, dim=1)` từng hàng bằng `1.0` trong sai số `1e-5`.

> [!WARNING]
> **Lưu ý dễ nhầm:** Khi đóng băng backbone (`requires_grad=False`), nếu chỉ gọi `model.train()` thì các lớp `BatchNorm2d` đã đóng băng vẫn cập nhật `running_mean`/`running_var` theo tập nhỏ mới làm lệch đặc trưng ImageNet. Cần chuyển riêng các `BatchNorm2d` đã đóng băng về `eval()`.

**Đạt P03** khi cả 3 kiến trúc khởi tạo sạch, forward ra `[B, 10]` không có `NaN`/`Inf` và bảng tham số khớp đúng chế độ đóng băng/mở khóa.

<a id="finetune"></a>

## 05. P04 · So sánh Transfer Learning (Freeze) và Fine-tuning (Unfreeze)

| 5W1H | Quyết định |
|---|---|
| What / Why | Đo trực tiếp sự khác biệt giữa chỉ huấn luyện lớp phân loại cuối (Transfer Learning) và mở khóa khối cuối (Fine-tuning) trên 3 họ kiến trúc khác nhau. |
| Who / Where | `src/experiments.py`; cả 4 cấu hình chạy trên cùng tập `train`/`val` và cùng seed `42`. |
| When / How | Sau P03. Dùng `SGD(lr=1e-3, momentum=0.9)` hoặc `AdamW(lr=1e-3)` thống nhất theo cấu hình. |

| Mã thử nghiệm | Kiến trúc | Chế độ | Optimizer & LR | Yếu tố khảo sát |
|---|---|---|---|---|
| `EXP-TL-RESNET` | `resnet18` | `freeze` | `AdamW (lr=1e-3, wd=1e-4)` | Baseline Transfer Learning (chỉ học `fc`) |
| `EXP-FT-RESNET` | `resnet18` | `partial_unfreeze` | `AdamW (lr=3e-4, wd=1e-4)` | Tác động mở khóa `layer4 + fc` |
| `EXP-FT-VGG` | `vgg11_bn` | `partial_unfreeze` | `AdamW (lr=3e-4, wd=1e-4)` | Đối chiếu họ VGG (nhiều tham số ở `classifier`) |
| `EXP-FT-DENSENET` | `densenet121` | `partial_unfreeze` | `AdamW (lr=3e-4, wd=1e-4)` | Đối chiếu họ DenseNet (tái sử dụng đặc trưng nối tầng) |

Mẫu bảng kết quả chờ đo sau khi chạy thật:

| Mã thử nghiệm | Tổng tham số | Trainable params | Best Epoch | Val Acc | Val Loss | Thời gian/epoch (s) |
|---|---:|---:|---:|---:|---:|---:|
| `EXP-TL-RESNET` | — | — | — | — | — | — |
| `EXP-FT-RESNET` | — | — | — | — | — | — |
| `EXP-FT-VGG` | — | — | — | — | — | — |
| `EXP-FT-DENSENET` | — | — | — | — | — | — |

**Đạt P04** khi có đầy đủ số liệu 4 cấu hình trên cùng tập `val`, biểu đồ đường cong loss/accuracy và xác định rõ kiến trúc thắng cuộc để đưa sang P05.

<a id="tensorboard"></a>

## 06. P05 · Tinh chỉnh siêu tham số và Theo dõi bằng TensorBoard

| 5W1H | Quyết định |
|---|---|
| What / Why | Thử thay đổi từng siêu tham số (`lr`, `batch_size`, `dropout + weight_decay`) trên mô hình tốt nhất ở P04 và ghi đủ 4 loại log trực quan lên TensorBoard. |
| Who / Where | `SummaryWriter` ghi log vào `src/lab/lab_2/output/<run_id>/tensorboard/<exp_id>/`. |
| When / How | Sau P04. Mỗi lượt chỉ đổi **1 yếu tố** so với cấu hình thắng cuộc ở P04. |

**Các biến thể siêu tham số khảo sát (so với cấu hình thắng cuộc `BEST-P04`):**
1. `HP-LR-HIGH`: tăng `lr` lên `1e-3` (quan sát hiện tượng dao động hoặc quên đặc trưng pretrained khi `lr` quá cao lúc fine-tune).
2. `HP-BS-32`: đổi `batch_size` từ `64` xuống `32` (quan sát độ mượt của gradient và thời gian chạy mỗi epoch).
3. `HP-REG`: bật `dropout = 0.3` kết hợp `weight_decay = 1e-3` (quan sát khả năng thu hẹp khoảng cách `train_acc - val_acc`).

**4 hạng mục bắt buộc ghi vào TensorBoard (`SummaryWriter`):**
1. `add_scalar`: `Loss/train`, `Loss/val`, `Accuracy/train`, `Accuracy/val`, `LR` sau từng epoch.
2. `add_graph`: sơ đồ tính toán của mô hình với tensor mẫu `[1, 3, 128, 128]`.
3. `add_image`: lưới ảnh mẫu CIFAR-10 đầu vào và lưới ảnh dự đoán ở epoch tốt nhất.
4. `add_histogram`: phân bố trọng số và gradient của lớp phân loại cuối qua các epoch.

Lệnh mở TensorBoard từ gốc repository sau khi chạy:

```powershell
tensorboard --logdir src/lab/lab_2/output/<run_id>/tensorboard
```

Truy cập `http://localhost:6006/` để quan sát biểu đồ theo thời gian thực.

**Đạt P05** khi thư mục `tensorboard/` có đầy đủ tệp `events.out.tfevents.*` cho cả 4 loại log, bảng so sánh siêu tham số đầy đủ trên `val` và lưu xong `best_finetuned.pt`.

<a id="eval"></a>

## 07. P06 · Đánh giá trên tập Test và trực quan hóa kết quả

| 5W1H | Quyết định |
|---|---|
| What / Why | Chấm điểm công bằng Baseline (`EXP-TL-RESNET`) và mô hình Fine-tuned tốt nhất trên 10.000 ảnh `test`, kiểm chứng lưu–tải checkpoint và hiển thị kết quả dự đoán. |
| Who / Where | `src/metrics.py` và `src/figures.py`. |
| When / How | Sau khi chốt cấu hình tốt nhất ở P05. |

1. Kiểm chứng lưu–tải `best_finetuned.pt` bằng `torch.load(..., weights_only=True)` trên cùng batch mẫu (`max_abs_diff < 1e-6`).
2. Chạy suy luận trên 10.000 ảnh `test` ở chế độ `model.eval()` và `torch.no_grad()` để tính `Accuracy`, `Macro Precision`, `Macro Recall`, `Macro F1` và bảng điểm riêng cho 10 lớp.
3. Vẽ ma trận nhầm lẫn 10×10 (`hàng = nhãn thật, cột = nhãn dự đoán`) và 2 lưới ảnh: 10 mẫu dự đoán đúng tiêu biểu và 12 mẫu dự đoán sai tự tin nhất (phân tích các cặp hay nhầm như `cat` vs `dog`, `automobile` vs `truck`, `deer` vs `horse`).

**Đạt P06** khi kiểm chứng lưu–tải đạt `PASS`, có đủ bảng điểm 10 lớp trên `test`, ma trận nhầm lẫn và hai lưới ảnh đúng/sai kèm nhận xét.

<a id="verify"></a>

## 08. P07 · Xuất kết quả và nghiệm thu

| 5W1H | Quyết định |
|---|---|
| What / Why | Lưu toàn bộ biểu đồ PNG, bảng CSV, checkpoint `.pt` + `.meta.json`, log TensorBoard và `manifest.json`; chạy bộ kiểm thử 4 tầng và chạy lại toàn bộ notebook. |
| Who / Where | Đầu ra tại `src/lab/lab_2/output/<run_id>/` (không commit). Kiểm thử chạy bằng `pytest`. |
| When / How | Sau P06. Tuyệt đối không sửa đổi dữ liệu trong `.data/lab/lab2/`. |

### 8.1. Những gì phải nhìn thấy sau một lần chạy

| Pha | Kết quả cần giữ | Kiểm tra chính |
|---|---|---|
| P00–P01 | Phiên bản gói, thiết bị, kernel `dl-lab2`, snapshot nguồn ban đầu | `SummaryWriter` chạy sạch, đúng `.venv`. |
| P02 | Phân bố 40k/10k/10k, lưới 10 ảnh mẫu CIFAR-10 | `Train ∩ Val = ∅`, shape `[B, 3, 128, 128]`. |
| P03 | Bảng tham số 3 kiến trúc (`ResNet-18`, `VGG-11-BN`, `DenseNet-121`) | Khớp số tham số trainable ở 2 chế độ freeze/unfreeze. |
| P04 | Bảng so sánh 4 cấu hình TL/FT + biểu đồ loss/acc | Đủ 4 cấu hình trên cùng split `val`. |
| P05 | Bảng 3 biến thể siêu tham số + log TensorBoard (`events.out.tfevents.*`) | Mở được trên `localhost:6006`, đủ 4 loại log. |
| P06 | Kiểm chứng lưu–tải, bảng Test 10 lớp, CM 10×10, lưới ảnh đúng/sai | `max_abs_diff < 1e-6`, đủ 10.000 mẫu `test`. |
| P07 | `manifest.json`, CSV, PNG, checkpoints, snapshot `.data` trước/sau | `.data` nguyên vẹn, hai lần chạy khác `run_id`. |

**Kiểm thử 4 tầng của nhóm:**

| Nhóm | Ca kiểm tra chính |
|---|---|
| `config/__tests__` | Giải đường dẫn gốc, override tuyệt đối `DL_LAB2_DATA_DIR`/`DL_LAB2_OUTPUT_ROOT`, chặn đường dẫn tương đối, kiểm tra 10 lớp CIFAR-10 và danh sách cấu hình. |
| `src/__tests__` | Chia tập không giao nhau, `eval_transform` tất định, 3 kiến trúc (`pretrained=False`) trả `[B, 10]`, kiểm tra `requires_grad` & `BatchNorm2d.training==False` khi freeze, `SummaryWriter` sinh tệp event, lưu–tải `weights_only=True` khớp `< 1e-6`, xuất tệp an toàn trong `tmp_path`. |
| `notebook/__tests__` | `nbformat` v4, AST, `tokenize` xác nhận 0 comment / 0 docstring / 0 icon, chạy toàn bộ notebook qua `nbclient` với `allow_errors=False` ở chế độ smoke test (`pretrained=False`, dữ liệu nhỏ trong `tmp_path`). |
| `__tests__` | Tích hợp end-to-end trên fixture nhỏ, kiểm tra sinh đủ `manifest.json`, CSV, PNG, `.pt`, log TensorBoard và hai lần chạy khác `run_id`. |

### 8.2. Danh sách kiểm tra trước khi hoàn thành

- [ ] Khởi động lại kernel và chạy **Restart Kernel and Run All Cells** không lỗi (`allow_errors=False`).
- [ ] Đủ 3 họ kiến trúc pretrained, so sánh Transfer Learning vs Fine-tuning, khảo sát siêu tham số và đủ 4 loại log TensorBoard.
- [ ] Toàn bộ tệp `.py`, tệp test, `.css` và code cell notebook **không có chú thích (comment), docstring giải thích hay icon/emoji**.
- [ ] Bốn tầng kiểm thử (`config/__tests__`, `src/__tests__`, `notebook/__tests__`, `__tests__`) đều đạt xanh.
- [ ] Thư mục `src/lab/lab_2/output/` bị `.gitignore` bỏ qua (`git check-ignore`), `.data/lab/lab2/` nguyên vẹn.
- [ ] Mọi con số nhận xét trích từ lần chạy thật.

**Kết thúc phiên.** Lưu notebook kèm đầu ra, dừng JupyterLab và TensorBoard bằng `Ctrl+C` rồi chạy `deactivate`.

<a id="trouble"></a>

## 09. Tra lỗi theo hiện tượng

| Hiện tượng | Thao tác xử lý |
|---|---|
| Cảnh báo `pretrained is deprecated` | Dùng `weights=ResNet18_Weights.DEFAULT` (hoặc `VGG11_BN_Weights.DEFAULT`, `DenseNet121_Weights.DEFAULT`). |
| Hết VRAM (`CUDA out of memory`) khi chạy `VGG-11-BN` hoặc `DenseNet-121` | Giảm `batch_size` xuống `32`, giữ `img_size=128`, gọi `torch.cuda.empty_cache()` giữa các thử nghiệm và luôn bọc eval trong `torch.no_grad()`. |
| TensorBoard trống hoặc thiếu biểu đồ | Kiểm tra `--logdir` trỏ đúng thư mục chứa `events.out.tfevents.*` và chắc chắn đã gọi `writer.flush()` và `writer.close()`. |
| `val_acc` thấp bất thường ở chế độ Transfer Learning | Kiểm tra đã giữ các lớp `BatchNorm2d` đóng băng ở chế độ `eval()` và dùng đúng `IMAGENET_MEAN`/`IMAGENET_STD` chưa. |
| Lỗi `add_graph` khi mô hình đang trên GPU còn tensor mẫu trên CPU | Đưa tensor mẫu về cùng `device` với mô hình (`dummy = torch.zeros(1, 3, H, W, device=device)`). |
| Lỗi tải trọng số pretrained do mạng | Kiểm tra kết nối internet hoặc đặt cache trọng số vào `TORCH_HOME` cục bộ. |
| Chạy quá lâu trên CPU | Dùng cấu hình `epochs` hợp lý trên CPU và ghi rõ cấu hình cùng thiết bị thực chạy vào `manifest.json`. |

<a id="sources"></a>

## 10. Tài liệu chính thức để tra cứu

| Nội dung | Nguồn |
|---|---|
| Tài liệu bài giảng | Chương 3 (`Chapter 3 - HUAN LUYEN MANG NO-RON SAU (VI).pdf`, Slide 13–24) — TS. Nguyễn Thị Khánh Tiên (UTH) |
| torchvision Models & Weights | [torchvision.models](https://pytorch.org/vision/stable/models.html) · [Models and Pre-trained Weights](https://pytorch.org/vision/stable/models.html#initializing-pre-trained-models) |
| TensorBoard với PyTorch | [Visualizing Models, Data, and Training with TensorBoard](https://pytorch.org/tutorials/intermediate/tensorboard_tutorial.html) · [torch.utils.tensorboard](https://pytorch.org/docs/stable/tensorboard.html) |
| Transfer Learning | [Transfer Learning Tutorial (PyTorch)](https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html) |
| Kiểm thử | [pytest](https://docs.pytest.org/) · [nbclient](https://nbclient.readthedocs.io/en/latest/client.html) |
