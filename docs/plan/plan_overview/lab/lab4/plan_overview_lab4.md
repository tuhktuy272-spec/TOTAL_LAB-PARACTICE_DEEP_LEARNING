# Lab 4 · Mạng nơ-ron tích chập (CNNs) Phân loại ảnh và Phát hiện vật thể (Object Detection)

**DEEP_LEARNING · Plan Overview · V1.0 · 28/12/2026**

**Kết quả cần đạt** là một notebook chạy lại được từ đầu trên Windows và macOS, bao phủ hai phần của **Chương 5 (Mạng nơ-ron tích chập — CNNs Phần 1 & Phần 2 Phát hiện vật thể)**:
- **Phần A (CNNs phân loại ảnh):** Tự dựng mạng CNN từ đầu bằng PyTorch (`nn.Conv2d`, `nn.BatchNorm2d`, `nn.MaxPool2d`, `nn.Dropout`, `nn.Linear`) trên bộ dữ liệu CIFAR-10, so sánh 4 biến thể kiến trúc lấy cảm hứng từ VGG, ResNet và MobileNet, kèm trực quan hóa feature maps tầng đầu.
- **Phần B (Phát hiện vật thể — Object Detection):** Tự cài đặt và kiểm chứng các công thức lõi của phát hiện vật thể (`IoU`, `GIoU`, `DIoU`, `CIoU`, `Focal Loss`, `NMS`, `PR Curve`, `AP@0.5`, `mAP`) và so sánh thực nghiệm mô hình một giai đoạn (**YOLOv8** — Anchor-Free) với hai giai đoạn (**Faster R-CNN** — Anchor-Based) về độ chính xác và tốc độ chạy (`ms/ảnh`).

Tài liệu này mô tả quy trình, lệnh chuẩn bị môi trường, tham số thử nghiệm và điều kiện hoàn thành. Tổ chức module, hợp đồng hàm, kịch bản cell và kiểm thử 4 tầng nằm ở **Plan Detail**.

[5W1H](#scope) · [Môi trường](#setup) · [Phần A: CNN từ đầu](#cnn-cls) · [So sánh kiến trúc CNN](#cnn-compare) · [Phần B: Lõi toán Detection](#det-core) · [So sánh YOLO vs Faster R-CNN](#det-bench) · [Đánh giá kết quả](#eval) · [Nghiệm thu](#verify) · [Tra lỗi](#trouble) · [Tài liệu](#sources)

<a id="scope"></a>

## 01. Tổng quan theo 5W1H

| Câu hỏi | Trả lời cho Lab 4 |
|---|---|
| **What · Làm gì?** | (A) Tự xây dựng và huấn luyện mạng CNN phân loại ảnh CIFAR-10, so sánh 4 biến thể kiến trúc (`SimpleCNN`, `CNN+BN`, `MiniResNet`, `DepthwiseSepCNN`); (B) Cài đặt công thức `IoU`/`GIoU`/`DIoU`/`CIoU`, `Focal Loss`, `NMS`, `AP`/`mAP` và so sánh **YOLOv8** (one-stage) với **Faster R-CNN** (two-stage). |
| **Why · Vì sao?** | Hiểu trực quan cách lớp tích chập bảo toàn cấu trúc không gian và chia sẻ tham số, đồng thời nắm rõ 4 thành phần của hệ thống phát hiện vật thể (Backbone–Neck–Head, mã hóa nhãn, hàm mất mát phân loại & khung bao, giải mã NMS và thước đo mAP). |
| **Who · Ai làm?** | Sinh viên xây dựng mạng CNN, kiểm chứng công thức khung bao và so sánh độ chính xác – tốc độ giữa các mô hình phát hiện vật thể. Người chấm chạy lại notebook và đối chiếu kiểm thử. |
| **Where · Ở đâu?** | Terminal trong `.venv`; dữ liệu CIFAR-10 và bộ ảnh kiểm chuẩn Detection (COCO128 / tập ảnh có nhãn khung bao) lưu tại `.data/lab/lab4/`. |
| **When · Thứ tự nào?** | P00–P01 chuẩn bị môi trường (`torch`, `torchvision`, `ultralytics`), P02 chuẩn bị dữ liệu CIFAR-10 & tập Detection, P03 tự dựng & huấn luyện `SimpleCNN`, P04 so sánh 4 kiến trúc CNN, P05 cài đặt & kiểm chứng lõi toán Detection, P06 so sánh YOLOv8 vs Faster R-CNN, P07 xuất kết quả và nghiệm thu. |
| **How · Bằng cách nào?** | Dùng `torch`, `torchvision.models.detection`, `ultralytics`, `numpy`, `matplotlib`, `pytest` và `nbclient`. |

### Đối chiếu với đề bài (Chương 5 · Phần 1 & Phần 2)

| Nội dung Chương 5 | Giai đoạn | Bằng chứng cần có |
|---|---|---|
| Chuẩn bị môi trường CNN & YOLO | P00–P01 | Phiên bản `torch`, `torchvision`, `ultralytics`, thiết bị CPU/CUDA và `pip check`. |
| Phần 1: Dựng CNN bằng `Conv2d`, `MaxPool2d`, `BatchNorm2d`, `Linear` | P03 | Kiến trúc `SimpleCNN`, số tham số, đường cong loss/accuracy trên CIFAR-10 và feature maps tầng đầu. |
| Phần 1: Đối chiếu tư duy kiến trúc (VGG 3×3, ResNet skip, MobileNet depthwise) | P04 | Bảng so sánh 4 kiến trúc CNN tự dựng (Accuracy, số tham số, thời gian suy luận). |
| Phần 2: Hàm mất mát (CE vs Focal Loss; IoU, GIoU, DIoU, CIoU) | P05 | Bảng giá trị 4 hàm box loss trên các cặp hộp mẫu và đồ thị Focal Loss theo $\gamma$. |
| Phần 2: Giải mã NMS & Thước đo (`Precision`, `Recall`, `PR Curve`, `AP@0.5`, `mAP`) | P05 | Hình khung bao trước/sau NMS và đường cong Precision–Recall. |
| Phần 2: Thực nghiệm YOLO (YOLOv8) vs hai giai đoạn (Faster R-CNN) | P06 | Bảng so sánh `AP@0.5`, `mAP@0.5:0.95`, `median ms/ảnh` và lưới ảnh khung bao đối chiếu. |

### Theo dõi dữ liệu từ đầu đến cuối

- **Phần A (CIFAR-10):** Tách `40.000 train / 10.000 val / 10.000 test` (seed `42`). Chỉ áp dụng `RandomCrop(32, padding=4)` và `RandomHorizontalFlip` trên `train`.
- **Phần B (Object Detection):** Dùng tập ảnh có nhãn chuẩn (COCO128 đặt tại `.data/lab/lab4/detection/`, chỉ đọc). Mọi khung bao đều quy về tọa độ tuyệt đối `[x1, y1, x2, y2]` và cùng danh sách 80 tên lớp COCO trước khi tính `mAP`.

<a id="setup"></a>

## 02. P00–P01 · Từ Terminal đến notebook

```powershell
Set-Location -LiteralPath "TOTAL_LAB-PARACTICE_DEEP_LEARNING"
.\.venv\Scripts\Activate.ps1
python -m pip install torch torchvision ultralytics numpy matplotlib scikit-learn pillow jupyterlab ipykernel pytest nbclient nbformat
python -m pip check
python -m ipykernel install --prefix "$env:VIRTUAL_ENV" --name dl-lab4 --display-name "Python 3 (DL Lab 4)"
python -c "import torch, torchvision, ultralytics; print('PyTorch', torch.__version__, 'Ultralytics', ultralytics.__version__)"
```

**Đạt P00–P01** khi `torch`, `torchvision`, `ultralytics` import sạch và kernel `dl-lab4` sẵn sàng.

<a id="cnn-cls"></a>

## 03. P02–P03 · Dữ liệu và Tự dựng CNN Baseline trên CIFAR-10

1. Tải CIFAR-10 vào `.data/lab/lab4/cifar10/`, tách `train`/`val`/`test` theo seed `42`.
2. Dựng `SimpleCNN`: 3 khối `Conv2d(3×3, padding=1) -> ReLU -> MaxPool2d(2×2)` (`32 -> 64 -> 128` kênh), theo sau bởi `AdaptiveAvgPool2d(1)` và `Linear(128, 10)`.
3. Huấn luyện 20 epoch với `AdamW(lr=1e-3, weight_decay=1e-4)` + `CosineAnnealingLR`, lưu checkpoint tốt nhất theo `val_acc`.
4. Trực quan hóa 16 feature maps tầng đầu của một ảnh mẫu.

**Đạt P02–P03** khi `SimpleCNN` huấn luyện ổn định và hiển thị rõ bản đồ đặc trưng tầng đầu.

<a id="cnn-compare"></a>

## 04. P04 · So sánh 4 biến thể kiến trúc CNN tự dựng

| Mã thử nghiệm | Kiến trúc | Điểm nhấn từ Chương 5 |
|---|---|---|
| `CNN-00` (Baseline) | `SimpleCNN` (Conv 3×3 + ReLU + MaxPool) | Bộ lọc nhỏ 3×3 kiểu VGGNet |
| `CNN-01` (+ BN & Dropout) | Thêm `BatchNorm2d` + `Dropout(0.25)` | Ổn định phân phối tầng giữa và chống học vẹt |
| `CNN-02` (`MiniResNet`) | Thêm kết nối tắt (`x + F(x)`) | Tư duy Residual Block của ResNet |
| `CNN-03` (`DepthwiseSepCNN`) | Thay bằng `Depthwise + Pointwise 1×1 Conv` | Giảm mạnh tham số theo tinh thần MobileNet |

So sánh 4 kiến trúc trên cùng tập `val` theo `val_acc`, `val_loss`, tổng số tham số và tốc độ suy luận trung vị (`ms/batch`).

**Đạt P04** khi có bảng so sánh đầy đủ 4 kiến trúc kèm nhận xét đánh đổi độ chính xác – số tham số – tốc độ.

<a id="det-core"></a>

## 05. P05 · Cài đặt và kiểm chứng lõi toán học của Phát hiện vật thể

1. **Hồi quy khung bao:** Cài đặt `box_iou`, `giou_loss`, `diou_loss`, `ciou_loss` theo công thức Slide 18 Chương 5 Phần 2. So sánh giá trị của 4 hàm trên các cặp hộp mẫu (trùng khớp, lệch tâm, tách rời, khác tỷ lệ khung hình).
2. **Focal Loss:** Cài đặt $FL(p_t) = -\alpha(1 - p_t)^\gamma \log(p_t)$ và vẽ đồ thị với $\gamma \in \{0, 1, 2, 5\}$.
3. **NMS & mAP:** Cài đặt `non_max_suppression` (đối chiếu với `torchvision.ops.nms`), `compute_pr_curve_and_ap` và `compute_map`.

**Đạt P05** khi các công thức khớp đáp án giải tích và có đồ thị Focal Loss + minh họa trước/sau NMS.

<a id="det-bench"></a>

## 06. P06 · So sánh thực nghiệm YOLOv8 và Faster R-CNN

1. Chuẩn bị tập ảnh kiểm chuẩn có nhãn chuẩn (COCO128 đặt tại `.data/lab/lab4/detection/`).
2. Chạy suy luận trên cùng tập ảnh và cùng ngưỡng (`conf_thresh=0.25`, `nms_iou=0.45`) cho `YOLOv8n`, `YOLOv8s` (one-stage, anchor-free) và `Faster R-CNN ResNet50-FPN v2` (two-stage, anchor-based).
3. So sánh `AP@0.5`, `mAP@0.5:0.95`, `Precision`, `Recall`, số tham số và thời gian chạy trung vị (`ms/ảnh`, đo bằng `time.perf_counter_ns()` có warmup).
4. Vẽ lưới ảnh so sánh Ground Truth, YOLOv8 và Faster R-CNN trên các ảnh có nhiều vật thể và vật thể nhỏ.

**Đạt P06** khi có bảng so sánh 3 mô hình, đường cong PR và lưới ảnh khung bao trực quan.

<a id="eval"></a>

## 07. Đánh giá tổng hợp Phần A và Phần B

- **Phần A:** Chấm điểm `SimpleCNN` và kiến trúc CNN tốt nhất trên 10.000 ảnh `test` CIFAR-10 + ma trận nhầm lẫn 10×10.
- **Phần B:** Nhận xét ưu/nhược điểm giữa one-stage (YOLOv8) và two-stage (Faster R-CNN) từ số liệu thực đo (vật thể nhỏ, chồng lấp, tốc độ suy luận).

<a id="verify"></a>

## 08. P07 · Xuất kết quả và nghiệm thu

- Đầu ra lưu tại `src/lab/lab_4/output/<run_id>/` (không commit).
- [ ] Chạy **Restart Kernel and Run All Cells** không lỗi (`allow_errors=False`).
- [ ] Hoàn thành đủ Phần A (CNN tự dựng + 4 biến thể) và Phần B (lõi toán Detection + YOLOv8 vs Faster R-CNN).
- [ ] 0 comment, 0 docstring giải thích, 0 icon/emoji trong mã `.py`, test, `.css` và code cell notebook.
- [ ] Đủ 4 tầng kiểm thử `pytest` đạt xanh.

<a id="trouble"></a>

## 09. Tra lỗi theo hiện tượng

| Hiện tượng | Thao tác xử lý |
|---|---|
| `mAP` bằng `0` dù khung bao vẽ đúng | Kiểm tra đồng nhất bảng tên lớp giữa 80 lớp của YOLO và 91 ID của `torchvision` Faster R-CNN. |
| `ultralytics` tự tạo thư mục `runs/` ở gốc repo | Luôn truyền `save=False` khi suy luận hoặc trỏ đầu ra vào `output/<run_id>/`. |
| Faster R-CNN chạy chậm trên CPU | Giới hạn số ảnh đánh giá cố định (ví dụ 32 ảnh khi chạy CPU, ghi rõ vào `manifest.json`). |

<a id="sources"></a>

## 10. Tài liệu chính thức để tra cứu

| Nội dung | Nguồn |
|---|---|
| Tài liệu bài giảng | Chương 5 Phần 1 (`Chapter 5 - CNNs (Phan 1) (VI).pdf`) & Phần 2 (`Chapter 5 - CNNs (Phan 2) - PHAT HIEN VAT THE (VI).pdf`) — TS. Nguyễn Thị Khánh Tiên (UTH) |
| PyTorch CNN & Detection | [torch.nn.Conv2d](https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html) · [torchvision.models.detection](https://pytorch.org/vision/stable/models.html#object-detection-instance-segmentation-and-person-keypoint-detection) |
| Ultralytics YOLOv8 | [Ultralytics Docs](https://docs.ultralytics.com/) |
| Kiểm thử | [pytest](https://docs.pytest.org/) · [nbclient](https://nbclient.readthedocs.io/en/latest/client.html) |
