# Coursework — Vision Transformer (ViT)

- **Motivation/Background**: Xây dựng hệ thống thực nghiệm và bài trình bày chuyên sâu về kiến trúc Vision Transformer (ViT) theo chuẩn Clean Architecture và Pipeline 21 bước ML/DL.
- **Purpose**: Mô tả phạm vi đề tài, kiến trúc 4 tầng `coursework_dl`, cách cài đặt, chạy thực nghiệm, kiểm thử và sản phẩm nộp của Coursework môn Deep Learning.
- **Overview Pipeline**: Chuẩn bị 10–20 ảnh ImageNet-1K → kiểm chứng toán học Patch Embedding → suy luận pretrained ViT-B/16 vs ResNet-50 → thí nghiệm che khuất (occlusion) & Attention Rollout → báo cáo HTML/PDF.
- **Detailed Plan**: Overview; problem statement; features; Clean Architecture; folder structure; setup/run/test; example I/O; results; limitations; improvements; troubleshooting.
- **References**: [Plan Overview](../../docs/plan/plan_overview/coursework/plan_overview.html), [Plan Detail](../../docs/plan/plan_detail/coursework/plan_detail.html), [ADR-CW-TRAIN-001](../../docs/description&report/architecture/adr/coursework/ADR-CW-TRAIN-001-training-lifecycle.md), [Audit](../../docs/description&report/audit/coursework/audit-training-lifecycle.md), [Agent Logs](../../docs/save_log_agents/coursework/README.md).
- **Created**: 2026-12-29T09:30:00+07:00
- **Last Updated**: 2026-12-29T10:25:00+07:00

---

**English:** Vision Transformer (ViT): Image Patch Tokenization, Tensor Trace, ViT vs CNN Comparison and Pretrained Occlusion Demo
**Vietnamese:** Kiến trúc Vision Transformer (ViT): cơ chế xử lý ảnh bằng chuỗi patch token, theo dõi kích thước tensor, so sánh ViT với CNN và thực nghiệm che khuất.

Methodology: **Clean Architecture** · **21-Step ML/DL Standard** (`docs/pipeline_21_steps.md`) · **PyTorch / Torchvision** (reproducible pretrained inference + optional fine-tuning).

> **Current state:** `CW-00` hoàn tất (đã khóa `plan_overview.html`, `plan_detail.html`, `docs/pipeline_21_steps.md`, `ADR-CW-TRAIN-001`, `audit-training-lifecycle.md` và cấu trúc chuẩn). Các bước `CW-01 → CW-05` (tập 10–20 ảnh, mã nguồn `coursework_dl`, notebook demo, test 4 tầng và slide PDF/HTML) chưa chạy thực tế.

---

## 1. Project overview

Bài tập lớn môn **Deep Learning** nghiên cứu kiến trúc **Vision Transformer (ViT)** (Dosovitskiy et al., ICLR 2021) và đối chiếu trực tiếp với CNN (**ResNet-50**):

| Hạng mục | Nội dung |
| --- | --- |
| **Input (X)** | 10–20 ảnh RGB có nhãn chuẩn ImageNet-1K tại `.data/course_work/images/`, tiền xử lý khóa chặt theo `WeightsEnum.transforms()` (`224×224`). |
| **Core Verification** | Chứng minh bằng số `Flatten + Linear` ≡ `Conv2d(kernel_size=P, stride=P)` (`max_abs_diff < 1e-5`) và bảng độ phức tạp $O(N^2)$ theo `patch_size` (`32 / 16 / 8`). |
| **Models** | Pretrained `vit_b_16 (IMAGENET1K_V1)` và đối chiếu `resnet50 (IMAGENET1K_V2)`. |
| **Output (Y)** | Bảng Top-5 dự đoán, lưới thử nghiệm che khuất (occlusion, ≥ 3 ca kèm $\Delta P(y_{\text{true}})$), trực quan Attention Rollout (kèm cảnh báo lý thuyết), Notebook demo và Slide báo cáo. |

**4 sản phẩm nộp bắt buộc:**
1. **Slide trình bày** (PDF hoặc PPTX — xuất từ `docs/description&report/report/coursework/vit_slides.html`) đủ 10 phần lý thuyết, bảng tensor `224×224`, bảng ViT vs CNN và kết quả demo.
2. **Notebook demo** (`src/coursework/notebook/notebook_coursework.ipynb`) chạy sạch từ đầu đến cuối trên kernel sạch.
3. **Bộ 10–20 ảnh thử nghiệm** (`.data/course_work/`) + bảng Top-5 + ảnh occlusion + **phân tích lỗi tối thiểu 3 trường hợp**.
4. **Danh sách tài liệu tham khảo** đầy đủ nguồn kiến trúc (Dosovitskiy et al. 2021, Vaswani et al. 2017, He et al. 2016, Abnar & Zuidema 2020, Jain & Wallace 2019), nguồn ảnh và mã nguồn.

---

## 2. Problem statement

Khi chuyển từ CNN sang Vision Transformer, người học thường gặp 4 câu hỏi cốt lõi cần chứng minh cả bằng toán học lẫn thực nghiệm:

1. Transformer vốn thiết kế cho chuỗi 1D — ảnh 2D được cắt patch, chiếu tuyến tính, gắn `[CLS]` token và mã hóa vị trí như thế nào để bảo toàn kích thước tensor từ `(3, 224, 224)` đến `C logits`?
2. Vì sao giảm `patch_size` từ `32 → 16 → 8` làm chi phí self-attention bùng nổ theo $O(N^2)$?
3. ViT khác CNN ở đâu về Locality, Weight Sharing, Inductive Bias, nhu cầu dữ liệu và hành vi khi vùng quan trọng của ảnh bị che khuất (occlusion)?
4. Attention Rollout có phải bằng chứng giải thích đầy đủ cho quyết định của mô hình không, hay bắt buộc phải đối chiếu với can thiệp trực tiếp (occlusion)?

---

## 3. Main features

- **Clean Architecture 4 tầng** (`domain` / `application` / `infrastructure` / `presentation`) trong gói `coursework_dl`.
- **Kiểm chứng toán học offline:** đối chiếu `Flatten + Linear` vs `Conv2d`, theo dõi kích thước tensor từng bước và bảng độ phức tạp $O(N^2)$.
- **Pretrained Inference chuẩn hóa:** dùng đúng `weights.transforms()` của `vit_b_16` và `resnet50`, không làm lệch phân phối đầu vào.
- **Thí nghiệm Occlusion có kiểm soát:** giữ cố định ảnh gốc/trọng số, chỉ thay đổi mặt nạ che vùng, đo $\Delta P(y_{\text{true}})$ và Top-1 mới.
- **Attention Rollout kèm cảnh báo khoa học:** trích xuất trọng số chú ý qua forward hook và luôn đối chiếu với kết quả occlusion.
- **Run Store & Tái lập:** đóng băng danh sách ảnh bằng SHA-256 trong `manifest.json`, lưu kết quả theo từng `run_id` vào `artifacts/runs/`.
- **Kiểm thử 4 tầng offline:** chạy toàn bộ unit/contract/smoke test với `pretrained=False` trước khi tải trọng số thật.

---

## 4. System architecture

### 4.1 Clean Architecture layers

| Layer | Responsibility | May import |
| --- | --- | --- |
| `domain` | Hợp đồng dữ liệu (`ImageSample`, `PredictionTopK`, `OcclusionCase`, `TensorShapeStep`, `PatchComplexityRow`, `RunManifest`) và hàm toán học thuần | standard library only |
| `application` | Use cases (`verify_patch_embedding`, `run_pretrained_inference`, `run_occlusion_study`, `run_vit_vs_cnn_benchmark`, optional fine-tuning) & ports | `domain` |
| `infrastructure` | Loader `vit_b_16` / `resnet50`, forward hook Attention Rollout, lưu trữ nguyên tử `artifacts/runs/` | `domain` |
| `presentation` | CLI, `notebook_api.py` mỏng cho notebook, sinh biểu đồ & bảng HTML | application-facing |

### 4.2 Execution pipeline

```text
.data/course_work/images/ (10–20 ảnh + manifest.json SHA-256)
        │
        ▼
  weights.transforms() (Resize → CenterCrop 224×224 → Normalize)
        │
        ├──► Patch Embedding Equivalence (Flatten+Linear == Conv2d) & O(N^2) Trace
        ├──► Pretrained Inference (ViT-B/16 vs ResNet-50 · Top-5)
        ├──► Controlled Occlusion Study (≥ 3 cases · ΔP(y_true))
        └──► Attention Rollout Visualization (+ theoretical caveat)
                │
                ▼
     artifacts/runs/<run_id>/ (manifest.json · *.csv · figures/*.png)
                │
                ▼
     notebook_coursework.ipynb + docs/description&report/report/coursework/vit_slides.html
```

---

## 5. Folder structure

```text
src/coursework/
├── README.md
├── pyproject.toml
├── commons/
│   ├── schemas/                # JSON schemas cho manifest & metrics
│   └── templates/              # HTML/CSS report templates
├── data/                       # bronze / silver / gold (nếu mở rộng fine-tuning)
├── artifacts/                  # runs/<run_id>/ (gitignored)
├── notebook/
│   ├── notebook_coursework.ipynb
│   └── __tests__/
├── __tests__/                  # Foundation & governance safety tests
└── src/
    ├── config/                 # Declarative YAML configs
    ├── __tests__/              # Unit & contract tests (offline)
    └── coursework_dl/
        ├── domain/             # Contracts, tensor shape trace, patch-size complexity
        ├── application/        # Inference, occlusion, ViT-vs-CNN benchmark pipelines
        ├── infrastructure/     # Pretrained ViT-B/16 & ResNet-50 loaders, Attention Rollout, storage
        └── presentation/       # CLI, notebook API, figures & report tables
```

---

## 6. Installation / Run / Test

### 6.1 Data setup (CW-01)
Đặt 10–20 ảnh RGB có nhãn ImageNet-1K vào `.data/course_work/images/` kèm tệp `manifest.json` (ghi rõ nguồn ảnh, nhãn ground truth và mã băm SHA-256).

### 6.2 Environment setup (Windows PowerShell)
```powershell
cd "<root_repo>"
.\.venv\Scripts\Activate.ps1
python -m pip install torch torchvision numpy matplotlib scikit-learn Pillow jupyterlab ipykernel pytest nbformat nbclient
```

### 6.3 Run (sau khi hoàn tất CW-02 → CW-04)
```powershell
cd "<root_repo>"
.\.venv\Scripts\Activate.ps1
python -m jupyterlab
# Mở src/coursework/notebook/notebook_coursework.ipynb → Restart Kernel and Run All Cells
```

### 6.4 Test (offline, không tải trọng số)
```powershell
cd "<root_repo>\src\coursework"
$env:PYTHONPATH = "src"
python -m pytest -q src/__tests__ __tests__ commons/__tests__ notebook/__tests__
```

---

## 7. Example input → output

- **Input:** Ảnh RGB kích thước bất kỳ → chuẩn hóa thành tensor `(1, 3, 224, 224)` theo `ViT_B_16_Weights.IMAGENET1K_V1.transforms()`.
- **Tensor trace (ViT-B/16):** `(3, 224, 224)` → `196` patches `(196, 768)` → prepend `[CLS]` `(197, 768)` → `+ PosEmb` `(197, 768)` → 12 Transformer Encoder blocks `(197, 768)` → lấy `[CLS]` `(1, 768)` → MLP Head `(1, 1000)` logits.
- **Output:** Top-5 nhãn & xác suất của `ViT-B/16` và `ResNet-50`, bảng ảnh hưởng che khuất $\Delta P(y_{\text{true}})$, và bản đồ Attention Rollout.

---

## 8. Results

Chưa có kết quả thực nghiệm thật ở giai đoạn lập kế hoạch (`CW-00`). Mọi số liệu sẽ chỉ được ghi sau khi chạy thực tế trên bộ 10–20 ảnh ở `CW-03`.

| Giai đoạn WBS | Trạng thái | Bằng chứng |
| --- | --- | --- |
| `CW-00` · Kế hoạch, ADR, Audit & 21-Step Tracker | **DONE** | `plan_overview.html`, `plan_detail.html`, `docs/pipeline_21_steps.md`, `ADR-CW-TRAIN-001`, `audit-training-lifecycle.md` |
| `CW-01` · Bộ 10–20 ảnh ImageNet-1K + `manifest.json` | **PENDING** | `.data/course_work/` |
| `CW-02` · Core `coursework_dl` + Unit tests offline | **PENDING** | `src/coursework/src/coursework_dl/` |
| `CW-03` · Demo ViT-B/16 vs ResNet-50 + Occlusion + Rollout | **PENDING** | `artifacts/runs/<run_id>/` |
| `CW-04` · Notebook demo + Test 4 tầng | **PENDING** | `notebook_coursework.ipynb` |
| `CW-05` · Slide báo cáo HTML/PDF & Tài liệu tham khảo | **PENDING** | `docs/description&report/report/coursework/vit_slides.html` |

---

## 9. Limitations

- Bộ demo 10–20 ảnh mang tính minh họa có kiểm soát và phân tích lỗi định tính/định lượng trên mẫu nhỏ, không đại diện cho đánh giá benchmark toàn bộ ImageNet-1K (50.000 ảnh).
- Attention Rollout chỉ phản ánh đường lan truyền trọng số chú ý, không tự động là bằng chứng nhân quả đầy đủ (theo Jain & Wallace 2019); luôn phải đối chiếu cùng thí nghiệm can thiệp occlusion.
- Môi trường CPU chạy suy luận 10–20 ảnh nhanh, nhưng nếu mở rộng fine-tuning cần GPU hoặc giới hạn số epoch nhỏ.

---

## 10. Future improvements

- Mở rộng sang so sánh thêm **DeiT** / **Swin Transformer** (hierarchical shifted windows) để phân tích cách giảm độ phức tạp từ $O(N^2)$ xuống tuyến tính theo kích thước ảnh.
- Bổ sung phương pháp giải thích dựa trên gradient (Grad-CAM / Transformer Attribution) đối chiếu với Attention Rollout.
- Thực nghiệm fine-tuning ViT-B/16 trên tập dữ liệu nhỏ (ví dụ FashionMNIST/CIFAR-10) để minh họa thực tế Phần 8 (Pretraining & Fine-tuning).

---

## 11. Troubleshooting

- `ModuleNotFoundError: coursework_dl` → chạy từ `src/coursework` với `$env:PYTHONPATH = "src"` hoặc cài đặt bằng `pip install -e .`.
- Lỗi tải trọng số pretrained (`URLError`) → kiểm tra kết nối mạng ở lần chạy `CW-03` đầu tiên để `torchvision` cache trọng số cục bộ; các unit test offline luôn chạy với `pretrained=False`.
- Sai lệch xác suất giữa ảnh gốc và ảnh che khuất → đảm bảo cả hai đều đi qua đúng một hàm `weights.transforms()` và chỉ khác nhau ở bước áp mặt nạ occlusion.
