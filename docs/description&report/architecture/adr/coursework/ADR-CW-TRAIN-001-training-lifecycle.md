# ADR-CW-TRAIN-001 · Coursework ViT Experiment Lifecycle, Pretrained Inference & Optional Fine-Tuning Engine

| Field | Value |
|---|---|
| Status | Accepted for Coursework · Vision Transformer (ViT) |
| Date | 2026-12-29 |
| Subproject | Deep Learning · Coursework — Vision Transformer (ViT) |
| Scope | `src/coursework/src/coursework_dl/{domain,application,infrastructure,presentation}` |
| Verification | Pending implementation (`CW-00` → `CW-05`) |

## Context

Đề tài Coursework môn Deep Learning là **Vision Transformer (ViT)** với hai nhóm thực nghiệm chính:
1. **Nhóm bắt buộc (Core Demo):** Chạy suy luận (inference) bằng mô hình pretrained **ViT-B/16** (`torchvision.models.vit_b_16`, trọng số `IMAGENET1K_V1`) và mô hình đối chiếu **ResNet-50** (`IMAGENET1K_V2`) trên **10–20 ảnh** có nhãn ImageNet-1K, kiểm chứng toán học `Flatten + Linear == Conv2d(kernel_size=16, stride=16)`, thực hiện thí nghiệm **che khuất vùng ảnh (occlusion)** (phân tích ≥ 3 trường hợp) và **Attention Rollout** (kèm cảnh báo lý thuyết).
2. **Nhóm mở rộng tùy chọn (Optional Fine-Tuning):** Khi nhóm cần minh họa thực nghiệm bước **Pretraining & Fine-tuning** (Phần 8), hệ thống có thể tái sử dụng cùng một vòng lặp huấn luyện chuẩn hóa, đầy đủ checkpoint và chống rò rỉ dữ liệu.

Nếu tách rời quy trình lưu vết (run manifest, seed, phiên bản trọng số, tiền xử lý) giữa inference demo và optional fine-tuning, kết quả trên slide/notebook dễ bị lệch số liệu hoặc không tái lập được.

## Decision

1. **Tách rõ 4 tầng Clean Architecture trong `coursework_dl`:**
   - `domain/`: Khai báo hợp đồng dữ liệu (`ImageSample`, `PredictionTopK`, `OcclusionCase`, `TensorShapeStep`, `PatchComplexityRow`, `RunManifest`) và các hàm toán học thuần không phụ thuộc I/O (tính số patch $N = (H/P)(W/P)$, độ dài chuỗi $L = N + 1$, độ phức tạp self-attention $O(L^2 D)$).
   - `application/`: Điều phối luồng `verify_patch_embedding`, `run_pretrained_inference`, `run_occlusion_study`, `run_vit_vs_cnn_benchmark`, và (tùy chọn) `run_finetune_experiment`.
   - `infrastructure/`: Tải mô hình pretrained chuẩn từ `torchvision.models` (`vit_b_16`, `resnet50`) đúng `weights.transforms()`, trích xuất attention weights qua forward hook cho **Attention Rollout**, quản lý lưu trữ nguyên tử (`artifacts/runs/<experiment_id>/<run_id>/`) và checkpoint đầy đủ nếu chạy fine-tuning.
   - `presentation/`: Cung cấp `notebook_api.py` (gọi mỏng từ `notebook_coursework.ipynb`), CLI, và sinh biểu đồ/bảng báo cáo.
2. **Tiền xử lý khóa chặt theo trọng số pretrained:** Mọi lượt inference ViT-B/16 và ResNet-50 bắt buộc dùng đúng cấu hình transform đi kèm `WeightsEnum` (`Resize → CenterCrop(224) → Normalize`), cấm tự ý thay đổi mean/std hoặc resize lệch chuẩn làm sai lệch phân phối đầu vào.
3. **Thí nghiệm Occlusion có kiểm soát:** Chỉ thay đổi duy nhất mặt nạ che khuất (vị trí & kích thước vùng che, màu điền chuẩn mean-pixel hoặc đen), giữ cố định ảnh gốc, pipeline tiền xử lý và trọng số; lưu toàn bộ ảnh gốc, ảnh sau che khuất, Top-5 dự đoán và `ΔP(y_true)`.
4. **Diễn giải Attention trung thực khoa học:** Module `attention_rollout.py` chỉ cung cấp trực quan hóa phân bố trọng số chú ý; mọi báo cáo và biểu đồ đi kèm phải gắn chú thích rằng **attention không tự động là bằng chứng giải thích đầy đủ quyết định của mô hình**, cần đối chiếu cùng kết quả can thiệp occlusion.
5. **Chống rò rỉ & Tái lập 100%:** Tập 10–20 ảnh demo được đóng băng trong `manifest.json` kèm mã băm `sha256` trước khi chạy inference; nếu mở rộng fine-tuning, mọi thống kê/augment chỉ `fit()` trên tập `Train` và giữ nguyên tắc khóa tập `Test` theo `docs/pipeline_21_steps.md`.

## Consequences

- Toàn bộ số liệu đưa vào Slide PDF/PPTX và Notebook demo đều đọc trực tiếp từ `artifacts/` do `coursework_dl` xuất ra, loại bỏ sai lệch sao chép thủ công.
- Logic toán học (tensor trace `224×224 → 196×768 → 197×768 → C logits`, `Flatten+Linear == Conv2d`, occlusion masking) kiểm thử được hoàn toàn offline bằng `pytest` với ảnh tổng hợp trước khi tải trọng số pretrained.
- Môi trường chạy thống nhất sử dụng `.venv` chung tại `D:\dự án học computer vision\deep learning\.venv` (PyTorch + Torchvision + Matplotlib + Pytest).

## Alternatives rejected

- Viết toàn bộ code tải model, che ảnh và vẽ biểu đồ trực tiếp trong các cell notebook rời rạc (khó test tự động, dễ lệch tiền xử lý giữa ảnh gốc và ảnh che khuất).
- Dùng trực tiếp attention map của riêng tầng cuối như bằng chứng giải thích duy nhất mà không kiểm chứng bằng occlusion (vi phạm yêu cầu đề tài và chuẩn mực nghiên cứu).
- Tự chỉnh sửa lại ảnh hoặc chọn lọc ảnh sau khi xem Top-5 để làm đẹp kết quả (vi phạm tính trung thực thực nghiệm).
