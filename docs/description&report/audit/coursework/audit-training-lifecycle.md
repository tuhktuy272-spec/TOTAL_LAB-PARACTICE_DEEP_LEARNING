# Audit · Coursework Vision Transformer (ViT) — Hiện trạng (AS-IS → TO-BE)

**Ngày kiểm toán:** 2026-12-29 · **Đề tài:** Vision Transformer (ViT) · **Phạm vi:** Tài liệu kế hoạch, quy chuẩn 21 bước, cấu trúc mã nguồn `src/coursework/`, dữ liệu demo `.data/course_work/` và bộ kiểm thử.

---

## 1. AS-IS (Hiện trạng sau khi chốt đề tài ViT)

| Thành phần | Trạng thái | Bằng chứng |
|---|---|---|
| `docs/plan/plan_overview/coursework/plan_overview.html` | **DONE** | Đã viết đầy đủ 10 phần lý thuyết ViT, bảng tensor `224×224`, bảng ViT vs CNN, demo 10–20 ảnh, occlusion ≥ 3 ca, 4 sản phẩm nộp & trích dẫn. |
| `docs/plan/plan_detail/coursework/plan_detail.html` | **DONE** | Đã viết đầy đủ kiến trúc `coursework_dl`, hợp đồng module, kiểm chứng `Flatten+Linear == Conv2d`, Attention Rollout + caveat, test 4 lớp & WBS `CW-00..CW-05`. |
| `docs/pipeline_21_steps.md` | **DONE** | Đã khởi tạo bảng theo dõi 21 bước riêng cho Coursework ViT (các bước chỉ thuộc train đã đánh dấu `N/A + Lý do`). |
| `docs/description&report/architecture/adr/coursework/ADR-CW-TRAIN-001-training-lifecycle.md` | **DONE** | Đã cập nhật theo kiến trúc `coursework_dl` cho ViT-B/16 pretrained inference + occlusion + optional fine-tuning. |
| `src/coursework/README.md` | **DONE** | Đã cập nhật đúng đề tài Vision Transformer (ViT) và danh mục tài liệu liên quan. |
| `.data/course_work/` | **PENDING (`CW-01`)** | Chưa có 10–20 ảnh thử nghiệm có nhãn ImageNet-1K và tệp `manifest.json`. |
| `src/coursework/src/coursework_dl/` | **PENDING (`CW-02`)** | Chưa triển khai mã nguồn `coursework_dl` (các tệp cũ của khuôn mẫu gốc đã được làm sạch nội dung). |
| `src/coursework/notebook/notebook_coursework.ipynb` | **PENDING (`CW-04`)** | Đang là notebook rỗng chờ dựng giao diện gọi `coursework_dl`. |
| `src/coursework/__tests__/` & `src/__tests__/` | **PENDING (`CW-02..CW-04`)** | Chưa triển khai bộ test 4 lớp cho `coursework_dl`. |
| Môi trường Python `.venv` | **READY** | `D:\dự án học computer vision\deep learning\.venv\Scripts\python.exe` đã có sẵn `torch 2.16.0+cpu`, `torchvision 0.29.2+cpu`, `numpy`, `matplotlib`, `scikit-learn`, `pytest`, `nbformat`, `nbclient`, `ipykernel`. |

---

## 2. TO-BE (Mục tiêu nghiệm thu theo WBS `CW-00 → CW-05`)

| Giai đoạn | Hạng mục mục tiêu | Tiêu chí nghiệm thu |
|---|---|---|
| `CW-00` | Khóa tài liệu kế hoạch, ADR, 21-step tracker | Đủ 10 phần lý thuyết, 6 yêu cầu bắt buộc, 0 tham chiếu tồn dư ngoài đề tài Deep Learning. |
| `CW-01` | Tập dữ liệu demo 10–20 ảnh + `manifest.json` | 10–20 ảnh RGB hợp lệ kèm nhãn ImageNet-1K, nguồn trích dẫn rõ ràng, mã băm `sha256`, không trùng lặp. |
| `CW-02` | Core package `coursework_dl` + Unit tests offline | Kiểm chứng `Flatten+Linear == Conv2d` (`max_abs_diff < 1e-5`), tensor trace khớp 100% bảng đề tài, bảng `patch_size` (`32/16/8`), `pytest` xanh 100%. |
| `CW-03` | Pretrained ViT-B/16 vs ResNet-50 + Occlusion + Attention Rollout | Chạy thực nghiệm đầy đủ trên 10–20 ảnh; xuất bảng Top-5, ít nhất 3 ca phân tích occlusion, Attention Rollout kèm chú thích giới hạn giải thích. |
| `CW-04` | Notebook demo + Test 4 lớp (gồm 0-comment/0-docstring/0-icon) | `notebook_coursework.ipynb` chạy đầu-cuối không lỗi bằng `nbclient`, vượt qua toàn bộ kiểm tra chất lượng mã. |
| `CW-05` | Báo cáo HTML / Slide PDF-PPTX + Danh sách tài liệu tham khảo | Số liệu khớp 100% với `artifacts/`, đủ 4 sản phẩm nộp. |

---

## 3. Rủi ro & Điểm cần lưu ý

1. **Tải trọng số pretrained (`vit_b_16`, `resnet50`):** Cần kết nối mạng một lần ở giai đoạn `CW-03` để cache trọng số `torchvision` vào thư mục cache cục bộ, sau đó chạy offline hoàn toàn.
2. **Thư mục cũ chưa xóa trong `src/coursework/`:** Các thư mục khuôn mẫu cũ (như `src/coursework/src/coursework_cv/` hoặc `notebook/eda/...`) hiện đang để trống nội dung và **chưa xóa** theo nguyên tắc bảo toàn file/thư mục của nhóm; chỉ dọn dẹp khi có sự đồng ý rõ ràng của nhóm ở bước triển khai `CW-02`.
3. **Kỷ luật kiểm chứng:** Chưa chạy thực nghiệm thật ở giai đoạn lập kế hoạch — tuyệt đối không ghi trước số liệu Top-1/Top-5 hay kết quả occlusion giả định.
