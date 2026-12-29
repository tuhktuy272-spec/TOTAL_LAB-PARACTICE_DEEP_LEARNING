# Nhật ký triển khai Agent · Coursework — Vision Transformer (ViT)

Thư mục này lưu nhật ký làm việc theo từng giai đoạn cho **Coursework môn Deep Learning (Đề tài: Vision Transformer — ViT)**, tuân thủ bộ quy chuẩn `docs/pipeline_21_steps.md` và kế hoạch chi tiết tại `docs/plan/plan_detail/coursework/plan_detail.html`.

| # | Tệp nhật ký | Giai đoạn WBS | Trạng thái | Ghi chú |
|---:|---|---|---|---|
| 1 | `01_environment_audit.md` | `CW-00` | Pending | Kiểm toán môi trường `.venv`, phiên bản PyTorch/Torchvision và cache trọng số pretrained. |
| 2 | `02_data_pipeline_log.md` | `CW-01` | Pending | Chuẩn bị 10–20 ảnh ImageNet-1K, kiểm tra toàn vẹn & tạo `manifest.json`. |
| 3 | `03_notebook_scaffolding_log.md` | `CW-04` | Pending | Dựng `notebook_coursework.ipynb` gọi `coursework_dl.presentation.notebook_api`. |
| 4 | `04_training_lifecycle_implementation_log.md` | `CW-02 / CW-03` | Pending | Triển khai `coursework_dl`, kiểm chứng `Flatten+Linear == Conv2d`, inference ViT-B/16 vs ResNet-50, occlusion & Attention Rollout. |
| 5 | `05_test_execution_log.md` | `CW-02..CW-04` | Pending | Kết quả chạy bộ test 4 lớp (`pytest`) & `nbclient` smoke test. |
| 6 | `06_error_remediation_log.md` | `CW-03..CW-05` | Pending | Ghi nhận lỗi phát sinh (nếu có) và cách khắc phục. |
| 7 | `07_documentation_log.md` | `CW-05` | In Progress | Đã hoàn tất `plan_overview.html`, `plan_detail.html`, `docs/pipeline_21_steps.md`, `src/coursework/README.md`, ADR và Audit cho đề tài ViT. |
