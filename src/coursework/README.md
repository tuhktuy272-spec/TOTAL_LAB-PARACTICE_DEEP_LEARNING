<h1 align="center">DEEP LEARNING · COURSEWORK — VISION TRANSFORMER (ViT)</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Coursework-Vision%20Transformer%20(ViT)-16324F?style=for-the-badge" alt="Coursework ViT" />
  <img src="https://img.shields.io/badge/Model-ViT--B%2F16%20%7C%20ResNet--50-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="ViT-B/16 vs ResNet-50" />
  <img src="https://img.shields.io/badge/Pipeline-21--Step%20Standard-0F766E?style=for-the-badge" alt="21-Step Standard" />
  <img src="https://img.shields.io/badge/Demo-Pretrained%20%2B%20Occlusion%20%2B%20Attention-F37626?style=for-the-badge" alt="Demo" />
</p>

<p align="center"><strong>Giải thích cơ chế xử lý ảnh của Transformer · Theo dõi kích thước tensor · So sánh ViT vs CNN · Demo phân loại &amp; phân tích che khuất</strong></p>

<hr />

<h2>1. Mục tiêu &amp; Phạm vi đề tài</h2>

<p>Bài tập lớn (Coursework) môn <strong>Deep Learning</strong> tập trung vào kiến trúc <strong>Vision Transformer (ViT)</strong> (Dosovitskiy et al., ICLR 2021) với 3 mục tiêu cốt lõi:</p>

<ol>
  <li>Giải thích rõ cơ chế Transformer xử lý dữ liệu hình ảnh thông qua chuỗi patch token.</li>
  <li>Theo dõi chính xác kích thước tensor từ ảnh RGB đầu vào <code>(224×224)</code> đến <code>C logits</code> (đặc biệt kiểm chứng sự tương đương <code>Flatten + Linear</code> ≡ <code>Conv2d(kernel_size=P, stride=P)</code> và phân tích chi phí <code>O(N^2)</code> khi giảm <code>patch size</code>).</li>
  <li>Phân biệt ViT với CNN (Locality, Weight Sharing, Inductive Bias, dữ liệu huấn luyện, chi phí tính toán) và thực hiện <strong>Demo thực nghiệm</strong> bằng ViT pretrained trên <strong>10–20 ảnh</strong> kèm thử nghiệm <strong>che khuất vùng ảnh (occlusion)</strong> và <strong>Attention Rollout</strong> (kèm cảnh báo lý thuyết về giới hạn giải thích của attention).</li>
</ol>

<hr />

<h2>2. Liên kết tài liệu chuẩn</h2>

<table>
  <thead>
    <tr><th>Tài liệu</th><th>Đường dẫn</th><th>Vai trò</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>Plan Overview</strong></td><td><code>docs/plan/plan_overview/coursework/plan_overview.html</code></td><td>Tổng quan 10 phần trình bày, bảng tensor 224×224, bảng ViT vs CNN, yêu cầu demo và 4 sản phẩm nộp.</td></tr>
    <tr><td><strong>Plan Detail</strong></td><td><code>docs/plan/plan_detail/coursework/plan_detail.html</code></td><td>Thiết kế kỹ thuật gói <code>coursework_dl</code>, hợp đồng module, giao thức occlusion, kế hoạch test 4 lớp &amp; WBS <code>CW-00..CW-05</code>.</td></tr>
    <tr><td><strong>Pipeline 21 Bước</strong></td><td><code>docs/pipeline_21_steps.md</code></td><td>Bảng theo dõi chuẩn 21 bước ML/DL áp dụng riêng cho Coursework ViT.</td></tr>
    <tr><td><strong>ADR Kiến trúc</strong></td><td><code>docs/description&amp;report/architecture/adr/coursework/ADR-CW-TRAIN-001-training-lifecycle.md</code></td><td>Quyết định kiến trúc vòng đời thực nghiệm (pretrained inference + optional fine-tuning) của <code>coursework_dl</code>.</td></tr>
    <tr><td><strong>Audit Hiện trạng</strong></td><td><code>docs/description&amp;report/audit/coursework/audit-training-lifecycle.md</code></td><td>Báo cáo kiểm toán hiện trạng AS-IS → TO-BE của mã nguồn Coursework.</td></tr>
    <tr><td><strong>Nhật ký Agent</strong></td><td><code>docs/save_log_agents/coursework/README.md</code></td><td>Chỉ mục nhật ký triển khai từng giai đoạn của Coursework.</td></tr>
  </tbody>
</table>

<hr />

<h2>3. Sản phẩm nộp bắt buộc (4 hạng mục)</h2>

<ol>
  <li><strong>Slide trình bày</strong> (PDF hoặc PPTX) phủ đủ 10 phần lý thuyết, sơ đồ kiến trúc, bảng theo dõi tensor <code>224×224</code>, bảng so sánh ViT vs CNN và kết quả demo.</li>
  <li><strong>Notebook demo</strong> (<code>src/coursework/notebook/</code>) kèm hướng dẫn chạy từng bước, tái lập được trên môi trường <code>.venv</code>.</li>
  <li><strong>Bộ ảnh thử nghiệm (10–20 ảnh)</strong> tại <code>.data/course_work/</code>, bảng kết quả Top-5, ảnh che khuất (occlusion) và <strong>phân tích lỗi tối thiểu 3 trường hợp</strong>.</li>
  <li><strong>Danh sách tài liệu tham khảo</strong> trích dẫn đầy đủ nguồn kiến trúc (Dosovitskiy et al. 2021, Vaswani et al. 2017, He et al. 2016, Abnar &amp; Zuidema 2020, Jain &amp; Wallace 2019), nguồn ảnh và mã nguồn (PyTorch / Torchvision).</li>
</ol>

<hr />

<h2>4. Cấu trúc mục tiêu (WBS CW-00 → CW-05)</h2>

<pre><code>src/coursework/
├── README.md
├── pyproject.toml
├── src/
│   ├── coursework_dl/
│   │   ├── domain/             # Contracts, tensor shape trace, patch-size complexity
│   │   ├── application/        # Inference, occlusion, ViT-vs-CNN benchmark pipelines
│   │   ├── infrastructure/     # Pretrained ViT-B/16 &amp; ResNet-50 loaders, Attention Rollout, storage
│   │   └── presentation/       # CLI, notebook API, figures &amp; report tables
│   └── __tests__/              # Unit &amp; contract tests (4-layer test suite)
├── notebook/
│   └── notebook_coursework.ipynb
├── commons/
│   ├── schemas/                # JSON schemas cho manifest &amp; metrics
│   └── templates/              # HTML/CSS report templates
└── __tests__/                  # Foundation &amp; governance safety tests
</code></pre>

<hr />

<h2>5. Trạng thái hiện tại</h2>

<ul>
  <li><strong>Giai đoạn đã xong:</strong> Chuẩn hóa toàn bộ tài liệu kế hoạch (<code>plan_overview.html</code>, <code>plan_detail.html</code>), bảng theo dõi 21 bước (<code>docs/pipeline_21_steps.md</code>), ADR và Audit theo đúng đề tài <strong>Vision Transformer (ViT)</strong>.</li>
  <li><strong>Bước tiếp theo (<code>CW-01</code>):</strong> Chuẩn bị 10–20 ảnh có nhãn ImageNet-1K vào <code>.data/course_work/</code>, xây dựng gói <code>coursework_dl</code>, bộ test và chạy thực nghiệm trên Notebook demo.</li>
</ul>
