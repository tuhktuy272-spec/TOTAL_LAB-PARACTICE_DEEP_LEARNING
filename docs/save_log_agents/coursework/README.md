<h1 align="center">📓 Agent Session Log · Coursework</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Deep%20Learning-Coursework-16324F?style=flat-square" alt="Coursework" />
  <img src="https://img.shields.io/badge/topic-Vision%20Transformer%20(ViT)-EE4C2C?style=flat-square" alt="ViT" />
  <img src="https://img.shields.io/badge/session-2026--12--29-4B8BBE?style=flat-square" alt="session date" />
  <img src="https://img.shields.io/badge/status-planning--done-8A5A00?style=flat-square" alt="status" />
</p>

<hr />

<h2>🎯 Mục đích</h2>
<p>Lưu lại nhật ký phiên làm việc giữa Owner và AI agent cho <strong>Coursework · Vision Transformer (ViT)</strong>: đã làm gì, theo thứ tự nào, bằng bằng chứng nào. Đây là log lịch sử, không phải tài liệu thiết kế (tài liệu thiết kế nằm ở <code>docs/plan/</code> và <code>docs/description&amp;report/</code>).</p>

<h2>📦 Danh sách log</h2>
<table>
  <thead><tr><th>#</th><th>Tệp</th><th>Giai đoạn WBS</th><th>Trạng thái</th><th>Nội dung</th></tr></thead>
  <tbody>
    <tr><td>01</td><td><code>01_environment_audit.md</code></td><td><code>CW-00</code></td><td>Pending</td><td>Kiểm toán môi trường <code>.venv</code>, phiên bản PyTorch/Torchvision và cache trọng số pretrained.</td></tr>
    <tr><td>02</td><td><code>02_data_pipeline_log.md</code></td><td><code>CW-01</code></td><td>Pending</td><td>Chuẩn bị 10–20 ảnh ImageNet-1K tại <code>.data/course_work/</code>, kiểm tra toàn vẹn &amp; tạo <code>manifest.json</code>.</td></tr>
    <tr><td>03</td><td><code>03_notebook_scaffolding_log.md</code></td><td><code>CW-04</code></td><td>Pending</td><td>Dựng <code>notebook_coursework.ipynb</code> gọi <code>coursework_dl.presentation.notebook_api</code>.</td></tr>
    <tr><td>04</td><td><code>04_training_lifecycle_implementation_log.md</code></td><td><code>CW-02 / CW-03</code></td><td>Pending</td><td>Triển khai <code>coursework_dl</code>, kiểm chứng <code>Flatten+Linear == Conv2d</code>, inference ViT-B/16 vs ResNet-50, occlusion &amp; Attention Rollout.</td></tr>
    <tr><td>05</td><td><code>05_test_execution_log.md</code></td><td><code>CW-02..CW-04</code></td><td>Pending</td><td>Kết quả chạy bộ test 4 tầng (<code>pytest</code>) &amp; <code>nbclient</code> smoke test.</td></tr>
    <tr><td>06</td><td><code>06_error_remediation_log.md</code></td><td><code>CW-03..CW-05</code></td><td>Pending</td><td>Ghi nhận lỗi phát sinh (nếu có), nguyên nhân xác nhận và cách sửa tối thiểu.</td></tr>
    <tr><td>07</td><td><code>07_documentation_log.md</code></td><td><code>CW-05</code></td><td>In Progress</td><td>Tổng hợp tài liệu đã viết: <code>plan_overview.html</code>, <code>plan_detail.html</code>, <code>pipeline_21_steps.md</code>, ADR, Audit và README.</td></tr>
  </tbody>
</table>

<h2>🧾 Tóm tắt phiên</h2>
<ul>
  <li>🔍 Kế hoạch: hoàn thiện <code>plan_overview.html</code> (10 phần lý thuyết ViT, bảng tensor 224×224, bảng ViT vs CNN, 4 sản phẩm nộp) và <code>plan_detail.html</code> (kiến trúc <code>coursework_dl</code>, WBS <code>CW-00..CW-05</code>).</li>
  <li>📋 Chuẩn hóa: khởi tạo <code>docs/pipeline_21_steps.md</code>, cập nhật <code>ADR-CW-TRAIN-001-training-lifecycle.md</code>, <code>audit-training-lifecycle.md</code> và <code>src/coursework/README.md</code>.</li>
  <li>🚧 Trạng thái thực thi: chưa chạy thực nghiệm thật (<code>CW-01 → CW-05</code> đang chờ triển khai).</li>
</ul>

<hr />
<p align="center"><em>Log do AI agent ghi lại · Deep Learning · 2026</em></p>
