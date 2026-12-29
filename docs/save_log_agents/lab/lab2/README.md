<h1 align="center">📓 Agent Session Log · Lab 2</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Deep%20Learning-Lab%202-16324F?style=flat-square" alt="Lab 2" />
  <img src="https://img.shields.io/badge/session-2026--12--29-4B8BBE?style=flat-square" alt="session date" />
  <img src="https://img.shields.io/badge/status-completed-2EA44F?style=flat-square" alt="status" />
  <img src="https://img.shields.io/badge/tests-28%20passed-0A9EDC?style=flat-square&logo=pytest&logoColor=white" alt="pytest" />
</p>

<hr />

<h2>🎯 Mục đích</h2>
<p>Lưu lại nhật ký phiên làm việc giữa Owner và AI agent cho <strong>Lab 2 · Kiến trúc mạng có sẵn, Transfer Learning, Fine-tuning &amp; TensorBoard trên CIFAR-10</strong>: đã làm gì, theo thứ tự nào và bằng bằng chứng thực thi nào.</p>

<h2>📦 Danh sách log</h2>
<table>
  <thead><tr><th>#</th><th>Tệp</th><th>Nội dung</th></tr></thead>
  <tbody>
    <tr><td>01</td><td><code>01_environment_audit.md</code></td><td>Audit môi trường <code>.venv</code>, cài <code>tensorboard 2.22.0</code>, kernel <code>dl-lab2</code>, tải CIFAR-10 và cache 3 trọng số ImageNet.</td></tr>
    <tr><td>02</td><td><code>02_implementation_log.md</code></td><td>Triển khai tuần tự <code>IMP-00 → IMP-09</code> cho 11 tệp mã nguồn/CSS của package <code>lab_2</code>.</td></tr>
    <tr><td>03</td><td><code>03_notebook_execution_log.md</code></td><td>Dựng và chạy thật <code>notebook_lab2.ipynb</code> trên CIFAR-10 với 3 kiến trúc pretrained và TensorBoard.</td></tr>
    <tr><td>04</td><td><code>04_test_execution_log.md</code></td><td>Các lần chạy <code>pytest</code> 4 tầng và kết quả cuối (28 passed, 0 failed).</td></tr>
    <tr><td>05</td><td><code>05_error_remediation_log.md</code></td><td>Các lỗi gặp phải (Matplotlib TkAgg, escape dấu ngoặc kép, <code>IPYTHONDIR</code> sandbox) và cách xử lý.</td></tr>
    <tr><td>06</td><td><code>06_documentation_log.md</code></td><td>Đồng bộ tài liệu kiến trúc 11 mục, audit, report HTML, 9 README và bộ log.</td></tr>
  </tbody>
</table>

<h2>🧾 Tóm tắt phiên</h2>
<ul>
  <li>🔍 Dữ liệu: tải CIFAR-10 vào <code>.data/lab/lab2/cifar-10-batches-py/</code> (50k train / 10k test) và dọn tệp nén <code>.tar.gz</code> thừa.</li>
  <li>⚙️ Môi trường: Python 3.14.3, PyTorch 2.16.0+cpu, torchvision 0.29.2+cpu, TensorBoard 2.22.0, pytest 9.2.0, nbclient; đăng ký kernel <code>dl-lab2</code>.</li>
  <li>🧠 Triển khai: 10 module Python + 1 CSS + 10 tệp kiểm thử 4 tầng (0 comment / 0 docstring / 0 icon).</li>
  <li>📓 Notebook: 20 cell (8 Markdown + 12 Code <code>C01–C12</code>), bảng HTML tiếng Việt có dấu chuẩn, <code>DenseNet-121 (HP-BS-32) Test Acc = 81.80%</code> (+15.60% so với Baseline TL <code>66.20%</code>), 7 event files TensorBoard.</li>
  <li>🧪 Kiểm thử: <strong>28 passed</strong>, 0 failed, 0 skipped.</li>
</ul>

<hr />
<p align="center"><em>Log do AI agent ghi lại · Deep Learning · 2026</em></p>
