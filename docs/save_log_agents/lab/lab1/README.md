<h1 align="center">📓 Agent Session Log · Lab 1</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Deep%20Learning-Lab%201-16324F?style=flat-square" alt="Lab 1" />
  <img src="https://img.shields.io/badge/session-2026--12--28%2F29-4B8BBE?style=flat-square" alt="session date" />
  <img src="https://img.shields.io/badge/status-completed-2EA44F?style=flat-square" alt="status" />
  <img src="https://img.shields.io/badge/tests-83%20passed-0A9EDC?style=flat-square&logo=pytest&logoColor=white" alt="pytest" />
</p>

<hr />

<h2>🎯 Mục đích</h2>
<p>Lưu lại nhật ký phiên làm việc giữa Owner và AI agent cho <strong>Lab 1 · Phân loại ảnh FashionMNIST bằng PyTorch</strong>: đã làm gì, theo thứ tự nào và bằng bằng chứng thực thi nào.</p>

<h2>📦 Danh sách log</h2>
<table>
  <thead><tr><th>#</th><th>Tệp</th><th>Nội dung</th></tr></thead>
  <tbody>
    <tr><td>01</td><td><code>01_environment_audit.md</code></td><td>Audit repo, môi trường <code>.venv</code>, dữ liệu FashionMNIST, kernel <code>dl-lab1</code>.</td></tr>
    <tr><td>02</td><td><code>02_implementation_log.md</code></td><td>Triển khai tuần tự <code>IMP-00 → IMP-09</code>.</td></tr>
    <tr><td>03</td><td><code>03_notebook_execution_log.md</code></td><td>Dựng và chạy thật <code>notebook_lab1.ipynb</code> trên 60k/10k FashionMNIST.</td></tr>
    <tr><td>04</td><td><code>04_test_execution_log.md</code></td><td>Các lần chạy <code>pytest</code> 4 tầng và kết quả cuối (83 passed).</td></tr>
    <tr><td>05</td><td><code>05_error_remediation_log.md</code></td><td>Các lỗi gặp phải (BOM UTF-8, <code>IPYTHONDIR</code> sandbox, sklearn warning) và cách xử lý.</td></tr>
    <tr><td>06</td><td><code>06_documentation_log.md</code></td><td>Các tài liệu plan, README, ADR, audit và bộ log đã hoàn thiện.</td></tr>
  </tbody>
</table>

<h2>🧾 Tóm tắt phiên</h2>
<ul>
  <li>🔍 Audit: dọn sạch nội dung CV cũ; di chuyển bộ FashionMNIST (8 tệp raw, ~85 MB sau giải nén) vào đúng <code>.data/lab/lab1/FashionMNIST/raw/</code>.</li>
  <li>⚙️ Môi trường: Python 3.14.3, PyTorch 2.16.0+cpu, torchvision 0.29.2+cpu, NumPy 2.5.5, Matplotlib 3.11.2, scikit-learn 1.10.0, pytest 9.2.0, nbclient 0.11.0; đăng ký kernel <code>dl-lab1</code>.</li>
  <li>🧠 Triển khai: 10 module cốt lõi + CSS + 11 tệp kiểm thử 4 tầng (0 comment / 0 docstring / 0 icon).</li>
  <li>📓 Notebook: 21 cell (9 Markdown + 12 Code <code>C01–C12</code>), chạy thật hoàn tất trong 6m 42s trên CPU, <code>EXP-04 Test Acc = 88.51%</code>.</li>
  <li>🧪 Kiểm thử: <strong>83 passed</strong>, 0 failed, 0 skipped.</li>
</ul>

<hr />
<p align="center"><em>Log do AI agent ghi lại · Deep Learning · 2026</em></p>
