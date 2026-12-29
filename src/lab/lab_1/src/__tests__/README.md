<h1 align="center">🧪 lab_1 / src / __tests__</h1>

<p align="center">
  <img src="https://img.shields.io/badge/pytest-69%20passed-0A9EDC?style=flat-square&logo=pytest&logoColor=white" alt="pytest" />
  <img src="https://img.shields.io/badge/PyTorch-synthetic%20tensors-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/tmp__path-isolated-4B8BBE?style=flat-square" alt="tmp_path" />
</p>

<hr />

<h2>🎯 Nhóm test này kiểm tra gì?</h2>
<p>Toàn bộ 8 module trong <code>src/</code>: dữ liệu, kiến trúc MLP, huấn luyện/checkpoint, chỉ số, điều phối thử nghiệm, xuất tệp và trực quan. Dùng <strong>tensor tổng hợp trong bộ nhớ</strong> và <code>tmp_path</code>.</p>

<h2>📦 Chứa gì?</h2>
<table>
  <thead><tr><th>Tệp</th><th>Số test</th><th>Phạm vi</th></tr></thead>
  <tbody>
    <tr><td><code>test_data.py</code></td><td>16</td><td>Transform <code>[-1, 1]</code>, chia phân tầng không giao nhau, đếm mẫu mỗi lớp, SHA-256 dữ liệu.</td></tr>
    <tr><td><code>test_models.py</code></td><td>19</td><td>Shape logits <code>[B, 10]</code>, các hàm kích hoạt, khởi tạo He/Xavier, đếm tham số, lỗi đầu vào.</td></tr>
    <tr><td><code>test_trainer.py</code></td><td>11</td><td>Seed tất định, huấn luyện 1 epoch, lưu/nạp <code>weights_only=True</code>, parity logits = 0.0.</td></tr>
    <tr><td><code>test_export.py</code></td><td>9</td><td><code>run_id</code> duy nhất, chặn path traversal và <code>NaN/Inf</code>, chống ghi đè, ghi CSV/PNG/manifest.</td></tr>
    <tr><td><code>test_metrics.py</code></td><td>8</td><td>Accuracy/Precision/Recall/F1, hướng trục ma trận nhầm lẫn, lọc mẫu đúng và sai độ tự tin cao.</td></tr>
    <tr><td><code>test_visuals.py</code></td><td>5</td><td>Escape HTML, CSS scope <code>.lab1-table</code>, dựng figure Matplotlib hợp lệ.</td></tr>
    <tr><td><code>test_experiments.py</code></td><td>1</td><td>Chạy suite nhiều cấu hình trên cùng <code>Train/Val</code> và chọn mô hình tốt nhất.</td></tr>
  </tbody>
</table>

<h2>▶️ Cách chạy</h2>
<pre><code class="language-powershell">cd "&lt;root_repo&gt;\src\lab"
pytest -q --import-mode=importlib lab_1/src/__tests__</code></pre>

<h2>🔍 Nguyên tắc</h2>
<ul>
  <li>Không tải mạng hay đụng dữ liệu FashionMNIST thật khi chạy unit test.</li>
  <li>Mọi thao tác ghi tệp đều cô lập trong <code>tmp_path</code>.</li>
</ul>

<hr />
<p align="center"><em>Lab 1 · src tests</em></p>
