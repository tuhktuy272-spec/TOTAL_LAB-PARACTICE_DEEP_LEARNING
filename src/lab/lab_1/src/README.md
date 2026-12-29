<h1 align="center">🧠 lab_1 / src</h1>

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-2.16.0%2Bcpu-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/NumPy-2.5.5-013243?style=flat-square&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/Matplotlib-Visualization-11557C?style=flat-square" alt="Matplotlib" />
  <img src="https://img.shields.io/badge/tests-69%20passed-0A9EDC?style=flat-square&logo=pytest&logoColor=white" alt="pytest" />
</p>

<hr />

<h2>🎯 Tầng này làm gì?</h2>
<p>Chứa toàn bộ <strong>logic Deep Learning, huấn luyện, đánh giá, trực quan và xuất tệp</strong> của Lab 1. Notebook chỉ điều phối; mọi module không tạo side effect khi import.</p>

<h2>📦 Chứa gì?</h2>
<table>
  <thead><tr><th>Tệp / thư mục</th><th>Trách nhiệm</th></tr></thead>
  <tbody>
    <tr><td><code>data.py</code></td><td>Tải FashionMNIST, tách phân tầng 48k/12k/10k, tạo DataLoader và tính SHA-256 dữ liệu nguồn.</td></tr>
    <tr><td><code>models.py</code></td><td>Định nghĩa <code>FashionMLP</code>, khởi tạo He/Xavier và đếm tham số chính xác.</td></tr>
    <tr><td><code>trainer.py</code></td><td>Cố định seed, huấn luyện từng epoch, lưu/nạp checkpoint <code>weights_only=True</code> và kiểm tra parity.</td></tr>
    <tr><td><code>metrics.py</code></td><td>Suy luận không gradient, tính Accuracy/Precision/Recall/F1, Confusion Matrix 10×10 và chọn mẫu đúng/sai.</td></tr>
    <tr><td><code>experiments.py</code></td><td>Điều phối tuần tự 5 cấu hình <code>EXP-00..EXP-04</code> trên cùng <code>Train/Val</code> và chọn mô hình tốt nhất.</td></tr>
    <tr><td><code>figures.py</code></td><td>Dựng 6 biểu đồ Matplotlib từ kết quả đo thật.</td></tr>
    <tr><td><code>html_visualize/</code></td><td><code>tables.py</code> và <code>theme.css</code> (<code>.lab1-table</code>, xem <a href="html_visualize/README.md">html_visualize/README.md</a>).</td></tr>
    <tr><td><code>export.py</code></td><td>Mở <code>output/&lt;run_id&gt;/</code>, chặn ghi vùng cấm, xuất và xác minh manifest/CSV/PNG.</td></tr>
    <tr><td><code>__tests__/</code></td><td>7 tệp unit test (69 test).</td></tr>
  </tbody>
</table>

<h2>🔍 Quy ước dữ liệu</h2>
<ul>
  <li>Batch ảnh dạng <code>torch.float32 (B, 1, 28, 28)</code> trong dải <code>[-1, 1]</code>; nhãn dạng <code>torch.int64 (B,)</code> trong <code>0..9</code>.</li>
  <li>Ma trận nhầm lẫn dùng hàng = nhãn thực tế (<code>Actual</code>), cột = nhãn dự đoán (<code>Predicted</code>).</li>
  <li>Tập <code>Test</code> tách biệt hoàn toàn khỏi <code>trainer.py</code> và <code>experiments.py</code>.</li>
</ul>

<hr />
<p align="center"><em>Lab 1 · src</em></p>
