<h1 align="center">📓 lab_1 / notebook</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat-square&logo=jupyter&logoColor=white" alt="Jupyter" />
  <img src="https://img.shields.io/badge/kernel-dl--lab1-16324F?style=flat-square" alt="kernel" />
  <img src="https://img.shields.io/badge/cells-9%20MD%20%2B%2012%20code-4B8BBE?style=flat-square" alt="cells" />
  <img src="https://img.shields.io/badge/executed-0%20errors-2EA44F?style=flat-square" alt="executed" />
</p>

<hr />

<h2>🎯 Tầng này làm gì?</h2>
<p>Chứa <strong>notebook chính thức</strong> của Deep Learning Lab 1: kịch bản <code>P00–P07</code> chạy từ đầu đến cuối trên bộ dữ liệu FashionMNIST, hiển thị bảng HTML và xuất đầy đủ artifact.</p>

<h2>📦 Chứa gì?</h2>
<table>
  <thead><tr><th>Tệp</th><th>Nội dung</th></tr></thead>
  <tbody>
    <tr><td><code>notebook_lab1.ipynb</code></td><td>21 cell (9 Markdown + 12 code <code>C01</code>–<code>C12</code>), đã lưu execution outputs. Thứ tự: môi trường → FashionMNIST &amp; lưới mẫu → dựng <code>FashionMLP</code> → huấn luyện Baseline → kiểm chứng checkpoint → so sánh 5 cấu hình → đánh giá cuối Test, Confusion Matrix &amp; mẫu đúng/sai → xuất tệp &amp; chốt manifest.</td></tr>
    <tr><td><code>__tests__/</code></td><td><code>test_notebook.py</code> (2 test cấu trúc &amp; hygiene) và <code>test_run_notebook.py</code> (1 test chạy kernel sạch).</td></tr>
  </tbody>
</table>

<h2>▶️ Cách chạy</h2>
<pre><code class="language-powershell">cd "&lt;root_repo&gt;"
python -m jupyterlab</code></pre>
<p>Mở <code>notebook_lab1.ipynb</code>, chọn kernel <strong>Python 3 (DL Lab 1)</strong>, rồi <em>Restart Kernel and Run All Cells</em>. Mỗi lượt chạy tạo một thư mục mới trong <code>src/lab/lab_1/output/&lt;run_id&gt;/</code>.</p>

<h2>🔍 Cách đọc kết quả</h2>
<ul>
  <li><strong>PASS</strong> — thực thi thành công, kiểm chứng parity/đọc lại PNG/SHA-256 đạt yêu cầu.</li>
  <li><strong>SKIP</strong> — mục tùy chọn hoặc bỏ qua có lý do.</li>
  <li><strong>FAIL</strong> — thực thi lỗi hoặc lệch ngưỡng kiểm chứng.</li>
  <li><strong>UNVERIFIED</strong> — có đầu ra nhưng chưa đủ điều kiện xác minh.</li>
</ul>

<hr />
<p align="center"><em>Lab 1 · notebook</em></p>
