<h1 align="center">🧪 lab_1 / __tests__</h1>

<p align="center">
  <img src="https://img.shields.io/badge/pytest-1%20passed-0A9EDC?style=flat-square&logo=pytest&logoColor=white" alt="pytest" />
  <img src="https://img.shields.io/badge/integration-cross--module-4B8BBE?style=flat-square" alt="integration" />
  <img src="https://img.shields.io/badge/tmp__path-isolated-2EA44F?style=flat-square" alt="tmp_path" />
</p>

<hr />

<h2>🎯 Nhóm test này kiểm tra gì?</h2>
<p>Kiểm thử <strong>xuyên suốt</strong> toàn bộ pipeline Deep Learning Lab 1 trên dữ liệu tổng hợp trong <code>tmp_path</code>, xác nhận các module phối hợp đúng và mỗi lượt chạy sinh <code>run_id</code> duy nhất.</p>

<h2>📦 Chứa gì?</h2>
<table>
  <thead><tr><th>Tệp</th><th>Số test</th><th>Phạm vi</th></tr></thead>
  <tbody>
    <tr><td><code>test_lab1_flow.py</code></td><td>1</td><td>Chạy tích hợp từ <code>data</code> → <code>models</code> → <code>trainer</code> → <code>experiments</code> → <code>metrics</code> → <code>figures</code> → <code>export</code>; xác nhận checkpoint parity, <code>manifest.json</code> hợp lệ và không ghi ngoài <code>tmp_path</code>.</td></tr>
  </tbody>
</table>

<h2>▶️ Cách chạy</h2>
<pre><code class="language-powershell">cd "&lt;root_repo&gt;\src\lab"
pytest -q --import-mode=importlib lab_1/__tests__</code></pre>

<h2>🔍 Nguyên tắc</h2>
<ul>
  <li>Kiểm tra tích hợp giữa các tầng, không lặp lại chi tiết unit test.</li>
  <li>Dùng dữ liệu tổng hợp trong <code>tmp_path</code>; không đụng dữ liệu thật hay source.</li>
  <li>Khẳng định cả kết quả học máy lẫn giới hạn ghi tệp.</li>
</ul>

<hr />
<p align="center"><em>Lab 1 · integration tests</em></p>
