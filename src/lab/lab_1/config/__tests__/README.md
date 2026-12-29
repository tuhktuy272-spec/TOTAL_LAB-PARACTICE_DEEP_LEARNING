<h1 align="center">🧪 lab_1 / config / __tests__</h1>

<p align="center">
  <img src="https://img.shields.io/badge/pytest-10%20passed-0A9EDC?style=flat-square&logo=pytest&logoColor=white" alt="pytest" />
  <img src="https://img.shields.io/badge/tmp__path-isolated-4B8BBE?style=flat-square" alt="tmp_path" />
</p>

<hr />

<h2>🎯 Nhóm test này kiểm tra gì?</h2>
<p>Toàn bộ hành vi của tầng <code>config</code>: đường dẫn mặc định độc lập <code>cwd</code>, biến môi trường <code>DL_LAB1_DATA_DIR</code> / <code>DL_LAB1_OUTPUT_ROOT</code> chặn đường dẫn tương đối và tính hợp lệ của 5 cấu hình <code>EXP-00..EXP-04</code>.</p>

<h2>📦 Chứa gì?</h2>
<table>
  <thead><tr><th>Tệp</th><th>Số test</th><th>Phạm vi</th></tr></thead>
  <tbody>
    <tr><td><code>test_config.py</code></td><td>10</td><td>Quan hệ <code>ROOT ↔ LAB_DIR</code>, override env tuyệt đối, từ chối đường dẫn tương đối, đủ 10 tên lớp FashionMNIST, tính hợp lệ của <code>BASELINE_SPEC</code> và <code>EXPERIMENT_SPECS</code>.</td></tr>
  </tbody>
</table>

<h2>▶️ Cách chạy</h2>
<pre><code class="language-powershell">cd "&lt;root_repo&gt;\src\lab"
pytest -q --import-mode=importlib lab_1/config/__tests__</code></pre>

<h2>🔍 Nguyên tắc</h2>
<ul>
  <li>Không cần dữ liệu FashionMNIST thật để chạy nhóm này.</li>
  <li>Dùng <code>monkeypatch</code> và <code>tmp_path</code> để cô lập môi trường, không đụng repo.</li>
</ul>

<hr />
<p align="center"><em>Lab 1 · config tests</em></p>
