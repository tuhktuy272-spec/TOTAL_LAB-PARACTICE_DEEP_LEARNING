<h1 align="center">🧪 lab_1 / notebook / __tests__</h1>

<p align="center">
  <img src="https://img.shields.io/badge/pytest-3%20passed-0A9EDC?style=flat-square&logo=pytest&logoColor=white" alt="pytest" />
  <img src="https://img.shields.io/badge/nbformat-structure-4B8BBE?style=flat-square" alt="nbformat" />
  <img src="https://img.shields.io/badge/nbclient-clean%20kernel-16324F?style=flat-square" alt="nbclient" />
</p>

<hr />

<h2>🎯 Nhóm test này kiểm tra gì?</h2>
<p>Hai việc tách biệt: <strong>cấu trúc &amp; vệ sinh mã nguồn</strong> của notebook/module (đọc tĩnh JSON và mã nguồn) và <strong>chạy thật</strong> notebook bằng kernel sạch <code>dl-lab1</code> ở chế độ smoke test cô lập.</p>

<h2>📦 Chứa gì?</h2>
<table>
  <thead><tr><th>Tệp</th><th>Số test</th><th>Phạm vi</th></tr></thead>
  <tbody>
    <tr><td><code>test_notebook.py</code></td><td>2</td><td>Notebook hợp lệ (<code>nbformat</code> v4), cú pháp AST + <code>tokenize</code> 0 comment/docstring/icon cho mọi tệp <code>.py</code>, code cell và CSS scope <code>.lab1-table</code>.</td></tr>
    <tr><td><code>test_run_notebook.py</code></td><td>1</td><td>Chạy sạch notebook bằng <code>NotebookClient</code> (<code>kernel_name="dl-lab1"</code>, <code>DL_LAB1_SMOKE_TEST=1</code>, <code>allow_errors=False</code>) ghi vào <code>tmp_path</code> và xác nhận 0 lỗi.</td></tr>
  </tbody>
</table>

<h2>▶️ Cách chạy</h2>
<pre><code class="language-powershell">cd "&lt;root_repo&gt;\src\lab"
pytest -q --import-mode=importlib lab_1/notebook/__tests__</code></pre>

<h2>🔍 Nguyên tắc</h2>
<ul>
  <li><strong>Kiểm tra cấu trúc</strong> ≠ <strong>chạy thật</strong>. Test cấu trúc không thay thế cho chạy kernel sạch.</li>
  <li>Notebook gốc không bị sửa; mọi đầu ra đặt trong <code>tmp_path</code>.</li>
</ul>

<hr />
<p align="center"><em>Lab 1 · notebook tests</em></p>
