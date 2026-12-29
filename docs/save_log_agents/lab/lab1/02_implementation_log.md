<h1 align="center">02 · 🧠 Implementation Log</h1>

<p align="center">
  <img src="https://img.shields.io/badge/phases-IMP--00%20%E2%86%92%20IMP--09-4B8BBE?style=flat-square" alt="phases" />
  <img src="https://img.shields.io/badge/strategy-sequential-16324F?style=flat-square" alt="sequential" />
</p>

<hr />

<h2>🎯 Mục tiêu</h2>
<p>Ghi lại tiến trình triển khai tuần tự <code>IMP-00 → IMP-09</code> của Lab 1 theo đúng <code>plan_detail_lab1.md</code>.</p>

<h2>📦 Tiến trình từng phase</h2>
<table>
  <thead><tr><th>Phase</th><th>Công việc</th><th>Kết quả</th></tr></thead>
  <tbody>
    <tr><td>IMP-00</td><td><code>__init__.py</code>, <code>config/paths.py</code>, <code>config/settings.py</code>, <code>test_config.py</code></td><td>4 passed</td></tr>
    <tr><td>IMP-01</td><td><code>src/data.py</code>, <code>test_data.py</code></td><td>5 passed</td></tr>
    <tr><td>IMP-02</td><td><code>src/models.py</code> (<code>FashionMLP</code>), <code>test_models.py</code></td><td>3 passed</td></tr>
    <tr><td>IMP-03</td><td><code>src/metrics.py</code>, <code>test_metrics.py</code></td><td>4 passed</td></tr>
    <tr><td>IMP-04</td><td><code>src/trainer.py</code> (save/load <code>weights_only=True</code>), <code>test_trainer.py</code></td><td>3 passed</td></tr>
    <tr><td>IMP-05</td><td><code>src/experiments.py</code> (5 cấu hình <code>EXP-00..EXP-04</code>), <code>test_experiments.py</code></td><td>1 passed</td></tr>
    <tr><td>IMP-06</td><td><code>src/figures.py</code>, <code>src/html_visualize/tables.py</code>, <code>theme.css</code>, <code>test_visuals.py</code></td><td>2 passed</td></tr>
    <tr><td>IMP-07</td><td><code>src/export.py</code>, <code>test_export.py</code></td><td>2 passed</td></tr>
    <tr><td>IMP-08</td><td><code>notebook/notebook_lab1.ipynb</code> (<code>C01–C12</code>), <code>test_notebook.py</code>, <code>test_run_notebook.py</code>, <code>test_lab1_flow.py</code></td><td>4 passed</td></tr>
    <tr><td>IMP-09</td><td>Chạy toàn bộ 28 test, chạy thật notebook trên FashionMNIST, hoàn thiện tài liệu</td><td>83 passed · COMPLETED</td></tr>
  </tbody>
</table>

<h2>🔍 Nguyên tắc đã giữ</h2>
<ul>
  <li>Mỗi module một chức năng rõ ràng; không import chéo giữa các lab.</li>
  <li>Lưu riêng <code>state_dict</code> (<code>.pt</code>) + <code>.meta.json</code> để luôn nạp an toàn bằng <code>weights_only=True</code>.</li>
  <li>0 comment, 0 docstring giải thích, 0 icon/emoji trong toàn bộ mã <code>.py</code>, test, <code>.css</code> và code cell notebook.</li>
</ul>

<hr />
<p align="center"><em>Log 02 · Implementation · Deep Learning Lab 1</em></p>
