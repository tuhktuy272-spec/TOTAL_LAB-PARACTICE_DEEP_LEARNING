<h1 align="center">⚙️ lab_1 / config</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.14-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/pathlib-stdlib-4B8BBE?style=flat-square" alt="pathlib" />
  <img src="https://img.shields.io/badge/tests-10%20passed-0A9EDC?style=flat-square&logo=pytest&logoColor=white" alt="pytest" />
</p>

<hr />

<h2>🎯 Tầng này làm gì?</h2>
<p>Đây là <strong>một nơi duy nhất</strong> để khai báo đường dẫn và tham số dùng chung cho toàn bộ Deep Learning Lab 1. Không module nào tự hardcode đường dẫn hay siêu tham số riêng lẻ.</p>

<h2>📦 Chứa gì?</h2>
<table>
  <thead><tr><th>Tệp</th><th>Nội dung</th></tr></thead>
  <tbody>
    <tr><td><code>paths.py</code></td><td><code>LAB_DIR</code>, <code>ROOT</code>, <code>DATA_DIR</code> (<code>.data/lab/lab1</code>), <code>NOTEBOOK_FILE</code>, <code>data_root()</code> (<code>DL_LAB1_DATA_DIR</code>) và <code>output_root()</code> (<code>DL_LAB1_OUTPUT_ROOT</code>).</td></tr>
    <tr><td><code>settings.py</code></td><td><code>ExperimentSpec</code>, <code>SEED</code>, <code>CLASS_NAMES</code>, <code>BASELINE_SPEC</code>, <code>EXPERIMENT_SPECS</code> (<code>EXP-00..EXP-04</code>) và các ngưỡng kiểm chứng.</td></tr>
    <tr><td><code>__init__.py</code></td><td>Đánh dấu package (rỗng).</td></tr>
    <tr><td><code>__tests__/</code></td><td><code>test_config.py</code> — 10 test kiểm tra độc lập cwd, override tuyệt đối và tính hợp lệ của 5 cấu hình.</td></tr>
  </tbody>
</table>

<h2>🔍 Những điểm cần nhớ</h2>
<ul>
  <li>Đường dẫn được <strong>tính từ vị trí tệp</strong> (<code>Path(__file__).resolve()</code>), không phụ thuộc thư mục hiện tại.</li>
  <li>Chỉ dùng thư viện chuẩn Python; không import <code>torch</code>, không tạo thư mục khi import.</li>
  <li><code>data_root()</code> và <code>output_root()</code> đọc biến môi trường lúc gọi và từ chối đường dẫn tương đối.</li>
</ul>

<hr />
<p align="center"><em>Lab 1 · config</em></p>
