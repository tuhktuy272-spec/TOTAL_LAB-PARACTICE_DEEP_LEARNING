<h1 align="center">05 · 🛠️ Error Remediation Log</h1>

<p align="center">
  <img src="https://img.shields.io/badge/issues-3%20resolved-2EA44F?style=flat-square" alt="resolved" />
</p>

<hr />

<h2>📦 Các lỗi đã gặp và cách khắc phục</h2>
<table>
  <thead><tr><th>#</th><th>Triệu chứng</th><th>Nguyên nhân gốc</th><th>Cách khắc phục</th><th>Xác minh</th></tr></thead>
  <tbody>
    <tr><td>1</td><td><code>FutureWarning</code> từ <code>scikit-learn</code> trong <code>test_metrics.py</code></td><td>Không truyền tường minh <code>average=None</code> vào <code>precision_recall_fscore_support</code>.</td><td>Thêm <code>average=None</code> tường minh trong <code>src/metrics.py</code>.</td><td>0 warning từ sklearn.</td></tr>
    <tr><td>2</td><td><code>ast.parse</code> báo lỗi ký tự <code>\ufeff</code> trong <code>test_notebook.py</code></td><td>Một số tệp <code>.py</code> trống cũ bị PowerShell 5.1 ghi 3 byte UTF-8 BOM.</td><td>Loại bỏ tiền tố <code>\xef\xbb\xbf</code> trên toàn bộ <code>.py</code> và <code>.css</code> trong <code>src/lab/lab_1</code>.</td><td><code>test_notebook.py</code> đạt 2/2.</td></tr>
    <tr><td>3</td><td><code>PermissionError: history.sqlite</code> khi chạy <code>NotebookClient</code> trong sandbox</td><td><code>IPYTHONDIR</code> mặc định trỏ tới <code>C:\Users\ThisPC\.ipython</code> ngoài vùng ghi của test.</td><td>Cô lập <code>IPYTHONDIR</code> và <code>JUPYTER_RUNTIME_DIR</code> vào <code>tmp_path</code> trong <code>test_run_notebook.py</code>.</td><td><code>test_run_notebook.py</code> đạt PASS.</td></tr>
  </tbody>
</table>

<hr />
<p align="center"><em>Log 05 · Error Remediation · Deep Learning Lab 1</em></p>
