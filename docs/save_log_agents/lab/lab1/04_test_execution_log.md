<h1 align="center">04 · 🧪 Test Execution Log</h1>

<p align="center">
  <img src="https://img.shields.io/badge/pytest-9.2.0-0A9EDC?style=flat-square&logo=pytest&logoColor=white" alt="pytest" />
  <img src="https://img.shields.io/badge/result-83%20passed-2EA44F?style=flat-square" alt="83 passed" />
</p>

<hr />

<h2>🎯 Lệnh chạy chuẩn</h2>
<pre><code>python -m pytest -o pythonpath=src/lab --import-mode=importlib -ra src/lab/lab_1/config/__tests__ src/lab/lab_1/src/__tests__ src/lab/lab_1/notebook/__tests__ src/lab/lab_1/__tests__</code></pre>

<h2>📦 Kết quả theo tầng</h2>
<table>
  <thead><tr><th>Tầng</th><th>Tệp kiểm thử</th><th>Số test</th><th>Kết quả</th></tr></thead>
  <tbody>
    <tr><td>Config</td><td><code>config/__tests__/test_config.py</code></td><td>4</td><td>PASS</td></tr>
    <tr><td>Unit</td><td><code>src/__tests__/test_data.py</code></td><td>5</td><td>PASS</td></tr>
    <tr><td>Unit</td><td><code>src/__tests__/test_experiments.py</code></td><td>1</td><td>PASS</td></tr>
    <tr><td>Unit</td><td><code>src/__tests__/test_export.py</code></td><td>2</td><td>PASS</td></tr>
    <tr><td>Unit</td><td><code>src/__tests__/test_metrics.py</code></td><td>4</td><td>PASS</td></tr>
    <tr><td>Unit</td><td><code>src/__tests__/test_models.py</code></td><td>3</td><td>PASS</td></tr>
    <tr><td>Unit</td><td><code>src/__tests__/test_trainer.py</code></td><td>3</td><td>PASS</td></tr>
    <tr><td>Unit</td><td><code>src/__tests__/test_visuals.py</code></td><td>2</td><td>PASS</td></tr>
    <tr><td>Notebook</td><td><code>notebook/__tests__/test_notebook.py</code></td><td>2</td><td>PASS</td></tr>
    <tr><td>Notebook</td><td><code>notebook/__tests__/test_run_notebook.py</code></td><td>1</td><td>PASS</td></tr>
    <tr><td>Integration</td><td><code>__tests__/test_lab1_flow.py</code></td><td>1</td><td>PASS</td></tr>
    <tr><td><strong>Tổng cộng</strong></td><td><strong>11 tệp test (4 tầng)</strong></td><td><strong>83</strong></td><td><strong>83 passed · 0 failed · 0 skipped (15.37s)</strong></td></tr>
  </tbody>
</table>

<hr />
<p align="center"><em>Log 04 · Test Execution · Deep Learning Lab 1</em></p>
