<h1 align="center">03 · 📓 Notebook Execution Log</h1>

<p align="center">
  <img src="https://img.shields.io/badge/kernel-dl--lab1-16324F?style=flat-square" alt="kernel" />
  <img src="https://img.shields.io/badge/cells-12%2F12%20passed-2EA44F?style=flat-square" alt="cells" />
  <img src="https://img.shields.io/badge/runtime-6m%2042s%20CPU-4B8BBE?style=flat-square" alt="runtime" />
</p>

<hr />

<h2>🎯 Phiên chạy thực tế trên FashionMNIST</h2>
<ul>
  <li><strong>Run ID:</strong> <code>20261228T181803961106Z_11899a</code></li>
  <li><strong>Thiết bị:</strong> <code>cpu</code> (Windows 11 · Python 3.14.3 · PyTorch 2.16.0+cpu)</li>
  <li><strong>Dữ liệu:</strong> 48.000 Train / 12.000 Val / 10.000 Test (<code>seed = 42</code>, <code>epochs = 15</code>)</li>
  <li><strong>Kiểm tra nội bộ:</strong> <code>split_disjoint = PASS</code> · <code>checkpoint_parity = PASS (max_abs_diff = 0.0)</code> · <code>source_data_intact = PASS (8/8 tệp)</code></li>
</ul>

<h2>📊 Kết quả 5 cấu hình trên tập Validation</h2>
<table>
  <thead><tr><th>Exp ID</th><th>Hidden</th><th>Act / Dropout</th><th>Optimizer (LR)</th><th>Params</th><th>Best Ep</th><th>Val Acc</th><th>Val Loss</th><th>Time (s)</th></tr></thead>
  <tbody>
    <tr><td><code>EXP-00</code></td><td>(256, 128)</td><td>ReLU / 0.0</td><td>Adam (1e-3)</td><td>235.146</td><td>9</td><td>89.32%</td><td>0.3090</td><td>62.56</td></tr>
    <tr><td><code>EXP-01</code></td><td>(64,)</td><td>ReLU / 0.0</td><td>Adam (1e-3)</td><td>50.890</td><td>11</td><td>89.23%</td><td>0.3201</td><td>57.69</td></tr>
    <tr><td><code>EXP-02</code></td><td>(512, 256, 128)</td><td>ReLU / 0.2 + WD 1e-4</td><td>Adam (1e-3)</td><td>567.434</td><td>14</td><td>89.17%</td><td>0.3025</td><td>80.05</td></tr>
    <tr><td><code>EXP-03</code></td><td>(256, 128)</td><td>Tanh / 0.0</td><td>Adam (1e-3)</td><td>235.146</td><td>14</td><td>89.02%</td><td>0.3103</td><td>62.94</td></tr>
    <tr><td><strong><code>EXP-04</code></strong></td><td>(256, 128)</td><td>ReLU / 0.0</td><td>SGD (1e-2, m=0.9)</td><td>235.146</td><td>14</td><td><strong>89.86%</strong></td><td><strong>0.3016</strong></td><td>59.60</td></tr>
  </tbody>
</table>

<h2>🎯 Kết quả trên tập Test (10.000 ảnh)</h2>
<table>
  <thead><tr><th>Model</th><th>Accuracy</th><th>Macro Precision</th><th>Macro Recall</th><th>Macro F1</th></tr></thead>
  <tbody>
    <tr><td><code>EXP-00 (Baseline)</code></td><td>88.44%</td><td>88.56%</td><td>88.44%</td><td>88.47%</td></tr>
    <tr><td><strong><code>EXP-04 (Selected)</code></strong></td><td><strong>88.51%</strong></td><td>88.50%</td><td><strong>88.51%</strong></td><td>88.47%</td></tr>
  </tbody>
</table>

<hr />
<p align="center"><em>Log 03 · Notebook Execution · Deep Learning Lab 1</em></p>
