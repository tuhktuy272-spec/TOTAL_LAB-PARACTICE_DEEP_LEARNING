<h1 align="center">01 · 🔍 Environment Audit</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.14.3-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-2.16.0%2Bcpu-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/kernel-dl--lab1-16324F?style=flat-square" alt="kernel" />
</p>

<hr />

<h2>🎯 Mục tiêu</h2>
<p>Xác minh trạng thái thực tế trước khi triển khai Lab 1 (IMP-00): môi trường ảo, phiên bản PyTorch/torchvision, bộ dữ liệu FashionMNIST trong <code>.data/lab/lab1/</code> và đăng ký kernel <code>dl-lab1</code>.</p>

<h2>📦 Kết quả audit</h2>
<table>
  <thead><tr><th>Thành phần</th><th>Phát hiện</th><th>Trạng thái</th></tr></thead>
  <tbody>
    <tr><td>Dữ liệu FashionMNIST</td><td><code>.data/lab/lab1/FashionMNIST/raw/</code> gồm đủ 4 tệp <code>.gz</code> gốc và 4 tệp <code>-ubyte</code> đã giải nén (60.000 train + 10.000 test)</td><td>EXISTING_AND_VALID</td></tr>
    <tr><td>Môi trường ảo</td><td><code>deep learning/.venv</code> (Python 3.14.3) đã cài sẵn <code>torch 2.16.0+cpu</code>, <code>torchvision 0.29.2+cpu</code>, <code>numpy 2.5.5</code>, <code>Pillow 13.0.0</code></td><td>EXISTING_AND_EXTENDED</td></tr>
    <tr><td>Gói bổ sung</td><td>Đã cài thêm <code>matplotlib 3.11.2</code>, <code>scikit-learn 1.10.0</code>, <code>pytest 9.2.0</code>, <code>nbformat 5.11.1</code>, <code>nbclient 0.11.0</code>, <code>ipykernel 7.4.0</code></td><td>INSTALLED</td></tr>
    <tr><td>Kernel Jupyter</td><td>Đăng ký thành công <code>dl-lab1</code> (<em>Python 3 (DL Lab 1)</em>) vào <code>.venv/share/jupyter/kernels/dl-lab1</code></td><td>REGISTERED</td></tr>
    <tr><td>Quy tắc Git</td><td><code>git check-ignore -v src/lab/lab_1/output/probe.png</code> khớp dòng 56 của <code>.gitignore</code></td><td>VERIFIED</td></tr>
  </tbody>
</table>

<hr />
<p align="center"><em>Log 01 · Environment Audit · Deep Learning Lab 1</em></p>
