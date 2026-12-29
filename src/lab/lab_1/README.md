<h1 align="center">🧠 LAB 1 · FashionMNIST Classification with PyTorch (MLP)</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Deep%20Learning-Lab%201-16324F?style=for-the-badge" alt="Lab 1" />
  <img src="https://img.shields.io/badge/Python-3.14.3-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-2.16.0%2Bcpu-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/torchvision-0.29.2%2Bcpu-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="torchvision" />
  <img src="https://img.shields.io/badge/NumPy-2.5.5-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/Jupyter-Kernel%20dl--lab1-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter" />
  <img src="https://img.shields.io/badge/pytest-83%20passed-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white" alt="pytest" />
</p>

<p align="center"><strong>Tensor · DataLoader · Stratified Split · MLP · Autograd · Checkpoint Parity · 5 Experiments · Confusion Matrix</strong></p>

<hr />

<h2>📋 Project overview</h2>

<p><strong>Lab 1</strong> là bài thực hành nền tảng của môn Deep Learning (Chương 2 · Mạng nơ-ron nhân tạo): xây dựng hoàn chỉnh pipeline phân loại ảnh thời trang trên bộ dữ liệu <strong>FashionMNIST</strong> (70.000 ảnh xám 28 × 28, 10 lớp) bằng <code>PyTorch</code> và <code>torchvision</code>.</p>

<p>Dữ liệu gốc nằm tại <code>.data/lab/lab1/FashionMNIST</code> (8 tệp gốc chỉ đọc, kiểm chứng SHA-256 trước và sau chạy), chia phân tầng cố định 48.000 Train / 12.000 Val / 10.000 Test. Kết quả bàn giao là notebook chạy sạch từ kernel mới: <code>src/lab/lab_1/notebook/notebook_lab1.ipynb</code>.</p>

<hr />

<h2>🎯 Problem statement</h2>

<p>Huấn luyện mạng nơ-ron đầu tiên thường dễ vướng các lỗi phương pháp luận làm sai lệch kết quả thực nghiệm:</p>

<ul>
  <li>🔒 <strong>Rò rỉ tập Test (Data Leakage).</strong> Dùng tập Test để chọn kiến trúc hoặc siêu tham số làm điểm đánh giá bị lạc quan giả tạo. Cần tách <code>Val</code> phân tầng cố định và chỉ chạm <code>Test</code> đúng 1 lần cuối cùng.</li>
  <li>🎲 <strong>Không tái lập kết quả.</strong> Thiếu cố định <code>seed</code> khiến hai lần chạy cho sai lệch ngẫu nhiên, không thể so sánh công bằng giữa 5 cấu hình <code>EXP-00..EXP-04</code>.</li>
  <li>💾 <strong>Lưu/nạp checkpoint không an toàn.</strong> Lưu cả object Python dễ lỗi bảo mật; cần tách riêng <code>state_dict</code> (<code>.pt</code>) + <code>.meta.json</code>, nạp với <code>weights_only=True</code> và kiểm tra độ lệch logits (<code>parity = 0.0</code>).</li>
  <li>📊 <strong>Đánh giá sơ sài.</strong> Chỉ nhìn Accuracy tổng bỏ sót các cặp lớp dễ nhầm (như <code>Shirt</code> vs <code>T-shirt/top</code>); cần đủ Precision/Recall/F1 từng lớp, ma trận nhầm lẫn 10×10 và lưới mẫu sai tiêu biểu.</li>
</ul>

<p><strong>Mục tiêu:</strong> chuẩn hóa toàn bộ quy trình từ dữ liệu → mô hình → huấn luyện → kiểm chứng checkpoint → so sánh 5 cấu hình → đánh giá cuối và kiểm thử 4 tầng.</p>

<hr />

<h2>✨ Main features</h2>

<table>
  <thead>
    <tr><th>#</th><th>Chức năng</th><th>Mô tả</th></tr>
  </thead>
  <tbody>
    <tr><td>1</td><td>📦 Dữ liệu &amp; chia phân tầng</td><td>Tải FashionMNIST, chuẩn hóa về <code>[-1, 1]</code>, tách phân tầng 48k/12k/10k không giao nhau và băm SHA-256 nguồn.</td></tr>
    <tr><td>2</td><td>🧱 Kiến trúc <code>FashionMLP</code></td><td>Mạng MLP linh hoạt (<code>784 → 256 → 128 → 10</code>, 235.146 tham số), hỗ trợ ReLU/LeakyReLU/GELU/Tanh và khởi tạo He/Xavier.</td></tr>
    <tr><td>3</td><td>🏋️ Huấn luyện &amp; Checkpoint</td><td>Vòng lặp <code>train_model</code> tái lập theo seed, lưu riêng <code>state_dict</code> + <code>.meta.json</code>, nạp <code>weights_only=True</code> với <code>max_abs_diff = 0.0</code>.</td></tr>
    <tr><td>4</td><td>🧪 So sánh 5 cấu hình</td><td>Chạy <code>EXP-00..EXP-04</code> trên cùng <code>Train/Val</code>, chọn <code>EXP-04 (SGD lr=1e-2, m=0.9)</code> đạt <code>Val Acc = 89.86%</code>.</td></tr>
    <tr><td>5</td><td>📊 Đánh giá &amp; Phân tích lỗi</td><td>Đánh giá cuối trên 10.000 ảnh Test (<code>88.51%</code>), Precision/Recall/F1 10 lớp, ma trận nhầm lẫn 10×10 và lưới ảnh đúng/sai.</td></tr>
    <tr><td>6</td><td>✅ Kiểm thử 4 tầng</td><td>83 test pytest (config, unit, cấu trúc/hygiene 0 comment/icon, chạy sạch kernel <code>dl-lab1</code>, integration).</td></tr>
  </tbody>
</table>

<hr />

<h2>🏗️ System architecture</h2>

<pre><code>config (paths.py · settings.py)
   │
   ▼
Notebook (C01–C12) ──► data.py (FashionMNIST 48k/12k/10k)
   │
   ├──► models.py (FashionMLP) ──► trainer.py (EXP-00 + Checkpoint)
   ├──► experiments.py (EXP-00..EXP-04 trên Train/Val)
   ├──► metrics.py (Test Acc · Precision/Recall/F1 · Confusion Matrix)
   ├──► figures.py + html_visualize/ (6 PNG · bảng .lab1-table)
   └──► export.py (manifest · 4 CSV · 2 checkpoints · SHA-256)</code></pre>

<hr />

<h2>📁 Folder structure</h2>

<pre><code>src/lab/lab_1/
├── README.md                          📖 Tài liệu này
├── __init__.py                        📦 Đánh dấu package lab_1
├── __tests__/
│   ├── .gitkeep
│   ├── README.md
│   └── test_lab1_flow.py              🔗 1 integration test đầu-cuối
├── config/
│   ├── __init__.py
│   ├── paths.py                       🧭 Đường dẫn &amp; override DL_LAB1_DATA_DIR / DL_LAB1_OUTPUT_ROOT
│   ├── settings.py                    ⚙️ ExperimentSpec · CLASS_NAMES · 5 cấu hình EXP-00..04
│   ├── README.md
│   └── __tests__/
│       ├── .gitkeep
│       ├── README.md
│       └── test_config.py             ✅ 10 test
├── notebook/
│   ├── notebook_lab1.ipynb            📓 Notebook chính thức (21 cells: 9 MD + 12 code)
│   ├── README.md
│   └── __tests__/
│       ├── .gitkeep
│       ├── README.md
│       ├── test_notebook.py           ✅ 2 test cấu trúc &amp; hygiene
│       └── test_run_notebook.py       ✅ 1 test chạy kernel sạch
└── src/
    ├── __init__.py
    ├── data.py                        📦 FashionMNIST · Stratified Split · SHA-256
    ├── models.py                      🧱 FashionMLP · khởi tạo He/Xavier · đếm tham số
    ├── trainer.py                     🏋️ Huấn luyện · lưu/nạp weights_only=True · parity
    ├── metrics.py                     📊 Suy luận · Precision/Recall/F1 · Confusion Matrix
    ├── experiments.py                 🧪 Điều phối 5 cấu hình EXP-00..EXP-04
    ├── figures.py                     🖼️ 6 biểu đồ Matplotlib
    ├── export.py                      💾 Run dir · manifest · CSV · PNG
    ├── README.md
    ├── html_visualize/
    │   ├── __init__.py
    │   ├── README.md
    │   ├── tables.py                  📋 Dựng bảng HTML escape an toàn
    │   └── theme.css                  🎨 CSS giới hạn trong .lab1-table
    └── __tests__/
        ├── .gitkeep
        ├── README.md
        └── test_*.py                  ✅ 7 tệp unit test (69 test)</code></pre>

<hr />

<h2>⚙️ Installation / Run / Test</h2>

<h3>1 · Cài đặt môi trường</h3>
<pre><code class="language-powershell">cd "&lt;root_repo&gt;"
python -m pip install torch torchvision numpy matplotlib Pillow jupyterlab ipykernel pytest nbformat nbclient
python -m ipykernel install --sys-prefix --name dl-lab1 --display-name "Python 3 (DL Lab 1)"</code></pre>

<h3>2 · Chạy notebook</h3>
<pre><code class="language-powershell">cd "&lt;root_repo&gt;"
python -m jupyterlab</code></pre>
<p>Mở <code>src/lab/lab_1/notebook/notebook_lab1.ipynb</code>, chọn kernel <strong>Python 3 (DL Lab 1)</strong>, rồi <em>Restart Kernel and Run All Cells</em>.</p>

<h3>3 · Chạy test</h3>
<pre><code class="language-powershell">cd "&lt;root_repo&gt;\src\lab"
pytest -q --import-mode=importlib lab_1</code></pre>
<p>Kết quả thực tế: <strong>83 passed</strong>.</p>

<h3>4 · Đầu ra</h3>
<p>Mỗi lượt chạy tạo một thư mục mới: <code>output/&lt;YYYYmmddTHHMMSSffffffZ_hex&gt;/</code> ngay trong <code>src/lab/lab_1</code> (15 tệp, đã <code>.gitignore</code>).</p>

<hr />

<h2>🔁 Example in-out</h2>

<table>
  <thead>
    <tr><th>Bước</th><th>Input</th><th>Output thực tế</th></tr>
  </thead>
  <tbody>
    <tr><td>Dữ liệu</td><td>FashionMNIST (8 tệp gốc)</td><td>48.000 Train · 12.000 Val · 10.000 Test · Tensor <code>[64, 1, 28, 28]</code> trong <code>[-1, 1]</code></td></tr>
    <tr><td>Baseline (<code>EXP-00</code>)</td><td>MLP <code>784→256→128→10</code>, Adam <code>1e-3</code></td><td>Best Epoch 9: <code>Val Acc = 89.32%</code>, <code>Val Loss = 0.3090</code>, <code>Test Acc = 88.44%</code></td></tr>
    <tr><td>Checkpoint Parity</td><td><code>best_baseline.pt</code> + <code>.meta.json</code></td><td>Nạp <code>weights_only=True</code>: <code>max_abs_diff = 0.0</code> (<code>PASS</code>)</td></tr>
    <tr><td>5 Thử nghiệm</td><td><code>EXP-00..EXP-04</code> trên <code>Train/Val</code></td><td><code>EXP-04 (SGD lr=1e-2, m=0.9)</code> thắng: <code>Val Acc = 89.86%</code>, <code>Test Acc = 88.51%</code></td></tr>
    <tr><td>Kiểm chứng cuối</td><td>6 PNG + 4 CSV + 8 tệp nguồn</td><td>6/6 PNG đọc lại khớp · 8/8 SHA-256 nguồn bất biến · <code>manifest = COMPLETED</code></td></tr>
  </tbody>
</table>

<hr />

<h2>📈 Results</h2>

<ul>
  <li>✅ <strong>83/83 test đạt</strong> (10 config · 69 unit · 3 notebook · 1 flow).</li>
  <li>✅ Notebook <strong>12/12 code cells</strong> chạy 0 lỗi; xuất đủ 15 tệp artifact (4 CSV, 6 PNG, 4 tệp checkpoint, 1 manifest).</li>
  <li>✅ Mô hình chọn lọc <code>EXP-04</code> đạt <strong>88.51% Test Accuracy</strong>, <code>checkpoint_parity max_abs_diff = 0.0</code>.</li>
  <li>✅ Tài liệu đối chiếu đầy đủ: <code>docs/description&amp;report/architecture/adr/lab/lab1/architecture_lab1.md</code>, <code>docs/description&amp;report/audit/lab/lab1/code_base_audit.md</code>, <code>docs/description&amp;report/report/lab/lab1/lab1_report.html</code> và <code>docs/save_log_agents/lab/lab1/README.md</code>.</li>
</ul>

<hr />

<h2>🚧 Limitation</h2>

<ul>
  <li>Huấn luyện trên CPU (<code>PyTorch 2.16.0+cpu</code>); chưa đo tốc độ trên GPU CUDA.</li>
  <li>MLP phẳng bỏ qua tương quan không gian 2D nên vẫn nhầm lẫn giữa <code>Shirt</code>, <code>T-shirt/top</code>, <code>Pullover</code> và <code>Coat</code>.</li>
</ul>

<hr />

<h2>🚀 Feature improvements</h2>

<ul>
  <li>🧪 Áp dụng Data Augmentation (RandomHorizontalFlip, RandomCrop) và Learning Rate Scheduler (CosineAnnealingLR).</li>
  <li>📐 Chuyển sang kiến trúc CNN (ResNet/VGG/DenseNet ở Lab 2 hoặc CNN tự dựng) để khai thác đặc trưng không gian 2D của ảnh 28 × 28.</li>
</ul>

<hr />

<p align="center"><em>Deep Learning · Lab 1 · 2026</em></p>
