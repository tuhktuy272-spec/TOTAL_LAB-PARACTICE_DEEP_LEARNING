<h1 align="center">🏗️ Architecture · Lab 1</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Deep%20Learning-Lab%201-16324F?style=for-the-badge" alt="Lab 1" />
  <img src="https://img.shields.io/badge/type-as--built-2EA44F?style=for-the-badge" alt="as-built" />
  <img src="https://img.shields.io/badge/Python-3.14.3-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-2.16.0%2Bcpu-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/torchvision-0.29.2%2Bcpu-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="torchvision" />
  <img src="https://img.shields.io/badge/NumPy-2.5.5-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/tests-83%20passed-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white" alt="pytest" />
</p>

<p align="center"><strong>Mô tả kiến trúc thực tế đang tồn tại của Lab 1 · FashionMNIST Classification with PyTorch (MLP)</strong></p>

<hr />

<h2>📌 Bối cảnh &amp; mục đích</h2>

<p><strong>Bối cảnh.</strong> Lab 1 là bài thực hành đầu tiên được triển khai trong workstream Deep Learning (Chương 2 · Mạng nơ-ron nhân tạo), nên kiến trúc của nó trở thành khuôn mẫu cho các bài lab tiếp theo. Cần một bản ghi kiến trúc as-built tách khỏi plan thiết kế, để người đọc sau tra cứu độc lập mà không phải đọc lại toàn bộ plan.</p>

<p><strong>Mục đích.</strong> Mô tả chính xác những gì đang có trong source: ranh giới package, trách nhiệm từng module, luồng dữ liệu, quy ước dữ liệu và cách kiểm thử chứng minh kiến trúc.</p>

<p><strong>Phạm vi.</strong> Chỉ <code>src/lab/lab_1</code>. Không mô tả các bài lab khác, coursework hay hạ tầng repo.</p>

<hr />

<h2>1. Nguyên tắc kiến trúc</h2>

<table>
  <thead><tr><th>#</th><th>Nguyên tắc</th><th>Biểu hiện trong Lab 1</th></tr></thead>
  <tbody>
    <tr><td>1</td><td><strong>Một trách nhiệm cho mỗi tệp</strong></td><td>Tách riêng <code>data.py</code>, <code>models.py</code>, <code>trainer.py</code>, <code>metrics.py</code>, <code>experiments.py</code>, <code>figures.py</code>, <code>html_visualize/</code>, <code>export.py</code>.</td></tr>
    <tr><td>2</td><td><strong>Một canonical implementation</strong></td><td>Chỉ có một lớp <code>FashionMLP</code>, một vòng lặp <code>train_model</code>, một bộ tính metric và một luồng xuất artifact.</td></tr>
    <tr><td>3</td><td><strong>Notebook điều phối, module xử lý</strong></td><td>Notebook gọi từng pha <code>P00–P07</code>, hiển thị hình và bảng HTML; toàn bộ logic kiểm thử được nằm trong <code>src/</code>.</td></tr>
    <tr><td>4</td><td><strong>Import không có side effect</strong></td><td>Import <code>lab_1</code> không tải dữ liệu, không tạo thư mục <code>output/</code>, không chạy huấn luyện.</td></tr>
    <tr><td>5</td><td><strong>Đọc biến môi trường tại thời điểm gọi</strong></td><td><code>data_root()</code> và <code>output_root()</code> đọc <code>DL_LAB1_DATA_DIR</code> / <code>DL_LAB1_OUTPUT_ROOT</code> lúc gọi, từ chối đường dẫn tương đối.</td></tr>
    <tr><td>6</td><td><strong>Ba vùng tách biệt</strong></td><td>Dữ liệu gốc (<code>.data/lab/lab1</code>) chỉ đọc · mã nguồn (<code>src/lab/lab_1</code>) · kết quả mỗi lượt chạy (<code>output/&lt;run_id&gt;/</code>).</td></tr>
  </tbody>
</table>

<hr />

<h2>2. Ranh giới package</h2>

<pre><code>src/lab/lab_1/
├── __init__.py
├── config/              ├─ Cấu hình &amp; đường dẫn
│   ├── paths.py
│   └── settings.py
├── src/                 ├─ Logic Deep Learning &amp; trực quan hóa
│   ├── data.py
│   ├── models.py
│   ├── trainer.py
│   ├── metrics.py
│   ├── experiments.py
│   ├── figures.py
│   ├── export.py
│   └── html_visualize/  │   └─ tables.py · theme.css
├── notebook/            ├─ Kịch bản trình diễn (C01–C12)
│   └── notebook_lab1.ipynb
└── __tests__/           ├─ Kiểm thử 4 tầng (83 test)
    ├─ config/__tests__/
    ├─ src/__tests__/
    └─ notebook/__tests__/</code></pre>

<p><strong>Hướng phụ thuộc (một chiều, không vòng):</strong></p>
<pre><code>config  ◄──  data · models  ◄──  trainer · metrics  ◄──  experiments
                                       ▲
                                       │
                           figures · html_visualize · export
                                       ▲
                                       │
                        notebook  ──►  chỉ điều phối, không bị import ngược</code></pre>

<ul>
  <li><code>config</code> chỉ dùng thư viện chuẩn Python; không import <code>torch</code> hay bất kỳ module nào khác của Lab 1.</li>
  <li><code>models.py</code> và <code>metrics.py</code> không đọc file hay ghi đĩa; <code>trainer.py</code> chỉ thao tác trên <code>train</code>/<code>val</code> và checkpoint.</li>
  <li><code>notebook</code> import các tầng dưới nhưng không có module nào import ngược lại notebook.</li>
</ul>

<hr />

<h2>3. Trách nhiệm từng module</h2>

<table>
  <thead><tr><th>Module</th><th>API công khai chính</th><th>Trách nhiệm</th><th>Không làm gì</th></tr></thead>
  <tbody>
    <tr><td><code>config/paths.py</code></td><td><code>LAB_DIR</code>, <code>ROOT</code>, <code>DATA_DIR</code>, <code>NOTEBOOK_FILE</code>, <code>data_root()</code>, <code>output_root()</code></td><td>Tính đường dẫn từ vị trí tệp; cho phép override tuyệt đối qua biến môi trường.</td><td>Không import <code>torch</code>, không tạo thư mục.</td></tr>
    <tr><td><code>config/settings.py</code></td><td><code>ExperimentSpec</code>, <code>CLASS_NAMES</code>, <code>BASELINE_SPEC</code>, <code>EXPERIMENT_SPECS</code></td><td>Tập trung hằng số bất biến cho dữ liệu, 5 cấu hình thử nghiệm và ngưỡng parity.</td><td>Không chứa kết quả chạy.</td></tr>
    <tr><td><code>src/data.py</code></td><td><code>DataBundle</code>, <code>build_transforms</code>, <code>split_train_val</code>, <code>sha256_file</code>, <code>inventory_data_dir</code>, <code>build_dataloaders</code></td><td>Tải FashionMNIST, tách phân tầng 48k/12k/10k, tạo DataLoader và băm SHA-256 nguồn.</td><td>Không huấn luyện mô hình.</td></tr>
    <tr><td><code>src/models.py</code></td><td><code>FashionMLP</code>, <code>build_activation</code>, <code>init_weights</code>, <code>count_parameters</code>, <code>model_layer_summary</code></td><td>Định nghĩa mạng MLP, khởi tạo He/Xavier và đếm tham số chính xác.</td><td>Không đọc file hay config toàn cục.</td></tr>
    <tr><td><code>src/trainer.py</code></td><td><code>TrainResult</code>, <code>seed_everything</code>, <code>resolve_device</code>, <code>build_optimizer</code>, <code>train_one_epoch</code>, <code>evaluate_loss_acc</code>, <code>train_model</code>, <code>save_checkpoint</code>, <code>load_checkpoint</code>, <code>verify_checkpoint_parity</code></td><td>Huấn luyện từng epoch, lưu riêng <code>state_dict</code> (<code>.pt</code>) + <code>.meta.json</code>, nạp an toàn <code>weights_only=True</code>.</td><td>Không vẽ hình, không đánh giá tập <code>test</code>.</td></tr>
    <tr><td><code>src/metrics.py</code></td><td><code>predict_loader</code>, <code>compute_classification_metrics</code>, <code>select_prediction_samples</code></td><td>Suy luận không gradient, tính Accuracy/Precision/Recall/F1, Confusion Matrix 10×10 và trích mẫu đúng/sai.</td><td>Không ghi tệp.</td></tr>
    <tr><td><code>src/experiments.py</code></td><td><code>run_experiment_suite</code></td><td>Điều phối tuần tự 5 cấu hình <code>EXP-00..EXP-04</code> trên cùng <code>train</code>/<code>val</code> và chọn mô hình tốt nhất.</td><td>Không vẽ hình, không chạm <code>test</code>.</td></tr>
    <tr><td><code>src/figures.py</code></td><td><code>denormalize_image</code>, <code>plot_sample_grid</code>, <code>plot_baseline_curves</code>, <code>plot_experiments_curves</code>, <code>plot_confusion_matrix</code>, <code>plot_prediction_grid</code></td><td>Trả đối tượng <code>Figure</code> Matplotlib từ kết quả đo thật.</td><td>Không tính lại metrics.</td></tr>
    <tr><td><code>src/html_visualize/tables.py</code></td><td><code>load_theme_css</code>, <code>render_table</code></td><td>Dựng bảng HTML đã escape an toàn, cô lập CSS trong <code>.lab1-table</code>, hỗ trợ 4 badge trạng thái.</td><td>Không tải tài nguyên mạng.</td></tr>
    <tr><td><code>src/html_visualize/theme.css</code></td><td>CSS tĩnh</td><td>Kiểu bảng Lab 1, mọi selector bắt đầu bằng <code>.lab1-table</code>.</td><td>Không ảnh hưởng phần còn lại của notebook.</td></tr>
    <tr><td><code>src/export.py</code></td><td><code>generate_run_id</code>, <code>create_run_dir</code>, <code>resolve_run_path</code>, <code>write_manifest</code>, <code>write_csv</code>, <code>save_figure</code></td><td>Quản lý vòng đời <code>output/&lt;run_id&gt;/</code>, chặn ghi vào <code>.data</code>/<code>src</code>, kiểm chứng đọc lại PNG.</td><td>Không gọi thuật toán huấn luyện.</td></tr>
  </tbody>
</table>

<hr />

<h2>4. Luồng dữ liệu</h2>

<pre><code class="language-text">.data/lab/lab1/FashionMNIST (chỉ đọc · SHA-256 verified)
     │
     ▼
 data.build_dataloaders ──► Stratified Split (48k train / 12k val / 10k test)
     │
     ▼
 models.FashionMLP + init_weights (235,146 params)
     │
     ├──► trainer.train_model (EXP-00 Baseline, 15 epochs) ──► save/load checkpoint (parity = 0.0)
     │
     └──► experiments.run_experiment_suite (EXP-00..EXP-04 trên train/val)
                │
                ▼
         Chọn mô hình tốt nhất theo Val Acc (EXP-04: 89.86%)
                │
                ▼
         metrics.predict_loader (đánh giá cuối duy nhất trên 10k Test)
                │
                ▼
         figures (6 PNG) · tables (HTML) · export (4 CSV · 2 checkpoints · manifest COMPLETED)</code></pre>

<p><strong>Chống rò rỉ dữ liệu:</strong> tập <code>test</code> (10.000 ảnh) tuyệt đối không được dùng trong <code>train_model</code> hay <code>run_experiment_suite</code>; chỉ được đánh giá đúng một lần ở bước <code>C08</code> sau khi đã chốt mô hình thắng theo tập <code>val</code>.</p>

<hr />

<h2>5. Quy ước dữ liệu</h2>

<table>
  <thead><tr><th>Tên</th><th>Kiểu / shape</th><th>Điều kiện</th></tr></thead>
  <tbody>
    <tr><td><code>x</code> (batch ảnh)</td><td><code>torch.float32 (B, 1, 28, 28)</code></td><td>Đã chuẩn hóa về dải <code>[-1.0, 1.0]</code> (<code>mean=0.5, std=0.5</code>).</td></tr>
    <tr><td><code>y</code> (nhãn lớp)</td><td><code>torch.int64 (B,)</code></td><td>Giá trị nguyên trong <code>0..9</code> khớp <code>CLASS_NAMES</code>.</td></tr>
    <tr><td><code>logits</code></td><td><code>torch.float32 (B, 10)</code></td><td>Đầu ra thô trước Softmax; tổng xác suất Softmax sai số <code>&lt; 1e-5</code>.</td></tr>
    <tr><td><code>confusion_matrix</code></td><td><code>int64 (10, 10)</code></td><td>Hàng = nhãn thực tế (<code>Actual</code>), cột = nhãn dự đoán (<code>Predicted</code>).</td></tr>
    <tr><td><code>checkpoint</code></td><td><code>.pt</code> + <code>.meta.json</code></td><td>Lưu riêng <code>state_dict</code> để nạp an toàn với <code>weights_only=True</code>.</td></tr>
  </tbody>
</table>

<hr />

<h2>6. Kiến trúc trình bày</h2>

<ul>
  <li><strong>Bảng HTML</strong> qua <code>tables.render_table(...)</code>: escape mọi giá trị bằng <code>html.escape</code>, cô lập CSS trong <code>.lab1-table</code>, hỗ trợ 4 trạng thái (<code>PASS</code>/<code>SKIP</code>/<code>FAIL</code>/<code>UNVERIFIED</code>).</li>
  <li><strong>Biểu đồ Matplotlib</strong> qua <code>src/figures.py</code>: lưới 10 ảnh mẫu, đường cong loss/acc baseline và 5 cấu hình, ma trận nhầm lẫn 10×10, lưới mẫu đúng/sai tiêu biểu; lưu PNG và kiểm chứng đọc lại bằng Pillow ở <code>C11</code>.</li>
</ul>

<hr />

<h2>7. Ranh giới dữ liệu &amp; đầu ra</h2>

<pre><code>.data/lab/lab1/FashionMNIST/               ← 8 tệp gốc chỉ đọc (SHA-256 verified)
src/lab/lab_1/output/&lt;run_id&gt;/             ← mỗi lượt chạy một thư mục mới (15 tệp)
    manifest.json · 4 *.csv · checkpoints/*.pt,*.meta.json · figures/*.png</code></pre>

<ul>
  <li><code>create_run_dir</code> tạo thư mục duy nhất theo timestamp UTC + mã hex → không ghi đè lượt trước.</li>
  <li><code>resolve_run_path</code> chặn ghi ra ngoài <code>run_dir</code>, chặn ghi vào <code>.data</code> hoặc <code>src/</code>.</li>
  <li>Test đặt <code>DL_LAB1_OUTPUT_ROOT</code> và <code>DL_LAB1_DATA_DIR</code> về <code>tmp_path</code> để cô lập repo.</li>
</ul>

<hr />

<h2>8. Kiến trúc kiểm thử</h2>

<table>
  <thead><tr><th>Tầng</th><th>Tệp</th><th>Test</th><th>Vai trò</th></tr></thead>
  <tbody>
    <tr><td>Config</td><td><code>config/__tests__/test_config.py</code></td><td>10</td><td>Độc lập cwd, override env tuyệt đối, chặn tương đối, kiểm tra 5 cấu hình.</td></tr>
    <tr><td>Unit</td><td><code>src/__tests__/test_data.py</code></td><td>16</td><td>Transform, chia phân tầng 48k/12k/10k không giao nhau, SHA-256.</td></tr>
    <tr><td>Unit</td><td><code>src/__tests__/test_models.py</code></td><td>19</td><td>Shape logits, khởi tạo He/Xavier, đếm tham số, lỗi đầu vào.</td></tr>
    <tr><td>Unit</td><td><code>src/__tests__/test_trainer.py</code></td><td>11</td><td>Seed tất định, 1 epoch, lưu/nạp <code>weights_only=True</code>, parity = 0.0.</td></tr>
    <tr><td>Unit</td><td><code>src/__tests__/test_export.py</code></td><td>9</td><td>Run dir duy nhất, chặn traversal/NaN/Inf, chống ghi đè, lưu PNG/CSV.</td></tr>
    <tr><td>Unit</td><td><code>src/__tests__/test_metrics.py</code></td><td>8</td><td>Accuracy/Precision/Recall/F1, hướng trục ma trận nhầm lẫn, chọn mẫu.</td></tr>
    <tr><td>Unit</td><td><code>src/__tests__/test_visuals.py</code></td><td>5</td><td>Escape HTML, CSS <code>.lab1-table</code>, dựng figure Matplotlib.</td></tr>
    <tr><td>Unit</td><td><code>src/__tests__/test_experiments.py</code></td><td>1</td><td>Chạy suite nhiều cấu hình và chọn mô hình tốt nhất theo <code>val</code>.</td></tr>
    <tr><td>Structure</td><td><code>notebook/__tests__/test_notebook.py</code></td><td>2</td><td><code>nbformat</code> v4, AST + <code>tokenize</code> 0 comment/docstring/icon, CSS scope.</td></tr>
    <tr><td>Execution</td><td><code>notebook/__tests__/test_run_notebook.py</code></td><td>1</td><td>Chạy sạch notebook thật bằng <code>NotebookClient</code> trên kernel <code>dl-lab1</code>.</td></tr>
    <tr><td>Integration</td><td><code>__tests__/test_lab1_flow.py</code></td><td>1</td><td>Pipeline đầu-cuối, duy nhất <code>run_id</code>, không ghi ngoài <code>tmp_path</code>.</td></tr>
  </tbody>
</table>

<p><strong>Tổng: 83 test passed</strong> (0 failed, 0 skipped). Lệnh:</p>
<pre><code class="language-powershell">cd "&lt;root_repo&gt;\src\lab"
pytest -q --import-mode=importlib lab_1</code></pre>

<hr />

<h2>9. Quyết định kiến trúc</h2>

<table>
  <thead><tr><th>Quyết định</th><th>Lý do</th><th>Hệ quả</th></tr></thead>
  <tbody>
    <tr><td>Tách riêng <code>state_dict</code> (<code>.pt</code>) và metadata (<code>.meta.json</code>)</td><td>Cho phép nạp checkpoint bằng <code>torch.load(..., weights_only=True)</code> an toàn.</td><td>Không phụ thuộc pickle tùy ý; parity đạt <code>max_abs_diff = 0.0</code>.</td></tr>
    <tr><td>Chia <code>train</code>/<code>val</code> phân tầng cố định theo <code>SEED</code></td><td>Mọi cấu hình <code>EXP-00..EXP-04</code> so sánh công bằng trên đúng cùng một tập xác thực.</td><td>Kết quả tái lập và <code>Train ∩ Val = ∅</code> được kiểm chứng tự động.</td></tr>
    <tr><td>Tách <code>DL_LAB1_SMOKE_TEST=1</code> cho test chạy notebook</td><td>Test tích hợp chạy nhanh trên TensorDataset giả lập mà vẫn đi qua đủ 12 cell.</td><td>CI/pytest hoàn tất nhanh, không tải mạng và không sửa notebook chính thức.</td></tr>
  </tbody>
</table>

<hr />

<h2>10. Hạn chế đã biết</h2>

<ul>
  <li>Chạy thực nghiệm chính trên CPU (<code>PyTorch 2.16.0+cpu</code>); chưa benchmark thời gian huấn luyện trên GPU CUDA.</li>
  <li>Kiến trúc MLP phẳng (<code>784 → 256 → 128 → 10</code>) không khai thác cấu trúc không gian 2D nên vẫn nhầm lẫn giữa các lớp áo gần giống nhau (<code>Shirt</code>, <code>T-shirt/top</code>, <code>Pullover</code>, <code>Coat</code>) — hướng cải thiện tự nhiên là dùng kiến trúc CNN.</li>
  <li>Mới xác minh trên Windows 11 x64 với Python 3.14.3.</li>
</ul>

<hr />

<h2>11. Tài liệu tham chiếu</h2>

<ul>
  <li><a href="../../../../../../README.md">README gốc của repo</a></li>
  <li><a href="../../../../../../src/lab/lab_1/README.md">README Lab 1</a></li>
  <li><a href="../../../../../../src/lab/lab_1/notebook/notebook_lab1.ipynb">Notebook Lab 1</a></li>
  <li><a href="../../../../audit/lab/lab1/code_base_audit.md">Code Base Audit Lab 1</a></li>
  <li><a href="../../../../report/lab/lab1/lab1_report.html">HTML Report Lab 1</a></li>
  <li><code>docs/plan/plan_overview/lab/lab1/plan_overview_lab1.md</code> · <code>docs/plan/plan_detail/lab/lab1/plan_detail_lab1.md</code></li>
</ul>

<hr />

<p align="center"><em>Deep Learning · Lab 1 Architecture · as-built · 2026</em></p>
