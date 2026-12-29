<h1 align="center">🏗️ Architecture · Lab 2</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Deep%20Learning-Lab%202-16324F?style=for-the-badge" alt="Lab 2" />
  <img src="https://img.shields.io/badge/type-as--built-2EA44F?style=for-the-badge" alt="as-built" />
  <img src="https://img.shields.io/badge/Python-3.14.3-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-2.16.0%2Bcpu-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/torchvision-0.29.2%2Bcpu-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="torchvision" />
  <img src="https://img.shields.io/badge/TensorBoard-2.22.0-FF6F00?style=for-the-badge" alt="TensorBoard" />
  <img src="https://img.shields.io/badge/tests-28%20passed-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white" alt="pytest" />
</p>

<p align="center"><strong>Mô tả kiến trúc thực tế đang tồn tại của Lab 2 · Pretrained CNNs, Transfer Learning, Fine-tuning &amp; TensorBoard (CIFAR-10)</strong></p>

<hr />

<h2>📌 Bối cảnh &amp; mục đích</h2>

<p><strong>Bối cảnh.</strong> Lab 2 (Chương 3 · Huấn luyện mạng nơ-ron sâu) mở rộng khuôn mẫu từ Lab 1 sang mô hình pretrained trong <code>torchvision.models</code> (<code>ResNet-18</code>, <code>VGG-11-BN</code>, <code>DenseNet-121</code>), tách bạch Transfer Learning (đóng băng backbone) với Fine-tuning (mở khóa khối cuối), khảo sát siêu tham số và ghi nhật ký trực quan lên <code>TensorBoard</code>.</p>

<p><strong>Mục đích.</strong> Ghi nhận chính xác kiến trúc as-built của <code>src/lab/lab_2/</code>: ranh giới package, trách nhiệm từng module, bất biến đóng băng BatchNorm, hợp đồng đầu ra và bằng chứng kiểm thử 4 tầng.</p>

<p><strong>Phạm vi.</strong> Chỉ <code>src/lab/lab_2</code>. Không mô tả Lab 1, Lab 3 hay Coursework.</p>

<hr />

<h2>1. Nguyên tắc kiến trúc</h2>

<table>
  <thead><tr><th>#</th><th>Nguyên tắc</th><th>Biểu hiện trong Lab 2</th></tr></thead>
  <tbody>
    <tr><td>1</td><td><strong>Một trách nhiệm cho mỗi tệp</strong></td><td>Tách riêng <code>data.py</code>, <code>models.py</code>, <code>trainer.py</code>, <code>metrics.py</code>, <code>experiments.py</code>, <code>figures.py</code>, <code>html_visualize/</code>, <code>export.py</code>.</td></tr>
    <tr><td>2</td><td><strong>Một canonical implementation</strong></td><td>Một factory <code>build_pretrained_model</code>, một vòng lặp <code>train_with_tensorboard</code>, một bộ tính metric và một luồng xuất artifact.</td></tr>
    <tr><td>3</td><td><strong>Notebook điều phối, module xử lý</strong></td><td>Notebook <code>C01–C12</code> điều phối pha <code>P00–P07</code>, hiển thị hình và bảng HTML; toàn bộ logic kiểm thử được đặt trong <code>src/</code>.</td></tr>
    <tr><td>4</td><td><strong>Import không có side effect</strong></td><td>Import <code>lab_2</code> không tải CIFAR-10, không tải trọng số ImageNet và không tạo thư mục <code>output/</code>.</td></tr>
    <tr><td>5</td><td><strong>Đọc biến môi trường tại thời điểm gọi</strong></td><td><code>data_root()</code> và <code>output_root()</code> đọc <code>DL_LAB2_DATA_DIR</code> / <code>DL_LAB2_OUTPUT_ROOT</code> lúc gọi, từ chối đường dẫn tương đối.</td></tr>
    <tr><td>6</td><td><strong>Ba vùng tách biệt</strong></td><td>Dữ liệu gốc (<code>.data/lab/lab2</code>) chỉ đọc · mã nguồn (<code>src/lab/lab_2</code>) · kết quả mỗi lượt chạy (<code>output/&lt;run_id&gt;/</code>).</td></tr>
  </tbody>
</table>

<hr />

<h2>2. Ranh giới package</h2>

<pre><code>src/lab/lab_2/
├── __init__.py
├── config/              ├─ Cấu hình &amp; đường dẫn
│   ├── paths.py
│   └── settings.py
├── src/                 ├─ Logic Deep Learning, TensorBoard &amp; trực quan hóa
│   ├── data.py
│   ├── models.py
│   ├── trainer.py
│   ├── metrics.py
│   ├── experiments.py
│   ├── figures.py
│   ├── export.py
│   └── html_visualize/  │   └─ tables.py · theme.css
├── notebook/            ├─ Kịch bản trình diễn (C01–C12)
│   └── notebook_lab2.ipynb
└── __tests__/           ├─ Kiểm thử 4 tầng (28 test)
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

<hr />

<h2>3. Trách nhiệm từng module</h2>

<table>
  <thead><tr><th>Module</th><th>API công khai chính</th><th>Trách nhiệm</th><th>Không làm gì</th></tr></thead>
  <tbody>
    <tr><td><code>config/paths.py</code></td><td><code>LAB_DIR</code>, <code>ROOT</code>, <code>DATA_DIR</code>, <code>NOTEBOOK_FILE</code>, <code>data_root()</code>, <code>output_root()</code></td><td>Tính đường dẫn từ vị trí tệp; cho phép override tuyệt đối qua biến môi trường.</td><td>Không import <code>torch</code>, không tạo thư mục.</td></tr>
    <tr><td><code>config/settings.py</code></td><td><code>ExperimentSpec</code>, <code>HParamDelta</code>, <code>CLASS_NAMES</code>, <code>ARCH_SPECS</code>, <code>HPARAM_DELTAS</code></td><td>Lưu hằng số bất biến cho CIFAR-10, 4 cấu hình P04 và 3 biến thể P05.</td><td>Không chứa kết quả chạy.</td></tr>
    <tr><td><code>src/data.py</code></td><td><code>DataBundle</code>, <code>build_transforms</code>, <code>split_train_val</code>, <code>inventory_data_dir</code>, <code>build_cifar10_loaders</code>, <code>build_loaders_from_datasets</code></td><td>Nạp CIFAR-10, tách phân tầng <code>Train ∩ Val = ∅</code>, chuẩn hóa ImageNet và băm SHA-256 nguồn.</td><td>Không huấn luyện mô hình.</td></tr>
    <tr><td><code>src/models.py</code></td><td><code>build_pretrained_model</code>, <code>set_frozen_bn_eval</code>, <code>count_parameters</code>, <code>get_classifier_module</code>, <code>inspect_classifier_head</code></td><td>Khởi tạo <code>ResNet-18</code>, <code>VGG-11-BN</code>, <code>DenseNet-121</code>, thay đầu 10 lớp và giữ <code>BatchNorm2d</code> đóng băng ở <code>eval()</code>.</td><td>Không đọc/ghi tệp.</td></tr>
    <tr><td><code>src/trainer.py</code></td><td><code>TrainResult</code>, <code>seed_everything</code>, <code>resolve_device</code>, <code>build_optimizer</code>, <code>train_one_epoch</code>, <code>evaluate_loss_acc</code>, <code>train_with_tensorboard</code>, <code>save_checkpoint</code>, <code>load_checkpoint</code>, <code>verify_checkpoint_parity</code></td><td>Huấn luyện, ghi đủ 4 loại log TensorBoard (<code>scalar</code>, <code>graph</code>, <code>image</code>, <code>histogram</code>), lưu/tải checkpoint an toàn (<code>weights_only=True</code>).</td><td>Không đánh giá tập <code>test</code>.</td></tr>
    <tr><td><code>src/metrics.py</code></td><td><code>predict_loader</code>, <code>collect_loader_images</code>, <code>compute_classification_metrics</code>, <code>select_prediction_samples</code></td><td>Suy luận không gradient, tính Accuracy/Precision/Recall/F1, Confusion Matrix 10×10 và trích mẫu đúng/sai.</td><td>Không ghi tệp.</td></tr>
    <tr><td><code>src/experiments.py</code></td><td><code>run_arch_suite</code>, <code>apply_hparam_delta</code>, <code>run_hparam_suite</code></td><td>Điều phối 4 cấu hình P04 và 3 biến thể siêu tham số P05 trên cùng <code>train</code>/<code>val</code>.</td><td>Không vẽ hình, không chạm <code>test</code>.</td></tr>
    <tr><td><code>src/figures.py</code></td><td><code>denormalize_rgb</code>, <code>plot_cifar_samples</code>, <code>plot_arch_comparison</code>, <code>plot_hparam_comparison</code>, <code>plot_confusion_matrix</code>, <code>plot_prediction_grid</code></td><td>Trả <code>Figure</code> Matplotlib đúng màu sau giải chuẩn hóa ngược; không ép <code>Agg</code>.</td><td>Không tính lại metrics.</td></tr>
    <tr><td><code>src/html_visualize/tables.py</code></td><td><code>load_theme_css</code>, <code>render_table</code></td><td>Dựng bảng HTML đã escape an toàn, cô lập CSS trong <code>.lab2-table</code>, hỗ trợ 4 badge trạng thái.</td><td>Không tải tài nguyên mạng.</td></tr>
    <tr><td><code>src/html_visualize/theme.css</code></td><td>CSS tĩnh</td><td>Kiểu bảng Lab 2 giới hạn trong <code>.lab2-table</code>.</td><td>Không ảnh hưởng ngoài bảng.</td></tr>
    <tr><td><code>src/export.py</code></td><td><code>create_run_dir</code>, <code>ensure_inside_run_dir</code>, <code>write_manifest</code>, <code>read_manifest</code>, <code>export_csv</code>, <code>export_figure</code></td><td>Tạo <code>output/&lt;run_id&gt;/</code>, chặn ghi vào <code>.data</code>/<code>src</code>, ghi nguyên tử và đọc lại kiểm chứng.</td><td>Không gọi vòng lặp train.</td></tr>
  </tbody>
</table>

<hr />

<h2>4. Luồng dữ liệu</h2>

<pre><code class="language-text">.data/lab/lab2/cifar-10-batches-py (chỉ đọc · SHA-256 verified)
     │
     ▼
 data.build_cifar10_loaders ──► Stratified Split (Train ∩ Val = ∅ · ImageNet Norm 128×128)
     │
     ▼
 models.build_pretrained_model (ResNet-18 / VGG-11-BN / DenseNet-121)
     │
     ├──► experiments.run_arch_suite (4 cấu hình P04 + TensorBoard) ──► Best P04: EXP-FT-DENSENET (81.00%)
     │
     └──► experiments.run_hparam_suite (3 biến thể P05 + TensorBoard) ──► Best P05: HP-BS-32 (85.33%)
                │
                ▼
         trainer.save_checkpoint + verify_checkpoint_parity (weights_only=True, max_abs_diff = 0.0)
                │
                ▼
         metrics.predict_loader trên tập Test ──► Baseline TL: 66.20% vs Best FT: 81.80% (+15.60%)
                │
                ▼
         figures + html_visualize + export ──► output/&lt;run_id&gt;/ (manifest COMPLETED, CSV, PNG, .pt, TB logs)</code></pre>

<hr />

<h2>5. Quy ước dữ liệu &amp; Bất biến Frozen BatchNorm</h2>

<ul>
  <li><strong>Tensor đầu vào:</strong> <code>[B, 3, H, W]</code> (<code>H = W = 128</code>), <code>torch.float32</code>, chuẩn hóa theo <code>IMAGENET_MEAN = (0.485, 0.456, 0.406)</code> và <code>IMAGENET_STD = (0.229, 0.224, 0.225)</code>.</li>
  <li><strong>Tensor nhãn:</strong> <code>[B]</code>, <code>torch.int64</code> trong <code>0..9</code>.</li>
  <li><strong>Frozen BatchNorm Invariant:</strong> Ngay sau <code>model.train()</code> trong <code>train_one_epoch()</code>, gọi <code>set_frozen_bn_eval(model)</code> để mọi lớp <code>nn.BatchNorm2d</code> có <code>requires_grad == False</code> giữ chế độ <code>eval()</code>, không làm lệch <code>running_mean</code>/<code>running_var</code> đã học từ ImageNet.</li>
</ul>

<hr />

<h2>6. Cấu hình thử nghiệm (P04 &amp; P05)</h2>

<table>
  <thead><tr><th>Pha</th><th>Mã thí nghiệm</th><th>Kiến trúc</th><th>Chế độ</th><th>LR</th><th>Batch</th><th>Dropout / WD</th></tr></thead>
  <tbody>
    <tr><td>P04</td><td><code>EXP-TL-RESNET</code></td><td><code>resnet18</code></td><td><code>freeze</code></td><td>1e-3</td><td>64</td><td>0.2 / 1e-4</td></tr>
    <tr><td>P04</td><td><code>EXP-FT-RESNET</code></td><td><code>resnet18</code></td><td><code>partial_unfreeze</code></td><td>3e-4</td><td>64</td><td>0.2 / 1e-4</td></tr>
    <tr><td>P04</td><td><code>EXP-FT-VGG</code></td><td><code>vgg11_bn</code></td><td><code>partial_unfreeze</code></td><td>3e-4</td><td>64</td><td>0.2 / 1e-4</td></tr>
    <tr><td>P04</td><td><code>EXP-FT-DENSENET</code></td><td><code>densenet121</code></td><td><code>partial_unfreeze</code></td><td>3e-4</td><td>64</td><td>0.2 / 1e-4</td></tr>
    <tr><td>P05</td><td><code>HP-LR-HIGH</code></td><td>Best P04</td><td><code>partial_unfreeze</code></td><td>1e-3</td><td>64</td><td>0.2 / 1e-4</td></tr>
    <tr><td>P05</td><td><code>HP-BS-32</code></td><td>Best P04</td><td><code>partial_unfreeze</code></td><td>3e-4</td><td>32</td><td>0.2 / 1e-4</td></tr>
    <tr><td>P05</td><td><code>HP-REG</code></td><td>Best P04</td><td><code>partial_unfreeze</code></td><td>3e-4</td><td>64</td><td>0.3 / 1e-3</td></tr>
  </tbody>
</table>

<hr />

<h2>7. Vòng đời phiên chạy &amp; Hợp đồng tệp đầu ra</h2>

<p>Mỗi lượt chạy tạo thư mục duy nhất <code>src/lab/lab_2/output/&lt;UTC_microsecond&gt;_&lt;hex6&gt;/</code> (được <code>.gitignore</code> loại trừ): ghi <code>manifest.json</code> trạng thái <code>RUNNING</code> ở <code>C01</code>, xuất 4 tệp CSV, 6 tệp PNG, 2 cặp checkpoint (<code>.pt</code> + <code>.meta.json</code>), 7 thư mục sự kiện <code>tensorboard/&lt;exp_id&gt;/</code>, xác minh SHA-256 nguồn trước/sau rồi chốt nguyên tử sang <code>COMPLETED</code> bằng <code>os.replace</code>.</p>

<hr />

<h2>8. Kiểm chứng TensorBoard &amp; Checkpoint an toàn</h2>

<ul>
  <li><strong>TensorBoard:</strong> <code>SummaryWriter</code> chạy trong <code>try/finally</code> (<code>flush()</code> + <code>close()</code>), ghi đủ 4 hạng mục <code>add_scalar</code>, <code>add_graph</code>, <code>add_image</code> và <code>add_histogram</code>.</li>
  <li><strong>Checkpoint:</strong> Tách riêng <code>state_dict</code> và metadata cấu hình; nạp lại bằng <code>torch.load(..., weights_only=True)</code> và xác nhận sai số logits <code>max_abs_diff = 0.0 &lt; 1e-6</code>.</li>
</ul>

<hr />

<h2>9. Kiểm thử 4 tầng chứng minh kiến trúc</h2>

<table>
  <thead><tr><th>Tầng</th><th>Thư mục</th><th>Trọng tâm xác minh</th><th>Kết quả</th></tr></thead>
  <tbody>
    <tr><td>1</td><td><code>config/__tests__/</code></td><td>Override env sau import, chặn đường dẫn tương đối, hằng số &amp; spec</td><td>4 passed</td></tr>
    <tr><td>2</td><td><code>src/__tests__/</code></td><td>Tách tập, 3 kiến trúc + frozen BN eval, TensorBoard event, parity, export safety, HTML escape</td><td>20 passed</td></tr>
    <tr><td>3</td><td><code>notebook/__tests__/</code></td><td><code>nbformat</code> v4, 0 comment/0 docstring/0 icon, chạy sạch 12 cell qua <code>NotebookClient</code></td><td>3 passed</td></tr>
    <tr><td>4</td><td><code>__tests__/</code></td><td>Tích hợp end-to-end từ dữ liệu tới CSV, PNG, checkpoint, TensorBoard và <code>COMPLETED</code></td><td>1 passed</td></tr>
  </tbody>
</table>

<hr />

<h2>10. Hạn chế hiện tại &amp; Phạm vi mở rộng</h2>

<ul>
  <li>Trên CPU không có CUDA, chế độ mặc định <code>CPU_STRATIFIED_PRETRAINED</code> chạy trên tập phân tầng thật của CIFAR-10 (<code>800 train / 300 val / 500 test</code>, <code>128×128</code>, <code>2 epochs</code>) để hoàn tất 7 lượt huấn luyện trong ~3 phút. Khi chạy trên GPU hoặc đặt <code>DL_LAB2_FULL_CPU=1</code>, hệ thống tự động chạy đủ <code>40k / 10k / 10k × 8 epochs</code>.</li>
  <li>Có thể mở rộng thêm lịch điều chỉnh LR (<code>CosineAnnealingLR</code>) và Mixup/CutMix ở giai đoạn fine-tuning nâng cao.</li>
</ul>

<hr />

<h2>11. Tài liệu liên quan</h2>

<ul>
  <li><a href="../../../../../plan/plan_overview/lab/lab2/plan_overview_lab2.md">plan_overview_lab2.md</a></li>
  <li><a href="../../../../../plan/plan_detail/lab/lab2/plan_detail_lab2.md">plan_detail_lab2.md</a></li>
  <li><a href="../../../audit/lab/lab2/code_base_audit.md">code_base_audit.md</a></li>
  <li><a href="../../../report/lab/lab2/lab2_report.html">lab2_report.html</a></li>
  <li><a href="../../../../../save_log_agents/lab/lab2/README.md">Agent Session Log · Lab 2</a></li>
</ul>
