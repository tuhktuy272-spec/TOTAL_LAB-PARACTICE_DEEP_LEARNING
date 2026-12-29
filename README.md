<h1 align="center">DEEP LEARNING · TOTAL LAB &amp; PRACTICE</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Deep%20Learning-Multi--Track%20Labs-16324F?style=for-the-badge" alt="Deep Learning" />
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-Governed-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/NumPy-Scientific-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/Matplotlib-Visualization-11557C?style=for-the-badge" alt="Matplotlib" />
  <img src="https://img.shields.io/badge/Jupyter-Notebook%20First-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter" />
  <img src="https://img.shields.io/badge/pytest-4--Layer%20Tests-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white" alt="pytest" />
</p>

<p align="center"><strong>Lab 1–5 · Coursework · Presentation · Shared Libraries · Agent Governance</strong></p>

<hr />

<h2>Project overview</h2>

<p>Kho bài tập và thực hành môn <strong>Deep Learning</strong>, tổ chức theo mô hình <strong>đa nhánh (multi-track)</strong>: mỗi bài thực hành là một thư mục độc lập dưới <code>src/lab/</code>, dùng chung thư viện trong <code>libs/</code>, tài liệu kế hoạch và quy chuẩn trong <code>docs/</code> và bộ quy tắc cho AI agent trong <code>.agents/</code>.</p>

<p>Mỗi bài lab được thiết kế thành một package Python tự chứa với khung thống nhất (<code>config/</code>, <code>src/</code>, <code>notebook/</code>, <code>__tests__/</code>), tách bạch ba vùng: dữ liệu gốc (<code>.data/</code> chỉ đọc), mã nguồn (<code>src/</code>) và đầu ra mỗi lượt chạy (<code>src/lab/lab_N/output/</code>, không commit).</p>

<hr />

<h2>Tracks &amp; Labs</h2>

<table>
  <thead>
    <tr><th>#</th><th>Thành phần</th><th>Nội dung theo chương học</th><th>Trạng thái</th></tr>
  </thead>
  <tbody>
    <tr><td>1</td><td><strong>Lab 1</strong> (Chương 2 · ANNs)</td><td>Phân loại ảnh FashionMNIST bằng MLP với PyTorch (Tensor, DataLoader, Autograd, Save/Load, thử nghiệm kiến trúc).</td><td>Completed</td></tr>
    <tr><td>2</td><td><strong>Lab 2</strong> (Chương 3 · DNNs)</td><td>Kiến trúc có sẵn từ <code>torchvision.models</code> (ResNet, VGG, DenseNet), Transfer Learning, Fine-tuning &amp; TensorBoard trên CIFAR-10.</td><td>Plan ready</td></tr>
    <tr><td>3</td><td><strong>Lab 3</strong> (Chương 4 · Fine-tune)</td><td>Hugging Face Transformers (Sentiment Analysis &amp; Fine-tune phân loại văn bản nhị phân) + khảo sát Optimizer, LR Scheduler, Gradient Clipping.</td><td>Plan ready</td></tr>
    <tr><td>4</td><td><strong>Lab 4</strong> (Chương 5 · CNNs)</td><td>Tự dựng CNN phân loại ảnh CIFAR-10 &amp; Phát hiện vật thể (Object Detection với YOLOv8 / Faster R-CNN, IoU/GIoU/DIoU/CIoU, Focal Loss, NMS, mAP).</td><td>Plan ready</td></tr>
    <tr><td>5</td><td><strong>Lab 5</strong> (Chương 6 · RNNs)</td><td>Biểu diễn chuỗi (Integer, One-Hot, Embedding, Padding/Truncation) &amp; so sánh Vanilla RNN, LSTM, GRU, BiLSTM + minh họa <code>char-rnn</code>.</td><td>Plan ready</td></tr>
    <tr><td>6</td><td><strong>Coursework</strong></td><td><strong>Vision Transformer (ViT)</strong>: Cơ chế Patch/Positional Embedding &amp; CLS token, theo dõi tensor 224×224, so sánh ViT vs CNN, demo pretrained ViT-B/16 (10–20 ảnh, Top-5, Occlusion ≥ 3 ca, Attention Rollout) theo chuẩn 21 bước ML.</td><td>Plan ready</td></tr>
    <tr><td>7</td><td><strong>Presentation</strong></td><td>Tài liệu và mã nguồn trình bày môn học.</td><td>Scaffolded</td></tr>
  </tbody>
</table>

<hr />

<h2>Folder structure</h2>

<pre><code>TOTAL_LAB-PARACTICE_DEEP_LEARNING/
├── README.md
├── .gitignore
├── .env.example
├── .agents/                          Quy tắc &amp; template cho AI agent
├── docs/
│   ├── plan/
│   │   ├── plan_overview/lab/lab1..lab5/
│   │   ├── plan_detail/lab/lab1..lab5/
│   │   ├── plan_before_process/
│   │   └── plan_to_refactor&amp;fix/
│   ├── rule_for_human&amp;AI/
│   ├── description&amp;report/
│   │   ├── architecture/
│   │   ├── audit/
│   │   └── report/
│   ├── bugs/
│   └── save_log_agents/
├── src/
│   ├── lab/ (lab_1 .. lab_5, commons)
│   ├── coursework/
│   └── presentation/
├── libs/shared/
├── tests/
└── .data/                            Dữ liệu gốc (chỉ đọc, không commit)
</code></pre>
