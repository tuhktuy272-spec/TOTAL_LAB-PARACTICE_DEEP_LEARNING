# Lab 3 · Bắt đầu với Hugging Face và Khảo sát Thuật toán Huấn luyện

**DEEP_LEARNING · Plan Overview · V1.1 · 29/12/2026**

**Kết quả cần đạt** là một notebook chạy lại được từ đầu trên Windows và macOS, hoàn thành trọn vẹn hai bài của **Thực hành 3 · Chương 4 (Tinh chỉnh mô hình và các thuật toán huấn luyện)**:
- **Bài 1:** Phân tích cảm xúc với mô hình có sẵn trên Hugging Face Hub và quan sát bước tách từ (`tokenizer`).
- **Bài 2:** Fine-tune mô hình ngôn ngữ có sẵn (`distilbert-base-uncased`) cho bài toán phân loại văn bản nhị phân bằng `transformers`, `datasets`, `evaluate` và `Trainer`, kết hợp khảo sát các thuật toán huấn luyện trong Chương 4: bộ tối ưu (`SGD`, `Adam`, `AdamW`), lịch tốc độ học (`StepLR`, `CosineAnnealingLR`, `Linear`), chống học vẹt (`Weight Decay`, `Early Stopping`) và cắt ngưỡng gradient (`Gradient Clipping`).

Tài liệu này mô tả quy trình, lệnh chuẩn bị môi trường, tham số thử nghiệm và điều kiện hoàn thành. Tổ chức module, hợp đồng hàm, kịch bản cell và kiểm thử 4 tầng nằm ở **Plan Detail**.

[5W1H](#scope) · [Môi trường](#setup) · [Bài 1: Sentiment Hub](#part1) · [Bài 2: Dữ liệu & Tokenize](#data) · [Bài 2: Fine-tune Trainer](#finetune) · [Optimizer & LR Scheduler](#optim) · [Đánh giá Test](#eval) · [Nghiệm thu](#verify) · [Tra lỗi](#trouble) · [Tài liệu](#sources)

<a id="scope"></a>

## 01. Tổng quan theo 5W1H

| Câu hỏi | Trả lời cho Lab 3 |
|---|---|
| **What · Làm gì?** | Thực hiện Bài 1 (phân tích cảm xúc với mô hình sẵn trên Hugging Face Hub + tokenization) và Bài 2 (fine-tune `distilbert-base-uncased` cho phân loại văn bản 2 lớp bằng `Trainer`), kèm so sánh `AdamW`/`Adam`/`SGD`, LR scheduler (`linear`/`cosine`/`constant`), Early Stopping và Gradient Clipping. |
| **Why · Vì sao?** | Hiểu cách sử dụng hệ sinh thái Hugging Face (`transformers`, `datasets`, `evaluate`, `Trainer`) và nắm rõ tác động thực tế của các bộ tối ưu, lịch giảm learning rate và cắt ngưỡng gradient trong quá trình fine-tuning. |
| **Who · Ai làm?** | Sinh viên thực hiện kế hoạch, chạy so sánh các cấu hình huấn luyện và nhận xét. Người chấm chạy lại notebook và đối chiếu bảng số liệu cùng kiểm thử. |
| **Where · Ở đâu?** | Terminal (Windows PowerShell hoặc macOS/Linux) trong `.venv`; cache dữ liệu và model lưu cục bộ tại `.data/lab/lab3/`. |
| **When · Thứ tự nào?** | P00–P01 cài đặt thư viện Hugging Face, P02 thực hiện Bài 1 (Sentiment & Tokenize), P03 tải & tiền xử lý tập dữ liệu văn bản 2 lớp, P04 Fine-tune bằng `Trainer`, P05 khảo sát Optimizer/LR Scheduler/Gradient Clipping, P06 đánh giá trên tập test, P07 xuất kết quả và nghiệm thu. |
| **How · Bằng cách nào?** | Dùng `torch`, `transformers`, `datasets`, `evaluate`, `accelerate`, `scikit-learn`, `matplotlib`, `pytest` và `nbclient`. |

### Đối chiếu với đề bài (Thực hành 3 · Chương 4)

| Yêu cầu đề bài | Giai đoạn | Bằng chứng cần có |
|---|---|---|
| Cài đặt thư viện Hugging Face | P00–P01 | Phiên bản `torch`, `transformers`, `datasets`, `evaluate`, `accelerate` và `pip check`. |
| Bài 1: Dùng mô hình cảm xúc Hub, tokenize câu mẫu và dự đoán | P02 | Bảng `tokens`, `input_ids`, `attention_mask` và nhãn cảm xúc + xác suất trên 10 câu mẫu. |
| Bài 2.1–2.4: Tải dataset 2 lớp, tokenizer và tiền xử lý | P03 | Bảng số mẫu `train`/`val`/`test`, phân bố độ dài token và `DataCollatorWithPadding`. |
| Bài 2.5–2.6: Khai báo tham số huấn luyện và fine-tune bằng `Trainer` | P04 | Lịch sử `train_loss`, `eval_loss`, `eval_accuracy`, `eval_f1` và checkpoint tốt nhất. |
| Nội dung Chương 4: Optimizer, LR Scheduler, Early Stopping, Grad Clip | P05 | Bảng so sánh các cấu hình tối ưu + biểu đồ đường cong `learning_rate` theo bước. |
| Bài 2.7: Đánh giá kết quả sau fine-tune | P06 | Bảng so sánh trước và sau fine-tune trên tập `test` (Accuracy, Precision, Recall, F1) và ma trận nhầm lẫn. |

### Theo dõi một mẫu văn bản từ đầu đến cuối

**Dữ liệu chính** là bộ phân loại văn bản nhị phân **IMDB** (tích cực / tiêu cực). Tập gốc được lưu cục bộ tại `.data/lab/lab3/` (chỉ đọc sau khi tải, đối chiếu SHA-256 trước và sau lượt chạy). Để chạy thực tế mượt mà trên cả máy chỉ có CPU (`torch 2.16.0+cpu`) lẫn GPU CUDA, hệ thống tách phân tầng cố định theo `seed = 42` không giao nhau (`Train ∩ Val = ∅`) với quy mô minh bạch theo phần cứng (`CPU_STRATIFIED` trên CPU hoặc toàn bộ tập khi có GPU / đặt `DL_LAB3_FULL_CPU=1`) và ghi rõ vào `manifest.json`. Văn bản được tách từ bằng `AutoTokenizer` với `truncation=True, max_length=256` và đệm động theo từng batch qua `DataCollatorWithPadding`.

<a id="setup"></a>

## 02. P00–P01 · Từ Terminal đến notebook

### P00 · Chọn đúng thư mục và kích hoạt môi trường

Windows PowerShell

```powershell
Set-Location -LiteralPath "TOTAL_LAB-PARACTICE_DEEP_LEARNING"
Get-Location
.\.venv\Scripts\Activate.ps1
python -c "import sys; print(sys.executable); assert sys.prefix != sys.base_prefix"
```

macOS hoặc Linux

```bash
cd "TOTAL_LAB-PARACTICE_DEEP_LEARNING"
source .venv/bin/activate
python3 -c "import sys; print(sys.executable); assert sys.prefix != sys.base_prefix"
```

**Đạt P00** khi `sys.prefix` trỏ đúng vào `.venv` của dự án Deep Learning.

### P01 · Cài đặt thư viện Hugging Face và đăng ký kernel `dl-lab3`

```powershell
python -m pip install torch transformers datasets evaluate accelerate scikit-learn matplotlib jupyterlab ipykernel pytest nbclient nbformat
python -m pip check
python -m ipykernel install --sys-prefix --name dl-lab3 --display-name "Python 3 (DL Lab 3)"
jupyter kernelspec list
python -c "import torch, transformers, datasets, evaluate; print('PyTorch', torch.__version__, 'Transformers', transformers.__version__, 'Datasets', datasets.__version__)"
```

| Tên gói khi cài | Tên import | Công dụng trong Lab 3 |
|---|---|---|
| `torch` | `torch` | Tensor, thiết bị CPU/CUDA, optimizer và gradient clipping. |
| `transformers` | `transformers` | `AutoTokenizer`, `AutoModelForSequenceClassification`, `Trainer`, `EarlyStoppingCallback`. |
| `datasets` | `datasets` | Tải và tách bộ dữ liệu văn bản nhị phân IMDB lưu tại `.data/lab/lab3/`. |
| `evaluate`, `scikit-learn` | `evaluate`, `sklearn` | Tính Accuracy, Precision, Recall, F1-Score và Confusion Matrix 2×2. |
| `accelerate` | `accelerate` | Backend điều phối huấn luyện bắt buộc cho Hugging Face `Trainer`. |
| `matplotlib`, `pytest`, `nbclient`, `nbformat` | Công cụ vẽ & kiểm thử | Biểu đồ histogram, quỹ đạo LR, learning curves và chạy kiểm thử 4 tầng. |

**Đạt P01** khi các gói Hugging Face import thành công, `pip check` sạch, kernel `dl-lab3` hiện trong `jupyter kernelspec list` và cell `C01` chạy không lỗi.

<a id="part1"></a>

## 03. P02 · Bài 1: Phân tích cảm xúc với Hugging Face Hub

| 5W1H | Quyết định |
|---|---|
| What / Why | Nạp trực tiếp `distilbert-base-uncased-finetuned-sst-2-english`, xem chi tiết quá trình tokenize và chạy dự đoán cảm xúc cho các câu mẫu. |
| Who / Where | `src/inference.py`. |
| When / How | Sau P01. |

**Các bước thực hiện:**
1. Tách từ các câu mẫu, hiển thị `tokens`, `input_ids`, `attention_mask` và giải thích `[CLS]`, `[SEP]`, `[PAD]`.
2. Dự đoán cảm xúc trên 10 câu mẫu (tích cực, tiêu cực, phủ định) và lập bảng đối chiếu nhãn + xác suất Softmax.

**Đạt P02** khi có đủ bảng tokenization và kết quả dự đoán trên 10 câu mẫu.

<a id="data"></a>

## 04. P03 · Bài 2: Tải dữ liệu văn bản 2 lớp và tiền xử lý

| 5W1H | Quyết định |
|---|---|
| What / Why | Tải bộ dữ liệu IMDB vào `.data/lab/lab3/`, tách `train`/`val`/`test`, xem phân bố độ dài câu và tokenize cho `DistilBERT`. |
| Who / Where | `src/data.py`. |
| When / How | Sau P02. |

**Các bước thực hiện:**
1. Tải dataset `imdb`, tách `train`/`val`/`test` cố định theo seed `42`.
2. Vẽ histogram độ dài token và chọn `max_length = 256`.
3. Tokenize toàn bộ tập và dùng `DataCollatorWithPadding` để đệm động theo từng batch.

**Đạt P03** khi có bảng phân bố nhãn, histogram độ dài token và batch mẫu sau đệm động.

<a id="finetune"></a>

## 05. P04 · Bài 2: Fine-tune mô hình bằng `Trainer`

| 5W1H | Quyết định |
|---|---|
| What / Why | Fine-tune `distilbert-base-uncased` bằng `Trainer` với `AdamW`, `EarlyStoppingCallback`, `max_grad_norm=1.0` và đối chiếu với mốc trước khi fine-tune. |
| Who / Where | `src/trainer.py`. |
| When / How | Sau P03. |

**Cấu hình chuẩn (`EXP-FT-BASE`):** `AdamW(lr=2e-5, weight_decay=0.01)`, `lr_scheduler_type="linear"`, `warmup_ratio=0.1`, `max_grad_norm=1.0`, `EarlyStoppingCallback(patience=2)`, `load_best_model_at_end=True`.

**Đạt P04** khi fine-tune hoàn tất, lưu checkpoint tốt nhất và có biểu đồ loss/F1 theo epoch.

<a id="optim"></a>

## 06. P05 · Khảo sát Optimizer, LR Scheduler và Gradient Clipping

| Mã thử nghiệm | Thay đổi so với `EXP-FT-BASE` | Điều cần quan sát |
|---|---|---|
| `EXP-FT-BASE` | `AdamW(lr=2e-5, wd=0.01)`, `linear` warmup, `clip=1.0` | Mốc chuẩn Fine-tuning |
| `EXP-OPT-ADAM` | Đổi sang `Adam` thường | So sánh `AdamW` với `Adam` |
| `EXP-OPT-SGD` | Đổi sang `SGD(lr=5e-4, momentum=0.9)` | So sánh tốc độ hội tụ SGD với họ Adam |
| `EXP-SCH-COSINE` | Đổi LR scheduler sang `cosine` | So sánh đường cong giảm LR mượt |
| `EXP-SCH-CONST` | Giữ LR cố định (`constant`) | Kiểm tra lợi ích của LR Scheduling |
| `EXP-NO-CLIP` | Tắt Gradient Clipping (`max_grad_norm=0.0`) | So sánh độ ổn định loss và chuẩn gradient |

**Đạt P05** khi có bảng so sánh đủ 6 cấu hình trên `val` và biểu đồ quỹ đạo `learning_rate` theo bước.

<a id="eval"></a>

## 07. P06 · Đánh giá kết quả trên tập Test

1. Đánh giá mốc *trước fine-tune*, Baseline (`EXP-FT-BASE`) và cấu hình tốt nhất trên tập `test`: `Accuracy`, `Precision`, `Recall`, `F1-Score` và ma trận nhầm lẫn 2×2.
2. Hiển thị bảng một số câu dự đoán đúng và câu dự đoán sai tiêu biểu (câu phủ định, mỉa mai hoặc quá dài bị cắt bớt) để nhận xét.

**Đạt P06** khi có bảng điểm trên `test`, ma trận nhầm lẫn và bảng ví dụ dự đoán.

<a id="verify"></a>

## 08. P07 · Xuất kết quả và nghiệm thu

- Đầu ra lưu tại `src/lab/lab_3/output/<run_id>/` (không commit; xác nhận bằng `git check-ignore -v src/lab/lab_3/output/probe.png`).
- [ ] Chạy **Restart Kernel and Run All Cells** không lỗi (`allow_errors=False`) với bảng HTML tiếng Việt có dấu 100%.
- [ ] Hoàn thành đủ Bài 1 (Sentiment Hub) và Bài 2 (Fine-tune `Trainer` + khảo sát 6 cấu hình thuật toán Chương 4).
- [ ] 0 comment, 0 docstring giải thích, 0 icon/emoji trong mã `.py`, test, `.css` và code cell notebook.
- [ ] Đủ 4 tầng kiểm thử `pytest` đạt xanh.
- [ ] Hoàn thiện đủ tài liệu đồng bộ: `docs/description&report/architecture/adr/lab/lab3/architecture_lab3.md` (11 mục), `docs/description&report/audit/lab/lab3/code_base_audit.md`, `docs/description&report/report/lab/lab3/lab3_report.html`, hệ thống 9 `README.md` trong `src/lab/lab_3/` và 6 nhật ký tại `docs/save_log_agents/lab/lab3/`.

<a id="trouble"></a>

## 09. Tra lỗi theo hiện tượng

| Hiện tượng | Thao tác xử lý |
|---|---|
| Lỗi thiếu `accelerate` khi tạo `Trainer` | Chạy `python -m pip install accelerate` trong `.venv` và khởi động lại kernel. |
| Cảnh báo `evaluation_strategy` lỗi thời | Dùng tham số `eval_strategy="epoch"` của `transformers` bản mới. |
| Hết RAM/VRAM khi fine-tune | Giảm `per_device_train_batch_size` xuống `8` hoặc `16` và giữ `max_length=128..256`. |
| Chạy unit test khi không có mạng | Dùng `DistilBertConfig` siêu nhỏ khởi tạo nội bộ trong test, không tải từ Hub. |

<a id="sources"></a>

## 10. Tài liệu chính thức để tra cứu

| Nội dung | Nguồn |
|---|---|
| Tài liệu bài giảng | Chương 4 (`Chapter 4 - TINH CHINH MO HINH VA THUAT TOAN HUAN LUYEN (VI).pdf`, Slide 7–25) — TS. Nguyễn Thị Khánh Tiên (UTH) |
| Hugging Face | [Fine-tune a pretrained model](https://huggingface.co/docs/transformers/en/training#fine-tune-a-pretrained-model) · [Sentiment Analysis Blog](https://huggingface.co/blog/sentiment-analysis-python) · [Trainer API](https://huggingface.co/docs/transformers/main_classes/trainer) |
| Kaggle tham khảo (slide) | [Sentiment Analysis using Hugging Face](https://www.kaggle.com/code/gauravduttakiit/sentiment-analysis-using-hugging-face) · [Fine-tuning BERT for Text Classification](https://www.kaggle.com/code/neerajmohan/fine-tuning-bert-for-text-classification) |
| PyTorch Optimizers | [torch.optim](https://pytorch.org/docs/stable/optim.html) · [clip_grad_norm_](https://pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html) |
| Kiểm thử | [pytest](https://docs.pytest.org/) · [nbclient](https://nbclient.readthedocs.io/en/latest/client.html) |
