# Lab 5 · Kế hoạch triển khai chi tiết Biểu diễn Chuỗi và Mạng nơ-ron hồi quy (RNN, LSTM, GRU)

**DEEP_LEARNING · Plan Detail · V1.0 · 28/12/2026**

**Mục tiêu.** Mở `src/lab/lab_5/notebook/notebook_lab5.ipynb`, chọn kernel `dl-lab5` và chạy từ đầu đến cuối để triển khai 3 kỹ thuật mã hóa chuỗi (Integer, One-Hot, Embedding), Padding/Truncation, so sánh 4 kiến trúc hồi quy (`SimpleRNN`, `SimpleLSTM`, `SimpleGRU`, `BiLSTM`) kèm Gradient Clipping và minh họa sinh chuỗi ký tự `char-rnn`.

**Căn cứ.** Kế thừa P00–P07 của `plan_overview_lab5.md` V1.0 (Chương 6: Mạng nơ-ron hồi quy). Đây là thiết kế đích; chỉ viết mã sau khi thống nhất kế hoạch.

[01. Phạm vi](#scope) · [02. Kiến trúc](#architecture) · [03. Danh mục tệp](#files) · [04. Cấu hình](#config) · [05. Môi trường & import](#setup) · [06. Hàm xử lý](#functions) · [07. Bảng HTML](#html) · [08. Notebook](#notebook) · [09. Đầu ra](#outputs) · [10. Kiểm thử](#tests) · [11. Thứ tự triển khai](#delivery) · [12. Tra cứu](#refs)

<a id="scope"></a>

## 01. Phạm vi và quyết định theo 5W1H

| Câu hỏi | Quyết định triển khai |
|---|---|
| **What · Làm gì?** | Xây dựng package `lab_5` gồm quản lý từ điển (`vocab.py`), nạp & đệm chuỗi (`data.py`), 4 kiến trúc RNN + `CharGRU` (`models.py`), huấn luyện có ghi chuẩn gradient (`trainer.py`), metrics và xuất báo cáo. |
| **Why · Vì sao chia như vậy?** | Tách rõ `vocab.py` và `models.py` giúp kiểm thử chính xác việc mã hóa/đệm `<PAD>=0`, tính bất biến padding của `pack_padded_sequence` và giới hạn ngưỡng `clip_grad_norm_`. |
| **Who · Ai sử dụng?** | Sinh viên thực hành và so sánh 4 họ RNN; người chấm chạy lại notebook và bộ `pytest` 4 tầng. |
| **Where · Ở đâu?** | Mã nguồn tại `src/lab/lab_5/`, dữ liệu tại `.data/lab/lab5/`, đầu ra tại `src/lab/lab_5/output/<run_id>/`. |
| **When · Theo thứ tự nào?** | Triển khai tuần tự `IMP-00` → `IMP-09`. |
| **How · Gọi thế nào?** | Notebook import qua tiền tố `lab_5`, truyền cấu hình tường minh và hiển thị bằng Matplotlib + HTML. |

### Đường dẫn cần phân biệt

| Thành phần | Vị trí tính từ gốc repository | Quyền sử dụng trong Lab 5 |
|---|---|---|
| Dữ liệu gốc | `.data/lab/lab5/` | Cache dataset văn bản & văn bản mẫu cho `char-rnn`, chỉ đọc sau khi tải. |
| Mã nguồn Lab 5 | `src/lab/lab_5/` | Package tự chứa, import qua `lab_5`. |
| Notebook chính thức | `src/lab/lab_5/notebook/notebook_lab5.ipynb` | Một notebook duy nhất cho Lab 5. |
| Đầu ra chạy thử | `src/lab/lab_5/output/<run_id>/` | Tạo mới theo từng lần chạy, không commit. |

<a id="architecture"></a>

## 02. Kiến trúc và ranh giới công việc

### 2.1. Luồng dữ liệu của một lần chạy

```mermaid
flowchart TD
    A["config · Đường dẫn, vocab & cấu hình RNN"] --> B["data · Tải dữ liệu & tách train/val/test"]
    B --> C["vocab · Xây từ điển trên train (<PAD>=0, <UNK>=1)"]
    C --> D["data · Integer / One-Hot / Padding + lengths"]
    D --> E["models · SimpleRNN, SimpleLSTM, SimpleGRU, BiLSTM"]
    E --> F["trainer · Train/Val + đo chuẩn gradient L2 & Gradient Clipping"]
    F --> G["experiments · So sánh 5 cấu hình trên val"]
    G --> H["metrics · Đánh giá Test & ma trận nhầm lẫn"]
    C --> I["models · CharGRU sinh chuỗi ký tự theo temperature"]
    H --> J["figures & html_visualize · Biểu đồ grad norm, loss, bảng"]
    I --> J
    J --> K["export · Lưu manifest, CSV, PNG, checkpoints"]
```

### 2.2. Quyền phụ thuộc giữa các module

| Thành phần | Được phép import | Giới hạn trách nhiệm (bị cấm) |
|---|---|---|
| `notebook/` | `lab_5.config`, `lab_5.src.*`, `IPython.display` | Chỉ điều phối, hiển thị và nhận xét. Không viết vòng lặp train hay công thức RNN. |
| `config/` | Thư viện chuẩn | Đọc `DL_LAB5_DATA_DIR`, `DL_LAB5_OUTPUT_DIR` lúc gọi. Không import `torch`. |
| `src/vocab.py` | Thư viện chuẩn (`collections`, `re`), `numpy` | Tách từ, xây từ điển trên `train`, mã hóa Integer/One-Hot, cắt và đệm `<PAD>=0`. |
| `src/data.py` | `torch`, `datasets`, `src/vocab.py` | Tải dữ liệu, tách tập, tạo `SequenceDataset` và `collate_padded_batch`. |
| `src/models.py` | `torch`, `torch.nn` | Định nghĩa `SimpleRNN`, `SimpleLSTM`, `SimpleGRU`, `BiLSTM` (dùng `pack_padded_sequence`) và `CharGRU`. |
| `src/trainer.py` | `torch`, `src/metrics.py` | Huấn luyện phân loại chuỗi + ghi `grad_norms` trước/sau `clip_grad_norm_`, lưu/tải checkpoint và huấn luyện `CharGRU`. |
| `src/metrics.py` | `numpy`, `sklearn.metrics`, `math` | Tính Accuracy, Precision, Recall, F1, Confusion Matrix và Perplexity. |
| `src/experiments.py` | `src/data.py`, `src/models.py`, `src/trainer.py`, `src/metrics.py` | Điều phối 5 cấu hình `RNN-00..RNN-04` trên `val`. Không vẽ hay ghi file. |
| `src/figures.py`, `src/html_visualize/` | `matplotlib`, `numpy`, `html` | Trả `Figure` hoặc chuỗi HTML (`.lab5-table`) đã escape an toàn. |
| `src/export.py` | Thư viện chuẩn, `json`, `csv`, `torch` | Quản lý `output/<run_id>/`, chặn ghi vào `.data`/`src`, ghi và đọc kiểm chứng. |

**Quy tắc trình bày bắt buộc.** 0 comment, 0 docstring giải thích, 0 icon/emoji trong toàn bộ mã `.py`, test, `.css` và code cell notebook. Không import chéo giữa các lab.

<a id="files"></a>

## 03. Cây thư mục đích và trách nhiệm từng tệp

```text
src/lab/lab_5/
├── README.md
├── __init__.py
├── __tests__/
│   └── test_lab5_flow.py
├── config/
│   ├── __init__.py
│   ├── paths.py
│   ├── settings.py
│   └── __tests__/
│       └── test_config.py
├── notebook/
│   ├── notebook_lab5.ipynb
│   └── __tests__/
│       ├── test_notebook.py
│       └── test_run_notebook.py
└── src/
    ├── __init__.py
    ├── vocab.py
    ├── data.py
    ├── models.py
    ├── trainer.py
    ├── metrics.py
    ├── experiments.py
    ├── figures.py
    ├── export.py
    ├── html_visualize/
    │   ├── __init__.py
    │   ├── tables.py
    │   └── theme.css
    └── __tests__/
        ├── test_vocab.py
        ├── test_data.py
        ├── test_models.py
        ├── test_trainer.py
        ├── test_metrics.py
        ├── test_experiments.py
        ├── test_export.py
        └── test_visuals.py
```

<a id="config"></a>

## 04. Cấu hình (`config/paths.py`, `config/settings.py`)

- `paths.py`: `repo_root()`, `data_root()` (`DL_LAB5_DATA_DIR`), `output_root()` (`DL_LAB5_OUTPUT_DIR`), yêu cầu đường dẫn tuyệt đối khi override.
- `settings.py`:
  - `PAD_TOKEN = "<PAD>"`, `UNK_TOKEN = "<UNK>"`, `PAD_ID = 0`, `UNK_ID = 1`.
  - `VocabConfig(max_size=10000, min_freq=2, max_len=200)`.
  - `RNN_SPECS`: tuple 5 cấu hình `RNN-00..RNN-04`.
  - `CHAR_RNN_CONFIG`: `seq_len=64`, `hidden_dim=128`, `temperatures=(0.5, 1.0, 1.5)`.

<a id="setup"></a>

## 05. Môi trường và cơ chế import

- Cố định seed bằng `seed_everything(seed)`.
- Đảm bảo `pack_padded_sequence` luôn nhận `lengths.cpu()` và `enforce_sorted=False`.

<a id="functions"></a>

## 06. Đặc tả hàm xử lý (`src/`)

| Module | Hàm / Lớp chính | Hợp đồng vào → ra |
|---|---|---|
| `src/vocab.py` | `Vocabulary.fit`, `encode_integer`, `encode_one_hot`, `pad_batch` | Xây từ điển trên `train`, mã hóa Integer/One-Hot và đệm `<PAD>=0` kèm `lengths`. |
| `src/models.py` | `build_rnn_model(spec, vocab_size, num_classes)` & `CharGRU` + `generate_text` | Nhận `(input_ids, lengths)` trả logits `[B, C]`; `CharGRU` sinh chuỗi theo `temperature`. |
| `src/trainer.py` | `train_sequence_model(model, loaders, spec, device, seed)` | Trả `TrainResult` gồm lịch sử loss/acc/f1 và `grad_norms_pre_clip`/`grad_norms_post_clip`. |
| `src/metrics.py` | `compute_classification_metrics(y_true, y_pred)` & `compute_perplexity(mean_loss)` | Trả Accuracy, Precision, Recall, F1, Confusion Matrix và Perplexity. |
| `src/experiments.py` | `run_rnn_comparison(...)` | Điều phối 5 cấu hình `RNN-00..RNN-04` trên `val`. |

<a id="html"></a>

## 07. Hình vẽ và bảng HTML (`src/figures.py`, `src/html_visualize/`)

- `plot_length_distribution`, `plot_grad_norms`, `plot_rnn_comparison`, `plot_confusion_matrix`.
- `html_visualize/tables.py` + `theme.css` (`.lab5-table`) với 4 trạng thái `PASS`, `SKIP`, `FAIL`, `UNVERIFIED` và escape an toàn.

<a id="notebook"></a>

## 08. Kịch bản từng cell của `notebook_lab5.ipynb`

| Pha | Cell | Thao tác | Bằng chứng cần hiện |
|---|---|---|---|
| P00–P01 | C01 | Kiểm tra Python, PyTorch, datasets, device | Bảng môi trường |
| P02 | C02 | Tải dữ liệu chuỗi, tách tập và xây `Vocabulary` trên `train` | Bảng số mẫu và kích thước từ điển |
| P03 | C03 | Minh họa Integer, One-Hot, `nn.Embedding` và Padding/Truncation | Bảng đối chiếu 3 dạng mã hóa + histogram độ dài |
| P04 | C04 | Khởi tạo 4 kiến trúc (`SimpleRNN`, `SimpleLSTM`, `SimpleGRU`, `BiLSTM`), kiểm tra bất biến `<PAD>` | Bảng số tham số & kiểm tra sai lệch `<PAD>` bằng `0` |
| P05 | C05 | Chạy 5 cấu hình (`RNN-00..RNN-04`) kèm đo chuẩn gradient L2 | Bảng so sánh 5 cấu hình + đồ thị chuẩn gradient |
| P06 | C06 | Đánh giá `SimpleRNN` và mô hình tốt nhất trên tập `test` | Bảng Test metrics + ma trận nhầm lẫn |
| P06 | C07 | Huấn luyện gọn `CharGRU` và sinh chuỗi ký tự ở 3 mức `temperature` | Perplexity + bảng mẫu văn bản sinh ra |
| P07 | C08 | Xuất PNG, CSV, checkpoint, chốt `manifest.json` | Danh mục đầu ra đã kiểm chứng |

<a id="outputs"></a>

## 09. Xuất tệp và quản lý đầu ra (`src/export.py`)

| Đích trong `src/lab/lab_5/output/<run_id>/` | Nội dung |
|---|---|
| `manifest.json` | Phiên bản gói, thiết bị, kích thước vocab, `max_len`, seed, danh mục đầu ra |
| `vocab.json` | Từ điển xây từ tập `train` |
| `rnn_comparison.csv` | So sánh 5 cấu hình `RNN-00..RNN-04` trên `val` |
| `grad_norms.csv` | Chuẩn gradient L2 theo bước (có vs không Gradient Clipping) |
| `test_metrics.csv` | Kết quả đánh giá trên tập `test` |
| `char_rnn_samples.csv` | Perplexity và văn bản sinh ra theo 3 mức `temperature` |
| `checkpoints/` | `best_simple_rnn.pt`, `best_selected_rnn.pt`, `char_gru.pt` |
| `figures/` | PNG phân bố độ dài, grad norms, so sánh 4 kiến trúc, ma trận nhầm lẫn |

<a id="tests"></a>

## 10. Kế hoạch kiểm thử 4 tầng

| Nhóm và tệp | Ca bắt buộc và giá trị kỳ vọng |
|---|---|
| `config/__tests__/test_config.py` | Override env var tuyệt đối, chặn đường dẫn tương đối, `PAD_ID == 0`, `UNK_ID == 1`. |
| `src/__tests__/test_vocab.py` | Từ chưa gặp ánh xạ về `UNK_ID = 1`; `encode_integer` cắt đúng `max_len`; chuỗi rỗng không trả `length == 0`; `encode_one_hot` có tổng mỗi hàng bằng `1.0`. |
| `src/__tests__/test_data.py` | `collate_padded_batch` đệm đúng `PAD_ID = 0` và trả `lengths` khớp độ dài thật. |
| `src/__tests__/test_models.py` | Cả 4 kiến trúc trả `[B, C]`; thêm 5 token `<PAD>` với cùng `lengths` cho logits giống hệt nhau (`atol=1e-6`); `SimpleGRU` ít tham số hơn `SimpleLSTM`; `CharGRU` sinh chuỗi đúng độ dài yêu cầu. |
| `src/__tests__/test_trainer.py` | Khi bật `grad_clip = 0.5`, mọi `grad_norm_post_clip <= 0.5 + 1e-5`; lưu/tải checkpoint khớp `< 1e-6`. |
| `src/__tests__/test_metrics.py` | Dự đoán hoàn hảo cho `Accuracy = F1 = 1.0`, `compute_perplexity(0.0) == 1.0`. |
| `src/__tests__/test_experiments.py` | Chạy đủ 5 khóa `RNN-00..RNN-04` trên tập chuỗi giả lập nhỏ. |
| `src/__tests__/test_export.py` | Chặn ghi vào `.data`/`src`, xác minh `manifest.json` và CSV/PNG. |
| `src/__tests__/test_visuals.py` | Trả `Figure` hợp lệ và escape HTML an toàn. |
| `notebook/__tests__/test_notebook.py` | `nbformat` v4, AST, `tokenize` xác nhận **0 comment / 0 docstring / 0 icon**, import qua `lab_5`. |
| `notebook/__tests__/test_run_notebook.py` | Chạy qua `NotebookClient` (`kernel_name="dl-lab5"`, `allow_errors=False`) ở chế độ smoke test trên `tmp_path`. |
| `__tests__/test_lab5_flow.py` | Tích hợp end-to-end trên dữ liệu chuỗi tổng hợp nhỏ, hai lần chạy khác `run_id`. |

```powershell
python -m pytest -o pythonpath=src/lab --import-mode=importlib --collect-only -q src/lab/lab_5/config/__tests__ src/lab/lab_5/src/__tests__ src/lab/lab_5/notebook/__tests__ src/lab/lab_5/__tests__
python -m pytest -o pythonpath=src/lab --import-mode=importlib -ra src/lab/lab_5/config/__tests__ src/lab/lab_5/src/__tests__ src/lab/lab_5/notebook/__tests__ src/lab/lab_5/__tests__
```

<a id="delivery"></a>

## 11. Thứ tự triển khai tuần tự

1. **IMP-00:** Tạo khung `src/lab/lab_5/`, `config/paths.py`, `config/settings.py`, `test_config.py`.
2. **IMP-01:** `src/vocab.py`, `test_vocab.py`.
3. **IMP-02:** `src/data.py`, `test_data.py`.
4. **IMP-03:** `src/models.py`, `test_models.py`.
5. **IMP-04:** `src/metrics.py`, `test_metrics.py`.
6. **IMP-05:** `src/trainer.py`, `test_trainer.py`.
7. **IMP-06:** `src/experiments.py`, `test_experiments.py`.
8. **IMP-07:** `src/figures.py`, `src/html_visualize/`, `test_visuals.py`, `src/export.py`, `test_export.py`.
9. **IMP-08:** `notebook_lab5.ipynb`, `test_notebook.py`, `test_run_notebook.py`, `test_lab5_flow.py`.
10. **IMP-09:** Chạy toàn bộ `pytest`, chạy sạch notebook trên dữ liệu thật và hoàn thiện README.

<a id="refs"></a>

## 12. Tài liệu chính thức để tra cứu

| Nội dung | Nguồn |
|---|---|
| Phạm vi & đề bài | Chương 6 (`Chapter 6 - RNNs (VI).pdf`, Slide 2–17) và `plan_overview_lab5.md` |
| PyTorch Recurrent Layers | [torch.nn.RNN](https://pytorch.org/docs/stable/generated/torch.nn.RNN.html) · [torch.nn.LSTM](https://pytorch.org/docs/stable/generated/torch.nn.LSTM.html) · [torch.nn.GRU](https://pytorch.org/docs/stable/generated/torch.nn.GRU.html) · [pack_padded_sequence](https://pytorch.org/docs/stable/generated/torch.nn.utils.rnn.pack_padded_sequence.html) |
| Kiểm thử | [pytest](https://docs.pytest.org/) · [nbclient](https://nbclient.readthedocs.io/en/latest/client.html) |
