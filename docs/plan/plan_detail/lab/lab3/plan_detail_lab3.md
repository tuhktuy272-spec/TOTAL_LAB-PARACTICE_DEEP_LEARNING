# Lab 3 · Kế hoạch triển khai chi tiết Hugging Face Transformers và Thuật toán Huấn luyện

**DEEP_LEARNING · Plan Detail · V1.1 · 29/12/2026**

**Mục tiêu.** Mở `src/lab/lab_3/notebook/notebook_lab3.ipynb`, chọn kernel `dl-lab3` và chạy từ đầu đến cuối để hoàn thành Bài 1 (phân tích cảm xúc với Hugging Face Hub + tokenization) và Bài 2 (fine-tune `distilbert-base-uncased` bằng `Trainer` kèm so sánh Optimizer, LR Scheduler và Gradient Clipping).

**Căn cứ.** Kế thừa P00–P07 của `plan_overview_lab3.md` V1.1 (Thực hành 3 · Chương 4) và đồng bộ 100% quy chuẩn kiến trúc/kiểm thử/tài liệu của Lab 1 và Lab 2. Đây là thiết kế đích; chỉ viết mã sau khi thống nhất kế hoạch.

[01. Phạm vi](#scope) · [02. Kiến trúc](#architecture) · [03. Danh mục tệp](#files) · [04. Cấu hình](#config) · [05. Môi trường & import](#setup) · [06. Hàm xử lý](#functions) · [07. Bảng HTML](#html) · [08. Notebook](#notebook) · [09. Đầu ra](#outputs) · [10. Kiểm thử](#tests) · [11. Thứ tự triển khai](#delivery) · [12. Tra cứu](#refs)

<a id="scope"></a>

## 01. Phạm vi và quyết định theo 5W1H

| Câu hỏi | Quyết định triển khai |
|---|---|
| **What · Làm gì?** | Xây dựng package `lab_3` cho cả suy luận cảm xúc Bài 1 và fine-tuning phân loại văn bản + so sánh 6 cấu hình huấn luyện Bài 2. |
| **Why · Vì sao chia như vậy?** | Tách riêng `inference.py`, `data.py`, `trainer.py`, `metrics.py`, `experiments.py` giúp toàn bộ unit test chạy nhanh và offline bằng `DistilBertConfig` nhỏ. |
| **Who · Ai sử dụng?** | Sinh viên thực hành và so sánh thuật toán tối ưu; người chấm kiểm chứng qua notebook và `pytest`. |
| **Where · Ở đâu?** | Mã nguồn tại `src/lab/lab_3/`, cache tại `.data/lab/lab3/`, đầu ra tại `src/lab/lab_3/output/<run_id>/`. |
| **When · Theo thứ tự nào?** | Triển khai tuần tự `IMP-00` → `IMP-09`. |
| **How · Gọi thế nào?** | Notebook import qua tiền tố `lab_3`, truyền cấu hình tường minh và hiển thị bằng Matplotlib + HTML. |

### Đường dẫn cần phân biệt

| Thành phần | Vị trí tính từ gốc repository | Quyền sử dụng trong Lab 3 |
|---|---|---|
| Cache dữ liệu & model | `.data/lab/lab3/` | Lưu cache Hugging Face cục bộ, không commit. |
| Mã nguồn Lab 3 | `src/lab/lab_3/` | Package tự chứa, import qua `lab_3`. |
| Notebook chính thức | `src/lab/lab_3/notebook/notebook_lab3.ipynb` | Một notebook duy nhất cho Lab 3. |
| Đầu ra chạy thử | `src/lab/lab_3/output/<run_id>/` | Tạo mới theo từng lần chạy, không commit. |

<a id="architecture"></a>

## 02. Kiến trúc và ranh giới công việc

### 2.1. Luồng dữ liệu của một lần chạy

```mermaid
flowchart TD
    A["config · Đường dẫn, dataset & cấu hình thử nghiệm"] --> B["inference · Bài 1: Tokenize & Sentiment Hub"]
    A --> C["data · Tải IMDB, tách train/val/test & tokenize"]
    C --> D["trainer · Fine-tune DistilBERT + Optimizer/Scheduler"]
    D --> E["experiments · So sánh 6 cấu hình huấn luyện"]
    E --> F["metrics · Đánh giá trên tập Test & ma trận nhầm lẫn"]
    B --> G["figures & html_visualize · Biểu đồ LR, loss, CM, bảng"]
    F --> G
    G --> H["export · Lưu manifest, CSV, PNG, checkpoints"]
```

### 2.2. Quyền phụ thuộc giữa các module

| Thành phần | Được phép import | Giới hạn trách nhiệm (bị cấm) |
|---|---|---|
| `notebook/` | `lab_3.config`, `lab_3.src.*`, `IPython.display` | Chỉ điều phối, hiển thị và nhận xét. Không định nghĩa lại vòng lặp hay metric. |
| `config/` | Chỉ thư viện chuẩn (`os`, `pathlib`, `dataclasses`) | Đọc `DL_LAB3_DATA_DIR`, `DL_LAB3_OUTPUT_ROOT` lúc gọi. Không import `torch` hay `transformers`. |
| `src/inference.py` | `torch`, `transformers` | Bài 1: tách từ và dự đoán cảm xúc 10 câu mẫu. Không huấn luyện hay ghi file. |
| `src/data.py` | `datasets`, `transformers`, `numpy` | Tải dữ liệu, tách `train`/`val`/`test`, thống kê độ dài token và tokenize. |
| `src/trainer.py` | `torch`, `transformers`, `src/metrics.py` | Tạo optimizer (`AdamW`/`Adam`/`SGD`) và scheduler (`linear`/`cosine`/`constant`), chạy `Trainer` có `EarlyStoppingCallback` và ghi log `lr`. |
| `src/metrics.py` | `numpy`, `sklearn.metrics` | Tính Accuracy, Precision, Recall, F1 và Confusion Matrix 2×2. |
| `src/experiments.py` | `src/data.py`, `src/trainer.py`, `src/metrics.py` | Điều phối 6 cấu hình thử nghiệm trên `val`. Không vẽ hay ghi file. |
| `src/figures.py`, `src/html_visualize/` | `matplotlib`, `numpy`, `html` | Trả `Figure` hoặc chuỗi HTML (`.lab3-table`), escape văn bản an toàn. |
| `src/export.py` | Thư viện chuẩn, `json`, `csv` | Tạo `output/<run_id>/`, chặn ghi vào `.data`/`src`, ghi và đọc kiểm chứng. |

**Quy tắc trình bày bắt buộc.** 0 comment, 0 docstring giải thích, 0 icon/emoji trong toàn bộ mã `.py`, test, `.css` và code cell notebook. Không import chéo giữa các lab.

<a id="files"></a>

## 03. Cây thư mục đích và trách nhiệm từng tệp

```text
src/lab/lab_3/
├── README.md
├── __init__.py
├── __tests__/
│   ├── .gitkeep
│   ├── README.md
│   └── test_lab3_flow.py
├── config/
│   ├── __init__.py
│   ├── paths.py
│   ├── settings.py
│   ├── README.md
│   └── __tests__/
│       ├── .gitkeep
│       ├── README.md
│       └── test_config.py
├── notebook/
│   ├── notebook_lab3.ipynb
│   ├── README.md
│   └── __tests__/
│       ├── .gitkeep
│       ├── README.md
│       ├── test_notebook.py
│       └── test_run_notebook.py
└── src/
    ├── __init__.py
    ├── inference.py
    ├── data.py
    ├── trainer.py
    ├── metrics.py
    ├── experiments.py
    ├── figures.py
    ├── export.py
    ├── README.md
    ├── html_visualize/
    │   ├── __init__.py
    │   ├── README.md
    │   ├── tables.py
    │   └── theme.css
    └── __tests__/
        ├── .gitkeep
        ├── README.md
        ├── test_inference.py
        ├── test_data.py
        ├── test_trainer.py
        ├── test_metrics.py
        ├── test_experiments.py
        ├── test_export.py
        └── test_visuals.py
```

<a id="config"></a>

## 04. Cấu hình (`config/paths.py`, `config/settings.py`)

### 4.1. `config/paths.py`

```python
import os
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parents[1]
ROOT = LAB_DIR.parents[2]
DATA_DIR = ROOT / ".data" / "lab" / "lab3"
NOTEBOOK_FILE = LAB_DIR / "notebook" / "notebook_lab3.ipynb"
DEFAULT_OUTPUT = LAB_DIR / "output"


def data_root():
    value = os.environ.get("DL_LAB3_DATA_DIR")
    if value is None:
        return DATA_DIR.resolve()
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        raise ValueError("DL_LAB3_DATA_DIR must be an absolute path")
    return candidate.resolve()


def output_root():
    value = os.environ.get("DL_LAB3_OUTPUT_ROOT")
    if value is None:
        return DEFAULT_OUTPUT.resolve()
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        raise ValueError("DL_LAB3_OUTPUT_ROOT must be an absolute path")
    return candidate.resolve()
```

### 4.2. `config/settings.py`

- `SENTIMENT_MODEL_ID = "distilbert-base-uncased-finetuned-sst-2-english"`.
- `BASE_MODEL_ID = "distilbert-base-uncased"`.
- `SAMPLE_SENTENCES`: tuple 10 câu kiểm thử Bài 1.
- `DataConfig(dataset_name="imdb", max_length=256, train_size=2000, val_size=500, test_size=500, seed=42)` (hỗ trợ chế độ `CPU_STRATIFIED` minh bạch khi chạy CPU và mở rộng full trên GPU hoặc `DL_LAB3_FULL_CPU=1`).
- `EXPERIMENT_SPECS`: tuple 6 cấu hình P05 (`EXP-FT-BASE`, `EXP-OPT-ADAM`, `EXP-OPT-SGD`, `EXP-SCH-COSINE`, `EXP-SCH-CONST`, `EXP-NO-CLIP`).

<a id="setup"></a>

## 05. Môi trường và cơ chế import

- Cố định seed bằng `transformers.set_seed(seed)` và `torch.manual_seed(seed)`.
- Hỗ trợ biến môi trường `DL_LAB3_SMOKE=1` (hoặc `DL_LAB3_OFFLINE_TEST=1`) trong test để dùng `DistilBertConfig` siêu nhỏ khởi tạo nội bộ không cần tải mạng.
- Không gọi `matplotlib.use("Agg")` trong `src/figures.py` để giữ inline PNG hoạt động trong JupyterLab; chỉ đặt `matplotlib.use("Agg")` trong các file test vẽ hình.
- Cô lập `IPYTHONDIR` và `JUPYTER_RUNTIME_DIR` vào `tmp_path` trong `test_run_notebook.py` để tránh lỗi quyền trên Windows sandbox.

<a id="functions"></a>

## 06. Đặc tả hàm xử lý (`src/`)

| Module | Hàm / Lớp chính | Hợp đồng vào → ra |
|---|---|---|
| `src/inference.py` | `inspect_tokenization(text, tokenizer)` & `predict_sentiments(sentences, model, tokenizer, device)` | Trả `tokens`/`input_ids`/`attention_mask` và danh sách `(text, pred_label, confidence)`. |
| `src/data.py` | `load_and_prepare_dataset(cfg, tokenizer, cache_dir)` | Trả `DatasetDict(train, val, test)` đã tokenize và thống kê độ dài token. |
| `src/trainer.py` | `build_optimizer_and_scheduler(model, spec, total_steps)` & `run_finetune(...)` | Tạo optimizer/scheduler theo cấu hình, chạy `Trainer`, trả lịch sử loss/metric, quỹ đạo `lr` và checkpoint tốt nhất. |
| `src/metrics.py` | `compute_binary_metrics(y_true, y_pred)` | Trả Accuracy, Precision, Recall, F1 và Confusion Matrix 2×2. |
| `src/experiments.py` | `run_experiments(...)` | Chạy 6 cấu hình trên `val` và trả bảng tổng hợp. |

<a id="html"></a>

## 07. Hình vẽ và bảng HTML (`src/figures.py`, `src/html_visualize/`)

- `plot_length_histogram`, `plot_lr_schedules`, `plot_training_curves`, `plot_confusion_matrix` (trả `Figure`, tiêu đề và nhãn trục bằng **tiếng Việt có dấu chuẩn**).
- `html_visualize/tables.py` + `theme.css` (`.lab3-table`) escape chuỗi văn bản bằng `html.escape(..., quote=True)` để tránh thẻ `<br />` làm vỡ bảng; hỗ trợ 4 badge trạng thái `PASS`, `SKIP`, `FAIL`, `UNVERIFIED`.

<a id="notebook"></a>

## 08. Kịch bản từng cell của `notebook_lab3.ipynb`

| Pha | Cell | Thao tác | Bằng chứng cần hiện |
|---|---|---|---|
| P00–P01 | C01 | Kiểm tra môi trường PyTorch & Hugging Face, device | Bảng môi trường |
| P02 | C02 | Bài 1: Tokenize và dự đoán cảm xúc 10 câu mẫu | Bảng tokens + bảng kết quả 10 câu |
| P03 | C03 | Bài 2: Tải IMDB, tách tập, thống kê độ dài & tokenize | Bảng số mẫu + histogram độ dài |
| P04 | C04 | Đánh giá trước fine-tune và chạy Fine-tune Baseline (`EXP-FT-BASE`) | Biểu đồ loss/F1 + checkpoint tốt nhất |
| P05 | C05 | Chạy 6 cấu hình Optimizer / Scheduler / Grad Clip trên `val` | Bảng so sánh 6 cấu hình + biểu đồ LR |
| P06 | C06 | Đánh giá trên tập `test` + ma trận nhầm lẫn + bảng câu đúng/sai | Bảng Test metrics, CM 2×2, ví dụ câu |
| P07 | C07 | Xuất PNG, CSV, checkpoint, chốt `manifest.json` | Danh mục đầu ra đã kiểm chứng |

<a id="outputs"></a>

## 09. Xuất tệp và quản lý đầu ra (`src/export.py`)

Vòng đời phiên chạy đồng bộ với Lab 1 và Lab 2: `C01` tạo `output/<UTC_microsecond>_<hex6>/` (chặn ghi vào `.data`/`src`), chụp SHA-256 nguồn và ghi `manifest.json` trạng thái `RUNNING`; `C07` xuất toàn bộ CSV/PNG/checkpoint, đối chiếu SHA-256 nguồn trước/sau rồi chốt nguyên tử sang `COMPLETED` bằng `os.replace`. Kiểm tra quy tắc Git bằng `git check-ignore -v src/lab/lab_3/output/probe.png`.

| Đích trong `src/lab/lab_3/output/<run_id>/` | Nội dung |
|---|---|
| `manifest.json` | `run_id`, `status`, `profile`, phiên bản gói, thiết bị, cấu hình dataset, seed, SHA-256 nguồn, danh mục đầu ra |
| `part1_sentiment_samples.csv` | Kết quả Bài 1 trên 10 câu mẫu |
| `experiments.csv` | So sánh 6 cấu hình huấn luyện trên `val` |
| `lr_trajectories.csv` | Giá trị `learning_rate` theo bước |
| `test_metrics.csv` | Kết quả trên tập `test` (Before FT vs Baseline vs Best) |
| `checkpoints/` | Trọng số mô hình tốt nhất (`save_pretrained`) |
| `figures/` | PNG histogram độ dài, quỹ đạo LR, learning curves, ma trận nhầm lẫn |

<a id="tests"></a>

## 10. Kế hoạch kiểm thử 4 tầng

| Nhóm và tệp | Ca bắt buộc và giá trị kỳ vọng |
|---|---|
| `config/__tests__/test_config.py` | Override env var tuyệt đối, chặn đường dẫn tương đối, đủ 6 cấu hình. |
| `src/__tests__/test_inference.py` | `inspect_tokenization` và `predict_sentiments` trên mô hình nhỏ cục bộ trả xác suất trong `[0, 1]`. |
| `src/__tests__/test_data.py` | Kiểm tra tách tập không trùng chỉ số và `max_length` được cắt đúng. |
| `src/__tests__/test_trainer.py` | Kiểm tra `build_optimizer_and_scheduler` cho `AdamW`, `Adam`, `SGD` và `linear`/`cosine`/`constant`. |
| `src/__tests__/test_metrics.py` | Dự đoán hoàn hảo cho `Accuracy = F1 = 1.0`, ma trận nhầm lẫn đúng chiều `2×2`. |
| `src/__tests__/test_experiments.py` | Chạy thử nghiệm offline 1 epoch trên tập nhỏ tổng hợp. |
| `src/__tests__/test_export.py` | Chặn ghi vào `.data`/`src`, xác minh `manifest.json` và CSV/PNG. |
| `src/__tests__/test_visuals.py` | Escape an toàn chuỗi chứa `<br />` và `<script>`. |
| `notebook/__tests__/test_notebook.py` | `nbformat` v4, AST, `tokenize` xác nhận **0 comment / 0 docstring / 0 icon**, import qua `lab_3`. |
| `notebook/__tests__/test_run_notebook.py` | Chạy qua `NotebookClient` (`kernel_name="dl-lab3"`, `allow_errors=False`) ở chế độ offline smoke test trên `tmp_path`. |
| `__tests__/test_lab3_flow.py` | Tích hợp end-to-end trên dữ liệu văn bản tổng hợp nhỏ, hai lần chạy khác `run_id`. |

```powershell
python -m pytest -o pythonpath=src/lab --import-mode=importlib --collect-only -q src/lab/lab_3/config/__tests__ src/lab/lab_3/src/__tests__ src/lab/lab_3/notebook/__tests__ src/lab/lab_3/__tests__
python -m pytest -o pythonpath=src/lab --import-mode=importlib -ra src/lab/lab_3/config/__tests__ src/lab/lab_3/src/__tests__ src/lab/lab_3/notebook/__tests__ src/lab/lab_3/__tests__
```

<a id="delivery"></a>

## 11. Thứ tự triển khai tuần tự

1. **IMP-00:** `config/paths.py`, `config/settings.py`, `test_config.py`.
2. **IMP-01:** `src/inference.py`, `test_inference.py`.
3. **IMP-02:** `src/data.py`, `test_data.py`.
4. **IMP-03:** `src/metrics.py`, `test_metrics.py`.
5. **IMP-04:** `src/trainer.py`, `test_trainer.py`.
6. **IMP-05:** `src/experiments.py`, `test_experiments.py`.
7. **IMP-06:** `src/figures.py`, `src/html_visualize/`, `test_visuals.py`.
8. **IMP-07:** `src/export.py`, `test_export.py`.
9. **IMP-08:** `notebook_lab3.ipynb`, `test_notebook.py`, `test_run_notebook.py`, `test_lab3_flow.py`.
10. **IMP-09:** Chạy toàn bộ `pytest` 4 tầng, chạy sạch notebook trên dữ liệu thật (bảng HTML tiếng Việt có dấu 100%), hoàn thiện `docs/description&report/architecture/adr/lab/lab3/architecture_lab3.md` (11 mục chuẩn HTML + badges), `docs/description&report/audit/lab/lab3/code_base_audit.md`, `docs/description&report/report/lab/lab3/lab3_report.html`, đủ 9 `README.md` trong `src/lab/lab_3/` và 6 nhật ký trong `docs/save_log_agents/lab/lab3/`.

<a id="refs"></a>

## 12. Tài liệu chính thức để tra cứu

| Nội dung | Nguồn |
|---|---|
| Phạm vi & đề bài | Chương 4 (`Chapter 4 - TINH CHINH MO HINH VA THUAT TOAN HUAN LUYEN (VI).pdf`, Slide 7–25) và `plan_overview_lab3.md` |
| Hugging Face | [Transformers Docs](https://huggingface.co/docs/transformers/index) · [Datasets Docs](https://huggingface.co/docs/datasets/index) · [Evaluate Docs](https://huggingface.co/docs/evaluate/index) |
| Kiểm thử | [pytest](https://docs.pytest.org/) · [nbclient](https://nbclient.readthedocs.io/en/latest/client.html) |
