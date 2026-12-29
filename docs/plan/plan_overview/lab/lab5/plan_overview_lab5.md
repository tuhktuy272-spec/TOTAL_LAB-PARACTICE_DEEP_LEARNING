# Lab 5 · Biểu diễn Chuỗi và Mạng nơ-ron hồi quy (Vanilla RNN, LSTM, GRU) bằng PyTorch

**DEEP_LEARNING · Plan Overview · V1.0 · 28/12/2026**

**Kết quả cần đạt** là một notebook chạy lại được từ đầu trên Windows và macOS, bao phủ đầy đủ nội dung **Chương 6 (Mạng nơ-ron hồi quy — RNNs)**: biểu diễn dữ liệu chuỗi (`Integer Encoding`, `One-Hot Encoding`, `nn.Embedding`, `Padding` và `Truncation`), tự xây dựng và so sánh **Vanilla RNN (`SimpleRNN`)**, **LSTM (`SimpleLSTM`)**, **GRU (`SimpleGRU`)** và **BiLSTM** bằng PyTorch kèm `clip_grad_norm_` trên bài toán phân loại chuỗi văn bản, cùng phần minh họa sinh chuỗi ký tự theo tinh thần `char-rnn`.

Tài liệu này mô tả quy trình, lệnh chuẩn bị môi trường, tham số thử nghiệm và điều kiện hoàn thành. Tổ chức module, hợp đồng hàm, kịch bản cell và kiểm thử 4 tầng nằm ở **Plan Detail**.

[5W1H](#scope) · [Môi trường](#setup) · [Biểu diễn chuỗi](#encoding) · [Kiến trúc RNN/LSTM/GRU](#models) · [So sánh 4 kiến trúc](#compare) · [Minh họa Char-RNN](#charrnn) · [Đánh giá Test](#eval) · [Nghiệm thu](#verify) · [Tra lỗi](#trouble) · [Tài liệu](#sources)

<a id="scope"></a>

## 01. Tổng quan theo 5W1H

| Câu hỏi | Trả lời cho Lab 5 |
|---|---|
| **What · Làm gì?** | Triển khai 3 kỹ thuật mã hóa chuỗi (Integer, One-Hot, Word Embeddings) và xử lý độ dài khác nhau (Padding & Truncation), cài đặt và so sánh `SimpleRNN`, `SimpleLSTM`, `SimpleGRU`, `BiLSTM` bằng PyTorch kèm Gradient Clipping, và minh họa sinh chuỗi ký tự (`char-rnn`). |
| **Why · Vì sao?** | Hiểu bản chất dữ liệu chuỗi có thứ tự, thấy rõ hạn chế tiêu biến/bùng nổ gradient của Vanilla RNN và cơ chế cổng nhớ giúp LSTM/GRU học phụ thuộc xa hiệu quả hơn. |
| **Who · Ai làm?** | Sinh viên xây dựng từ điển, đối chiếu 4 kiến trúc hồi quy và viết nhận xét. Người chấm chạy lại notebook và kiểm tra bộ test 4 tầng. |
| **Where · Ở đâu?** | Terminal (Windows PowerShell hoặc macOS/Linux) trong `.venv`; dữ liệu chuỗi lưu tại `.data/lab/lab5/`. |
| **When · Thứ tự nào?** | P00–P01 chuẩn bị môi trường, P02 tải dữ liệu & xây từ điển, P03 minh họa Integer/One-Hot/Embedding & Padding/Truncation, P04 cài đặt `SimpleRNN`/`SimpleLSTM`/`SimpleGRU`/`BiLSTM`, P05 so sánh 4 kiến trúc & Gradient Clipping, P06 đánh giá trên tập test + minh họa `char-rnn`, P07 xuất kết quả và nghiệm thu. |
| **How · Bằng cách nào?** | Dùng `torch` (`nn.Embedding`, `nn.RNN`, `nn.LSTM`, `nn.GRU`, `pack_padded_sequence`, `clip_grad_norm_`), `datasets`, `numpy`, `matplotlib`, `pytest` và `nbclient`. |

### Đối chiếu với đề bài (Thực hành · Chương 6)

| Nội dung Chương 6 | Giai đoạn | Bằng chứng cần có |
|---|---|---|
| Chuẩn bị môi trường PyTorch cho chuỗi | P00–P01 | Phiên bản `torch`, `datasets`, thiết bị CPU/CUDA, kernel `dl-lab5` và `pip check`. |
| 1. Mã hóa số: Integer, One-Hot, Word Embeddings | P03 | Bảng đối chiếu 3 dạng mã hóa trên câu mẫu (shape, độ thưa bộ nhớ) và đầu ra `nn.Embedding`. |
| 2. Xử lý chuỗi khác độ dài: Padding & Truncation | P03 | Biểu đồ độ dài chuỗi, minh họa đệm `<PAD>=0` kèm vector `lengths` thật cho `pack_padded_sequence`. |
| 3. Xây dựng `SimpleRNN`, `SimpleLSTM`, `SimpleGRU` bằng PyTorch | P04 | Bảng kiến trúc, shape trạng thái ẩn `h_t` (và `c_t` của LSTM) và tổng số tham số từng kiến trúc. |
| 4. So sánh Vanilla RNN, LSTM, GRU, BiLSTM & Gradient Clipping | P05 | Bảng so sánh 5 cấu hình (`val_acc`, `val_f1`, số tham số, thời gian/epoch) và đồ thị chuẩn gradient L2. |
| 5. Minh họa sinh chuỗi ký tự (`char-rnn`) | P06 | Loss/Perplexity của `CharGRU` và đoạn văn bản sinh ra theo 3 mức `temperature` (`0.5`, `1.0`, `1.5`). |

### Theo dõi một chuỗi từ đầu đến cuối

Văn bản thô được tách từ, ánh xạ sang ID nguyên theo từ điển xây trên tập `train` (`<PAD>=0`, `<UNK>=1`), cắt về `max_len=200` và đệm `<PAD>=0` theo từng batch cùng vector độ dài thật `lengths`. Tensor `[B, T]` đi qua `nn.Embedding(vocab_size, embed_dim, padding_idx=0)` rồi qua lớp hồi quy để xuất logits phân loại.

<a id="setup"></a>

## 02. P00–P01 · Từ Terminal đến notebook

```powershell
Set-Location -LiteralPath "TOTAL_LAB-PARACTICE_DEEP_LEARNING"
.\.venv\Scripts\Activate.ps1
python -m pip install torch datasets numpy matplotlib scikit-learn jupyterlab ipykernel pytest nbclient nbformat
python -m pip check
python -m ipykernel install --prefix "$env:VIRTUAL_ENV" --name dl-lab5 --display-name "Python 3 (DL Lab 5)"
python -c "import torch, datasets; print('PyTorch', torch.__version__, 'Datasets', datasets.__version__)"
```

**Đạt P00–P01** khi `pip check` sạch và kernel `dl-lab5` sẵn sàng.

<a id="encoding"></a>

## 03. P02–P03 · Dữ liệu chuỗi, Biểu diễn số và Padding/Truncation

1. Tải dữ liệu phân loại chuỗi văn bản (IMDB) vào `.data/lab/lab5/`, tách `train`/`val`/`test` cố định theo seed `42`.
2. Xây từ điển `Vocabulary` trên tập `train` (`max_size=10000`, `min_freq=2`, `<PAD>=0`, `<UNK>=1`).
3. Minh họa 3 dạng mã hóa trên 3 câu mẫu khác độ dài:
   - `Integer Encoding` (`[T]`).
   - `One-Hot Encoding` (`[T, vocab_size]`).
   - `nn.Embedding` (`[T, embed_dim]`, `padding_idx=0`).
4. Minh họa `Padding` & `Truncation` với `max_len=200` và lưu `lengths` thật để truyền vào `pack_padded_sequence`.

**Đạt P02–P03** khi có bảng so sánh 3 dạng mã hóa, histogram độ dài chuỗi và batch mẫu đã đệm.

<a id="models"></a>

## 04. P04 · Xây dựng `SimpleRNN`, `SimpleLSTM`, `SimpleGRU` và `BiLSTM`

| Kiến trúc | Thành phần cốt lõi | Ghi chú Chương 6 |
|---|---|---|
| `SimpleRNN` | `nn.RNN(..., batch_first=True)` / công thức $h_t = \tanh(W_{ih} x_t + W_{hh} h_{t-1} + b_h)$ | Mạng hồi quy cơ bản |
| `SimpleLSTM` | `nn.LSTM(..., batch_first=True)` trả `(h_n, c_n)` | 3 cổng (quên, vào, ra) + ô nhớ $c_t$ |
| `SimpleGRU` | `nn.GRU(..., batch_first=True)` trả `h_n` | 2 cổng (cập nhật, đặt lại), gọn nhẹ hơn LSTM |
| `BiLSTM` | `nn.LSTM(..., bidirectional=True, batch_first=True)` | Đọc ngữ cảnh hai chiều |

Kiểm tra trên batch mẫu rằng kết quả không thay đổi khi thêm token `<PAD>` vào cuối chuỗi (nhờ `pack_padded_sequence`).

**Đạt P04** khi cả 4 kiến trúc forward sạch, trả đúng `[B, num_classes]` và bất biến với `<PAD>`.

<a id="compare"></a>

## 05. P05 · So sánh 4 kiến trúc và Khảo sát Gradient Clipping

| Mã thử nghiệm | Kiến trúc | Cấu hình | Điều cần quan sát |
|---|---|---|---|
| `RNN-00` (Baseline) | `SimpleRNN` | `embed=64`, `hidden=128`, `clip=1.0` | Mốc nền Vanilla RNN |
| `RNN-01` | `SimpleLSTM` | `embed=64`, `hidden=128`, `clip=1.0` | Cải thiện nhờ ô nhớ dài hạn |
| `RNN-02` | `SimpleGRU` | `embed=64`, `hidden=128`, `clip=1.0` | So sánh độ chính xác, số tham số & tốc độ với LSTM |
| `RNN-03` | `BiLSTM` | `embed=64`, `hidden=128` (64×2), `clip=1.0` | Lợi ích của ngữ cảnh hai chiều |
| `RNN-04` (No Clip) | `SimpleRNN` | Tắt `clip_grad_norm_` (`clip=None`) | So sánh chuẩn gradient L2 & độ ổn định loss |

**Đạt P05** khi có bảng so sánh đầy đủ 5 cấu hình trên `val` và đồ thị chuẩn gradient L2 theo bước.

<a id="charrnn"></a>

## 06. P06 · Minh họa mô hình sinh chuỗi ký tự (`char-rnn`)

Huấn luyện gọn một mạng `CharGRU` trên đoạn văn bản mẫu cục bộ, tính `Perplexity = exp(loss)` và hiển thị chuỗi ký tự sinh ra ở 3 mức `temperature = (0.5, 1.0, 1.5)` để thấy sự khác biệt giữa sinh an toàn lặp lại và sinh sáng tạo.

**Đạt P06** khi có biểu đồ loss/perplexity của `CharGRU` và bảng mẫu sinh theo 3 mức `temperature`.

<a id="eval"></a>

## 07. Đánh giá trên tập Test

Đánh giá `SimpleRNN` baseline và kiến trúc tốt nhất trên tập `test`: `Accuracy`, `Precision`, `Recall`, `F1-Score`, ma trận nhầm lẫn và một số ví dụ dự đoán đúng/sai.

<a id="verify"></a>

## 08. P07 · Xuất kết quả và nghiệm thu

- Đầu ra lưu tại `src/lab/lab_5/output/<run_id>/` (không commit).
- [ ] Chạy **Restart Kernel and Run All Cells** không lỗi (`allow_errors=False`).
- [ ] Bao phủ đủ biểu diễn chuỗi, 4 kiến trúc hồi quy, Gradient Clipping và minh họa `char-rnn`.
- [ ] 0 comment, 0 docstring giải thích, 0 icon/emoji trong mã `.py`, test, `.css` và code cell notebook.
- [ ] Đủ 4 tầng kiểm thử `pytest` đạt xanh.

<a id="trouble"></a>

## 09. Tra lỗi theo hiện tượng

| Hiện tượng | Thao tác xử lý |
|---|---|
| Loss tăng vọt hoặc `NaN` với `SimpleRNN` | Bật `clip_grad_norm_(model.parameters(), max_norm=1.0)` sau `loss.backward()` và trước `optimizer.step()`. |
| Lỗi `lengths array must be on CPU` | Truyền `lengths.cpu()` kèm `enforce_sorted=False` vào `pack_padded_sequence`. |
| Sai chiều `(seq, batch, feat)` | Luôn đặt `batch_first=True` khi khởi tạo `nn.RNN`/`nn.LSTM`/`nn.GRU`. |
| Chuỗi rỗng có `length = 0` | Bảo đảm tối thiểu 1 token `<UNK>` trong `encode_integer`. |

<a id="sources"></a>

## 10. Tài liệu chính thức để tra cứu

| Nội dung | Nguồn |
|---|---|
| Tài liệu bài giảng | Chương 6 (`Chapter 6 - RNNs (VI).pdf`, Slide 2–17) — TS. Nguyễn Thị Khánh Tiên (UTH) |
| PyTorch Recurrent Layers | [nn.RNN](https://pytorch.org/docs/stable/generated/torch.nn.RNN.html) · [nn.LSTM](https://pytorch.org/docs/stable/generated/torch.nn.LSTM.html) · [nn.GRU](https://pytorch.org/docs/stable/generated/torch.nn.GRU.html) · [nn.Embedding](https://pytorch.org/docs/stable/generated/torch.nn.Embedding.html) |
| Tham khảo trong slide | [karpathy/char-rnn](https://github.com/karpathy/char-rnn) · [Word-Embedding-PyTorch](https://github.com/deependujha/Word-Embedding-PyTorch) |
| Kiểm thử | [pytest](https://docs.pytest.org/) · [nbclient](https://nbclient.readthedocs.io/en/latest/client.html) |
