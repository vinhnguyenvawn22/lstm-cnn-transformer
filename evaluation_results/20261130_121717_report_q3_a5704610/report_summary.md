# Q3 — Đánh giá bổ sung hai checkpoint Word/BPE

Đánh giá chính thức trên checkpoint đã huấn luyện; không huấn luyện lại.

- Thời gian bắt đầu (UTC+7): 2026-11-30T12:17:17.311698+07:00
- Thiết bị: NVIDIA GeForce RTX 3050 Laptop GPU; precision: FP32, TF32 tắt, không autocast.
- Context: 128; seed: 42; CPU threads: 4.
- Chấm mọi vị trí từ 128 đến hết chuỗi test của từng tokenizer, không lấy mẫu, không lặp target.
- Input là tokens[t-128:t], target là tokens[t]. Vị trí bắt đầu lại từ 0 ở mỗi cửa sổ; cho phép qua EOS.
- Loại target PAD; giữ EOS và UNK. Top-1/Top-5 dùng logits gốc, không chặn hay lấy mẫu token.
- Loss = tổng NLL / số target hợp lệ; PPL = exp(Loss); accuracy xuất theo %.
- Tính toàn bộ hidden states như forward gốc, chỉ chiếu từ vựng ở vị trí cuối. Đã đối chiếu logits/metrics với forward gốc.
- Hai tokenizer có chuỗi và số target riêng; không dùng chung chỉ số vị trí token.
- Tổng thời gian đánh giá và kiểm tra: 142.75 giây.

| Checkpoint | Tokenizer | Số token test | Số target hợp lệ | Test Loss (NLL) | Test PPL | Top-1 (%) | Top-5 (%) | Batch |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| word_c128 | Word | 251166 | 251038 | 3.696270 | 40.296704 | 32.7373 | 56.1955 | 32 |
| subword_c128 | BPE | 273307 | 273179 | 3.979714 | 53.501709 | 31.4808 | 52.7310 | 32 |

## Kiểm tra và tái lập

Đã kiểm tra vocabulary/config, special IDs, strict checkpoint loading, ID test trong vocabulary, target không trùng, số target không PAD, PPL = exp(Loss) và Top-5 ≥ Top-1. Lượt full kiểm tra lại forward gốc trên tối đa 7 vị trí trải đều ở mỗi chuỗi trước khi chấm toàn bộ.

CSV giữ đầy đủ độ chính xác, số target EOS/UNK/PAD, batch thực dùng, hash checkpoint, test data, tokenizer/config và mã nguồn. Hai file test đã xử lý được dùng trực tiếp; không tải dữ liệu mới.

Python 3.11.5; PyTorch 2.11.0+cu126; NumPy 1.26.4; pandas 2.2.3; tokenizers 0.13.3.

```powershell
python evaluate_q3_checkpoints.py --mode full --device auto --batch-size 32 --seed 42 --threads 4
```

## Cách diễn giải và giới hạn

- Đây là NLL/PPL chấm cuối cửa sổ như Q2, khác cách chấm block tạo test_loss/test_ppl trong summary train cũ; không trộn hai cách tính.
- Word và BPE có đơn vị token, số target và lượng văn bản trong 128 token khác nhau. Không dùng riêng token-level Loss/PPL/Accuracy để kết luận tokenizer nào tốt hơn.
- Word có UNK làm mất thông tin; một dự đoán UNK đúng không có nghĩa là đoán đúng từ gốc. BPE dự đoán token có thể chỉ là một phần từ. Chưa đo whole-word accuracy hoặc BPB/BPC.
- Hai checkpoint có ngân sách huấn luyện khác nhau (Word 10 epoch, BPE 15 epoch theo summary); mỗi cấu hình chỉ có một checkpoint.
- Đọc cùng UNK, coverage, tốc độ và ví dụ sinh trong bộ Q3 cũ tại `../20261109_115651_report_4e4b99fd/q3_tokenization.csv`. Những số liệu Q3 cũ không được tính lại trong lượt này.
