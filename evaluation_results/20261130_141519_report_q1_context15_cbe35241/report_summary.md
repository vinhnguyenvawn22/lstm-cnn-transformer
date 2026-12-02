# Q1 — Bổ sung đánh giá cùng context 15

Dùng nguyên ba checkpoint Word64 đã huấn luyện; không sửa kiến trúc, dilation hoặc trọng số. Giữ nguyên bảng context 64 cũ và chấm mới cả ba mô hình với 15 token cuối.

## Phương pháp

- Thời gian bắt đầu (UTC+7): 2026-11-30T14:15:19.362439+07:00.
- Thiết bị: NVIDIA GeForce RTX 3050 Laptop GPU; FP32, TF32 tắt, không autocast.
- Seed 42; CPU threads 4; batch yêu cầu 32, batch thực dùng ghi trong CSV.
- Mọi vị trí t từ 128 đến hết chuỗi Word test, giống tập vị trí Q1 cũ. Chấm 251,038 target không PAD cho mỗi checkpoint.
- Input tokens[t-15:t], target tokens[t]; chỉ chấm vị trí cuối. Không đếm trùng target, không dùng target trong input.
- Loại target PAD; giữ EOS/UNK. Dùng logits gốc, không chặn special token, không lấy mẫu khi tính accuracy.
- Test Loss = tổng NLL / tổng target hợp lệ; PPL = exp(Test Loss). Accuracy xuất theo %. Không lấy trung bình PPL theo batch.
- Tái sử dụng Evaluation, target_positions và score. Chỉ chiếu lớp đầu ra ở vị trí cuối; đã kiểm tra logits và metric khớp forward gốc với batch không chia hết.
- CNN: kernel 3, dilation (1,2,4), receptive field = 1 + (3−1)×(1+2+4) = 15.

## Q1 context 64 đã lưu — giữ nguyên số liệu

Nguồn: `../20261109_115651_report_4e4b99fd/q1_architecture.csv`; SHA256 `6ee19620aae797cc5b4b70f151d3905ba46356b83b48c0450aa114c563effcd5`.

| Mô hình | Số target | NLL | PPL | Top-1 (%) | Top-5 (%) |
|---|---:|---:|---:|---:|---:|
| CNN word64 | 251038 | 4.812655 | 123.057900 | 24.4071 | 44.0706 |
| LSTM word64 | 251038 | 3.800524 | 44.724607 | 32.5624 | 54.9144 |
| Transformer word64 | 251038 | 3.745459 | 42.328432 | 32.3656 | 55.6083 |

CNN nhận 64 token nhưng dự đoán cuối chỉ phụ thuộc tối đa 15 token cuối theo kiến trúc. Bảng cũ hợp lệ cho ba checkpoint này, nhưng chưa thể quy toàn bộ khoảng cách cho bản thân convolution.

## Context 15 — đánh giá mới trên toàn bộ test

| Mô hình | Số target | Test Loss (NLL) | Test PPL | Top-1 (%) | Top-5 (%) |
|---|---:|---:|---:|---:|---:|
| CNN word64 | 251038 | 4.812655 | 123.057900 | 24.4071 | 44.0706 |
| LSTM word64 | 251038 | 3.923038 | 50.553773 | 31.6888 | 53.8831 |
| Transformer word64 | 251038 | 3.888288 | 48.827218 | 31.4574 | 54.2643 |

## Nhận xét có điều kiện

- CNN context 15 được chấm thực sự, không sao chép từ context 64. NLL khớp bảng cũ trong tolerance 1e-6; Top-1/Top-5 khớp trong 1e-10 điểm phần trăm, phù hợp receptive field 15.
- Ở context 15, Transformer word64 có NLL/PPL thấp nhất trong ba checkpoint; LSTM word64 có Top-1 cao nhất. Đây là mô tả các checkpoint hiện có.
- Bảng 15 token là ablation lúc suy luận trên checkpoint đã train với cửa sổ 64; không phải thí nghiệm kiểm soát toàn bộ quá trình huấn luyện. Batch/epoch train khác nhau, chỉ một checkpoint mỗi setting.
- Transformer đặt lại positional encoding từ 0 ở mỗi cửa sổ theo code hiện tại; đổi context còn thay đổi vị trí tuyệt đối. LSTM reset trạng thái cho mỗi cửa sổ. Không quy toàn bộ chênh lệch cho lượng lịch sử hoặc kiến trúc.
- Với trọng tâm recurrent so với self-attention, đọc LSTM/Transformer ở context 64 cũ cùng bảng 15 mới. CNN là baseline ngữ cảnh cục bộ của cấu hình hiện tại; không suy rộng receptive field 15 cho mọi CNN.
- Không chạy lại context 64, không sweep context và không benchmark trong lượt này. Các số tốc độ/bộ nhớ ở báo cáo cũ giữ nguyên phạm vi đo cũ.

## Tái lập

Python 3.11.5; PyTorch 2.11.0+cu126; NumPy 1.26.4; pandas 2.2.3.

Word test SHA256: `f3007cf631321b0fb258257376c715940cc5234f6e50f875730f27ed7bd5c2f9`.
Word vocabulary SHA256: `24cada034e1325da8526db42c7df824d90a83e9d5b17ded427c2d089f23a631e`.
Evaluator SHA256: `531101017fa442094de74bbca0b3908c2f24c1aa27db7682a98e23506b4d44e5`.
Projection/validation helper SHA256: `3f23db6ced08003a1c70a22df3e780eb2fd668790f07ca750fa7d447a9556ffe`.
Script SHA256: `af026d6bd81d2766cfe11420f0aa26ffe79a37bd4508f330b6e067c980d1bfb8`.

Checkpoint và source model SHA256 ghi ở từng dòng CSV. Tất cả checkpoint được kiểm tra hash trước/sau lượt chấm.

```powershell
python evaluate_q1_context15.py --mode quick
python evaluate_q1_context15.py --mode full --device auto --batch-size 32 --seed 42
```
