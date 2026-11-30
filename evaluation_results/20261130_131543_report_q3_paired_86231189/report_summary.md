# Q3 — So sánh theo cặp trên cùng ngữ cảnh và từ đích

Đánh giá hai checkpoint có sẵn, không huấn luyện lại. Không ghi đè kết quả token-level cũ.

- Bắt đầu (UTC+7): 2026-11-30T13:15:43.589073+07:00.
- Thiết bị: NVIDIA GeForce RTX 3050 Laptop GPU; FP32, TF32 tắt; batch yêu cầu 32.
- Raw test: 2891 dòng sau làm sạch; 206478 từ lexical.
- Encode lại toàn bộ raw test và xác minh khớp chính xác cả Word/BPE IDs đã lưu.
- Accuracy: 204277 từ đủ ngữ cảnh; loại trước đánh giá 2201 từ không có ngữ cảnh chung hợp lệ.
- NLL: 192071 từ đã biết có căn chỉnh an toàn; mẫu số giống nhau cho hai mô hình.

## Ngữ cảnh và ranh giới

- Chỉ dùng văn bản quá khứ trong cùng dòng. Bỏ khoảng trắng ngay trước từ đích khỏi prefix, tính nó vào chuỗi target BPE.
- Chọn đầu suffix tại ranh giới regex token nằm sau cả mốc 96 regex token cuối và mốc 96 BPE token cuối của quá khứ. Encode lại suffix; nếu còn vượt 96 token ở bất kỳ bên nào thì bỏ thêm regex token bên trái.
- Cùng raw prefix cho hai checkpoint, tối đa 96 token mỗi tokenizer. Quy tắc không biết từ đích hay số mảnh đích. Dành 32 bước cố định; input không vượt 128 token, không trượt cửa sổ trong lúc hoàn thành từ.
- Word có thể mất thông tin trong prefix qua UNK; CSV ghi context_has_word_unk. Đây là so sánh hai pipeline hiện có, không bảo đảm hai biểu diễn chứa lượng thông tin bằng nhau.
- Căn chỉnh NLL đòi hỏi prefix BPE ổn định, không token cắt qua ranh giới prefix/target, decode target khớp đúng khoảng trắng + từ. Các mẫu không căn chỉnh được hoặc trên 32 mảnh chỉ bị loại khỏi NLL, vẫn giữ trong accuracy.

## NLL trên cùng tập từ đã biết

| Checkpoint | Số từ | Mean NLL/từ |
|---|---:|---:|
| transformer_word_c128 | 192071 | 4.405348 |
| transformer_subword_c128 | 192071 | 4.424079 |

Chênh lệch BPE − Word: 0.018732 NLL/từ; CI 95% [0.013336, 0.023679]. Giá trị dương nghiêng về Word.

Teacher-force chỉ các mảnh quá khứ của từ; chấm bằng causal mask. Đây là likelihood chuỗi token chuẩn, chưa lấy tổng trên mọi tokenization, chưa thêm xác suất kết thúc từ và không phải PPL toàn corpus.

## Accuracy sinh đúng cả từ

- Greedy từ prefix, không cung cấp đáp án cho hàm sinh. Không chặn PAD/UNK/EOS hay sửa logits.
- Bỏ khoảng trắng đầu continuation; ký tự đầu còn lại phải mở đầu một lexical-word. Giữ hoa/thường; dấu câu đứng trước từ được tính thất bại ở cả hai.
- Word: một token lexical nguyên vẹn đã xác nhận hết từ vì decoder luôn chèn khoảng trắng trước token tiếp theo.
- BPE: phải có dấu phân cách hoặc EOS xác nhận hết từ. Tiền tố như cat chưa được tính là cat nếu bước sau có thể thêm s. Dấu nháy ở cuối và UTF-8 chưa hoàn chỉnh phải chờ; không xác nhận trước giới hạn thì thất bại.
- PAD/UNK trước khi xác nhận hết từ, EOS rỗng, đầu ra không bắt đầu bằng từ và chạm 32 bước đều được giữ trong mẫu số như thất bại. OOV Word không được tính UNK là đúng.

| Nhóm | Checkpoint | Số từ | Đúng | Accuracy (%) | Thất bại sinh |
|---|---|---:|---:|---:|---:|
| known | transformer_word_c128 | 192071 | 46267 | 24.0885 | 47689 |
| oov | transformer_word_c128 | 12206 | 0 | 0.0000 | 6627 |
| all | transformer_word_c128 | 204277 | 46267 | 22.6491 | 54316 |
| known | transformer_subword_c128 | 192071 | 48065 | 25.0246 | 27087 |
| oov | transformer_subword_c128 | 12206 | 80 | 0.6554 | 2159 |
| all | transformer_subword_c128 | 204277 | 48145 | 23.5685 | 29246 |

Chênh lệch accuracy Word − BPE, đơn vị điểm phần trăm; CI 95% bootstrap theo dòng:
- known: -0.9361; CI [-1.0599, -0.8139].
- oov: -0.6554; CI [-0.8392, -0.4974].
- all: -0.9193; CI [-1.0354, -0.8063].

## Kết luận và phạm vi

- Trên các từ known được căn chỉnh, Word có mean NLL thấp hơn; chênh lệch BPE − Word là 0.018732 NLL/từ. Đây là likelihood chuỗi token chuẩn trên nhóm known, không phải toàn corpus.
- Nhóm known đo các từ trong từ điển Word; nhóm oov kiểm tra từ Word không biểu diễn được. Kết quả all chỉ áp dụng các vị trí có prefix hợp lệ theo giao thức này.
- Word train 10 epoch, BPE train 15 epoch; mỗi setting một checkpoint. CI phản ánh biến thiên theo dòng test, không phản ánh bất định do huấn luyện; không quy khác biệt hoàn toàn cho tokenizer.
- Ngữ cảnh đã đổi thành raw prefix dùng chung tối đa 96 token, nên không ghép trực tiếp với NLL/PPL của lượt 128 token riêng mỗi bên.
- UNK, coverage, độ dài và tốc độ đã lưu tại ../20261109_115651_report_4e4b99fd/q3_tokenization.csv vẫn là bằng chứng bổ sung. Thời gian các giai đoạn ở CSV không phải benchmark tốc độ sinh chuẩn hóa.
- Không báo BPB/BPC hay lấy exp(mean NLL) làm PPL toàn corpus. Accuracy là greedy exact match có xác nhận ranh giới; không phải khả năng sinh mọi biến thể đúng về nghĩa.

## Chạy lại

```powershell
python evaluate_q3_paired_words.py --mode quick
python evaluate_q3_paired_words.py --mode full --batch-size 32 --bootstrap 1000 --seed 42
```

Các file: q3_paired_known_nll.csv; q3_whole_word_accuracy.csv; q3_paired_words.csv (từng mẫu để kiểm toán); alignment_audit.json (coverage, hash, cấu hình, CI); report_summary.md.

## Diễn giải số liệu đã đo

Accuracy toàn bộ vị trí đủ điều kiện: Word 22.6491%, BPE 23.5685%. BPE đạt tỷ lệ cao hơn trong giao thức greedy, ngữ cảnh chung và giới hạn 32 bước này. Cần đọc CI theo dòng ở trên trước khi nhận xét độ ổn định.
Raw test có 12506 từ ngoài từ điển Word / 206478 từ lexical (6.0568%). Đây là mẫu số lexical, khác UNK/token trong bảng cũ.
Trong các prefix đã chấm có 160444 trường hợp Word chứa UNK; cùng raw prefix không có nghĩa hai mô hình giữ được cùng thông tin trong biểu diễn.

Bằng chứng tokenizer/tốc độ đã lưu (không chạy benchmark lại):

| Tokenizer | UNK/token (%) | Token/từ lexical | Từ hoàn chỉnh/128 token | Sinh (từ/s) |
|---|---:|---:|---:|---:|
| BPE | 0.0000 | 1.3097 | 98.9973 | 82.0443 |
| Word | 5.0412 | 1.2024 | 107.4021 | 99.9551 |

Các tốc độ cũ dùng prompt validation và sampling, không phải tốc độ greedy của phép đo mới. Word gọn hơn trên corpus đã đo; BPE không có UNK trong tập đã đo. Lựa chọn cuối cùng phụ thuộc ưu tiên dự đoán cả từ, từ hiếm hay chi phí; không suy ra tokenizer tốt hơn nói chung.
