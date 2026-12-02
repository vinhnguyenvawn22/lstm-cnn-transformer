# Đánh giá và xuất kết quả báo cáo

Mở `evaluation.ipynb`, chạy từ trên xuống. Hàm hỗ trợ nằm trong `src/evaluation.py`.

1. Chạy `MODE='quick'` trước: 256 target chung cho Q1/Q2, 64 dòng test, 2 prompt validation. Chỉ hiển thị bảng/hình; **không lưu file**.
2. Đổi `MODE='full'`, Restart Kernel và Run All để chạy chính thức. Mặc định chấm mọi target test từ vị trí 128, toàn bộ raw test và 5 prompt được chọn trước bằng seed.
3. Nếu toàn bộ quá lâu, đặt `OFFICIAL_TARGET_LIMIT=10000` hoặc một số phù hợp. Báo cáo tự ghi số mẫu, seed và cách chọn; đây là đánh giá trên mẫu, không được gọi là toàn test.
4. Xem ước lượng một phép word128 ở cell pilot trước khi chạy tiếp. Tổng thời gian còn gồm các model khác, ablation, xác minh raw và sinh văn bản.
5. Mở `report_summary.md` trong thư mục mới được in ở cuối notebook. Dùng bảng CSV và hình PNG để đưa vào báo cáo.

GPU ít VRAM: giảm `EVAL_BATCH_SIZE` và `BENCH_BATCH_SIZE`, giữ benchmark batch giống nhau cho mọi model. CPU chạy được; GPU memory trả N/A. Có thanh tiến trình. Các cờ `RUN_*` cho phép tắt từng phần, phần thiếu được ghi rõ trong báo cáo. Sau khi thay đổi cấu hình, chạy lại từ đầu để tránh trộn số liệu.

## Bộ kết quả tối thiểu

Mỗi lượt chính thức tạo `evaluation_results/<giờ Việt Nam>_report_<uuid>/` với tối đa **10 file**:

| File | Nội dung dùng trong báo cáo |
|---|---|
| `experiment_config.csv` | Cấu hình, số tham số, batch/epoch train, đường dẫn và hash checkpoint |
| `q1_architecture.csv` | NLL/PPL, accuracy, throughput, latency và memory của 3 kiến trúc |
| `q2_context.csv` | Transformer word32/64/128 trên cùng target |
| `q2_context_ablation.csv` | Cùng word128 với context 8/16/32/64/128 |
| `q3_tokenization.csv` | UNK, độ dài biểu diễn, coverage và tốc độ sinh theo từ/byte |
| `generation_examples.csv` | 5 prompt chọn trước và các continuation theo ngân sách token/từ |
| `figures/q1_architecture.png` | Chất lượng và chi phí kiến trúc |
| `figures/q2_context.png` | Ba checkpoint theo context |
| `figures/q2_context_ablation.png` | Ảnh hưởng của lịch sử trên cùng checkpoint |
| `report_summary.md` | Các bảng, nhận xét từ số liệu thật, cấu hình tái lập và giới hạn |

CSV giữ độ chính xác số, tiêu đề có đơn vị; notebook hiển thị làm tròn, accuracy theo %, tham số theo triệu. Chỉ các chỉ số chất lượng so sánh được mới đánh dấu tốt nhất. Giá trị không đo được là N/A. Không lưu logits, prediction từng target, mảng sample, JSON metadata hoặc bản notebook đã thực thi. Các kết quả cũ được giữ nguyên.

## Dữ liệu và cách diễn giải

Q1/Q2 dùng test word đã lưu. Raw test/validation cho Q3 và prompt lấy từ `data/raw/test.jsonl`, `validation.jsonl` (mỗi dòng JSON có `text`, đúng thứ tự gốc), rồi cache `Salesforce/wikitext`, config `wikitext-103-raw-v1`. Bật `ALLOW_DOWNLOAD=True` nếu thiếu cache và muốn lấy lại dữ liệu. Notebook encode lại toàn bộ từng split để so khớp word/BPE IDs trước khi đánh giá. Thiếu split nào thì báo phần bị bỏ qua; sai IDs thì dừng. Không khôi phục raw từ IDs chứa UNK.

Từ dùng cho Q3/sinh văn bản là regex lexical `\w+(?:['’]\w+)*`, gồm chữ/số/underscore, không gồm dấu câu. UNK rate loại EOS. Coverage là từ hoàn chỉnh trong cửa sổ đủ 128 token, không chồng lấp trong từng dòng. Word tokenizer tính dấu câu là token nên token/từ không phải 1 theo định nghĩa này.

Generation speed Q3: warm-up, lặp cùng seed, lấy median thời gian mỗi prompt; cộng từ/byte chia tổng median thời gian. Loop gồm model, sampling, append và decode; loại encode/H2D prompt. Bảng có tốc độ chỉ forward và thời gian encode/decode riêng. Word decode chèn khoảng trắng nên byte/s đo văn bản được hiển thị, không phải byte gốc. Có thể sinh dư để xác nhận ranh giới từ; timing gồm phần sinh dư. Dừng sớm/cap được ghi rõ.

PPL mới chấm cuối cửa sổ nên có thể khác PPL block cũ. Không so trực tiếp token PPL/accuracy word với BPE. CNN receptive field 15; LSTM reset trạng thái; benchmark không cache. Batch/epoch/máy train khác nhau, chỉ một checkpoint mỗi setting, nên không kết luận nhân quả hoặc ý nghĩa thống kê từ chênh lệch nhỏ. Whole-word prediction accuracy được bổ sung bằng script so sánh theo cặp ở cuối tài liệu; không tính BPB/BPC trên word làm mất thông tin.

## Kiểm tra code

`python verify_evaluation.py` kiểm tra công thức, PAD/UNK/EOS, batch không đều, input/target, target không trùng và ranh giới từ khi sinh; sau đó chạy toàn notebook trên 8 target và 1 prompt với cả sáu checkpoint. Kiểm tra raw IDs, bảng/hình và đúng danh sách file xuất trong thư mục tạm được dọn tự động. Không lưu notebook kiểm thử hoặc tạo thư mục báo cáo chạy thử. Cần `nbformat` và `nbclient` cho script kiểm tra.

## Q1: bổ sung bảng cùng context 15

Giữ nguyên `evaluation_results/20261109_115651_report_4e4b99fd/q1_architecture.csv` của context 64. CNN nhận input 64 token nhưng kiến trúc kernel 3, dilations `(1,2,4)` chỉ có receptive field `1 + 2×(1+2+4) = 15`; dự đoán cuối chỉ phụ thuộc tối đa 15 token cuối. Bảng cũ vẫn hợp lệ cho các checkpoint hiện có, nhưng chưa thể quy toàn bộ khoảng cách cho bản thân convolution.

`evaluate_q1_context15.py` chấm mới CNN/LSTM/Transformer Word64 với cùng 15 token cuối, không huấn luyện lại và không thay kiến trúc/trọng số:

```powershell
python evaluate_q1_context15.py --mode quick
python evaluate_q1_context15.py --mode full
```

Script dùng đúng Word test/tokenizer, cùng vị trí đích từ 128 đến hết chuỗi như Q1 cũ; input `tokens[t-15:t]`, target `tokens[t]`. Chỉ chấm vị trí cuối, loại target PAD, giữ EOS/UNK, dùng logits gốc. Loss là tổng NLL chia số target hợp lệ, PPL = exp(Loss); Top-1/Top-5 xuất theo %. Mặc định batch 32, ưu tiên CUDA, FP32 và tắt TF32. Nếu thiếu bộ nhớ CUDA thì giảm batch và chấm lại checkpoint từ đầu. `--device cpu` và `--batch-size` cho phép chọn cấu hình khác.

Quick chỉ kiểm tra mẫu và không lưu file. Full chấm thật cả ba checkpoint, tạo thư mục mới `evaluation_results/<thời gian>_report_q1_context15_<id>/` gồm đúng `q1_context15.csv` và `report_summary.md`. Báo cáo trình bày nguyên số liệu context 64 cũ và bảng context 15 mới; CNN context 15 không được điền bằng cách sao chép số cũ. Hash baseline và checkpoint được kiểm tra không đổi; hash mã nguồn, test/tokenizer và cấu hình tái lập được ghi trong báo cáo/CSV. Có thể chọn thư mục mới bằng `--output-dir`.

Đây là ablation lúc suy luận trên các checkpoint đã train với cửa sổ 64, chưa phải thí nghiệm kiểm soát toàn bộ quá trình huấn luyện. Transformer đặt lại vị trí từ 0 theo code hiện tại, LSTM reset trạng thái mỗi cửa sổ; batch/epoch train khác nhau. Lượt này không chạy lại context 64, không sweep context và không benchmark.

## Bổ sung Q3: chất lượng hai checkpoint Word/BPE

`evaluate_q3_checkpoints.py` chỉ đánh giá `transformer/word_c128` và `transformer/subword_c128`, không huấn luyện lại. Script tái sử dụng `Evaluation`, `target_positions` và `score` trong `src/evaluation.py`; dùng đúng tokenizer và test IDs đã lưu của mỗi checkpoint.

```powershell
# Kiểm tra nhanh, không lưu kết quả mẫu:
python evaluate_q3_checkpoints.py --mode quick
# Đánh giá mọi vị trí test đủ 128 token lịch sử:
python evaluate_q3_checkpoints.py --mode full
# Chọn CPU hoặc giảm batch nếu cần:
python evaluate_q3_checkpoints.py --mode full --device cpu --batch-size 8
```

Mặc định ưu tiên CUDA, batch 32, FP32 và tắt TF32. Khi CUDA hết bộ nhớ, script giảm một nửa batch và chấm lại checkpoint từ đầu; CSV ghi batch thực dùng. Mỗi tokenizer có tập vị trí riêng. Target PAD bị loại, EOS/UNK được giữ. Lớp đầu ra chỉ chiếu hidden state cuối để giảm chi phí; script kiểm tra logits và metric tương đương forward gốc trước mỗi checkpoint, gồm batch không chia hết.

Lượt full tạo thư mục mới `evaluation_results/<thời gian>_report_q3_<id>/` chứa đúng hai file: `q3_checkpoint_metrics.csv` và `report_summary.md`. Có thể chỉ định `--output-dir` là một thư mục chưa tồn tại. Không ghi đè báo cáo cũ. CSV có Test Loss (NLL), PPL, Top-1/Top-5 (%), số target, thiết bị, precision, batch và hash checkpoint/dữ liệu/tokenizer/mã nguồn.

Cách chấm cuối cửa sổ giống Q2 và khác PPL block trong summary train cũ. Các chỉ số token-level của Word và BPE có đơn vị khác nhau, không đủ để xếp hạng trực tiếp hai tokenizer. Đọc cùng UNK, coverage và tốc độ trong `q3_tokenization.csv` cũ. Lượt token-level này không đo whole-word accuracy hoặc BPB/BPC; whole-word accuracy dùng script theo cặp bên dưới.

## Q3: so sánh theo cặp trên cùng ngữ cảnh và từ đích

`evaluate_q3_paired_words.py` bổ sung hai phép đo cho hai checkpoint Transformer Word128/BPE128, không huấn luyện lại:

- **Mean NLL/từ đã biết:** Word chấm token từ; BPE cộng NLL các mảnh chuẩn của đúng từ đó bằng teacher forcing. Cùng tập từ known được căn chỉnh an toàn, không tính target UNK là đúng từ gốc.
- **Accuracy sinh đúng cả từ:** greedy độc lập từ prefix, không cung cấp đáp án cho hàm sinh. Báo known, OOV và all; trường hợp sinh thất bại vẫn nằm trong mẫu số.

```powershell
python -m pytest test_q3_paired_words.py -q
python evaluate_q3_paired_words.py --mode quick
python evaluate_q3_paired_words.py --mode full
```

Script lấy raw test từ cache hoặc `data/raw/test.jsonl` và xác minh toàn bộ Word/BPE IDs. Nếu thiếu raw, có thể cho phép tải bằng `--allow-download`; nếu IDs không khớp thì dừng. Lượt quick chỉ lấy mẫu để kiểm tra và không xuất báo cáo. Lượt full dùng mọi từ lexical có prefix chung hợp lệ; không chấm từ đầu dòng nếu không có input quá khứ.

**Ngữ cảnh chung:** chỉ đọc văn bản trước từ đích trong cùng dòng; bỏ khoảng trắng ngay trước từ khỏi prefix. Chọn suffix bắt đầu tại ranh giới regex token sau cả mốc 96 regex token cuối và mốc 96 BPE token cuối của quá khứ; encode lại và thu ngắn bên trái nếu cần. Hai input đều biểu diễn cùng raw suffix và dài tối đa 96 token. Dành 32 bước cố định cho target/greedy và xác nhận hết từ; input không vượt 128 token. Việc chọn prefix không biết nội dung hay độ dài đáp án. Không rolling context trong lúc hoàn thành từ.

**Căn chỉnh NLL:** prefix BPE phải giữ nguyên khi thêm khoảng trắng + từ; token target không đi qua ranh giới prefix/target và decode phải khớp chính xác. Từ trên 32 mảnh hoặc căn chỉnh không an toàn chỉ bị loại khỏi NLL, vẫn được đánh giá greedy. NLL là likelihood chuỗi token chuẩn, chưa cộng mọi cách token hóa hay xác suất kết thúc từ; không chuyển thành PPL toàn corpus.

**Greedy và kết thúc từ:** bỏ khoảng trắng đầu, giữ hoa/thường, yêu cầu continuation bắt đầu bằng lexical-word. Dấu câu đứng trước từ là thất bại. Word token lexical có ranh giới chắc chắn vì decoder chèn khoảng trắng giữa các token. BPE phải sinh dấu phân cách hoặc EOS; tiền tố chưa đủ, dấu nháy cuối và UTF-8 chưa hoàn chỉnh phải chờ. PAD/UNK trước khi hoàn thành từ, EOS rỗng hoặc hết 32 bước đều là thất bại. Không chặn special token, không teacher-force accuracy. OOV Word dự đoán UNK là sai.

Lượt full tạo thư mục mới `evaluation_results/<thời gian>_report_q3_paired_<id>/` gồm CSV NLL, CSV accuracy, CSV từng cặp từ, `alignment_audit.json` và `report_summary.md`. Audit ghi số từ loại/căn chỉnh, hash dữ liệu/checkpoint/tokenizer/mã nguồn, cấu hình và CI bootstrap theo dòng test (mặc định 1.000 lần). Có thể dùng `--device cpu`, `--batch-size`, `--bootstrap`, `--output-dir` để điều chỉnh. CUDA hết bộ nhớ sẽ chia nhỏ đúng batch đang lỗi và giữ mỗi mẫu một lần.

Kết luận chỉ áp dụng hai checkpoint hiện có và giao thức này. Word/BPE train 10/15 epoch; bootstrap theo dòng không đo bất định do huấn luyện. Cùng raw prefix vẫn có thể mất thông tin ở Word qua UNK. Đọc cùng coverage/tốc độ đã lưu; tốc độ cũ là sampling trên prompt validation, không phải benchmark greedy mới. Các báo cáo cũ giữ nguyên phạm vi và ghi chú lịch sử.
