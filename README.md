# So sánh CNN, LSTM và Transformer trong dự đoán token tiếp theo

Bài tập nhóm môn Deep Learning: xây dựng và so sánh các mô hình ngôn ngữ CNN, LSTM và Transformer trên dữ liệu tiếng Anh WikiText-103. Mô hình nhận một đoạn ngữ cảnh, dự đoán token tiếp theo và sinh phần văn bản viết tiếp.

README trình bày cấu hình và số liệu của bộ kết quả đã lưu tại [`evaluation_results/20261109_115651_report_4e4b99fd/`](evaluation_results/20261109_115651_report_4e4b99fd/).

## Nội dung thực nghiệm

- **Q1 — Kiến trúc:** so sánh CNN, LSTM và Transformer với cùng ngữ cảnh 64 token và tokenizer Word.
- **Q2 — Độ dài ngữ cảnh:** so sánh ba Transformer được huấn luyện với context 32, 64, 128; đánh giá thêm context 8, 16, 32, 64, 128 trên cùng checkpoint word128.
- **Q3 — Tokenizer:** so sánh Word và byte-level BPE về UNK, số token, lượng từ chứa trong cửa sổ và tốc độ sinh văn bản.
- **Demo Language Lab:** xem kết quả, dự đoán top-5 token và viết tiếp văn bản bằng các checkpoint đã huấn luyện.

## Dữ liệu và cấu hình đã lưu

- Nguồn: `Salesforce/wikitext`, cấu hình `wikitext-103-raw-v1`, gồm train, validation và test.
- Hai cách biểu diễn: Word dùng regex và byte-level BPE; từ vựng đã lưu có **30.000 token** cho mỗi loại.
- Token đặc biệt: `<pad>` = 0, `<unk>` = 1, `<eos>` = 2. Giữ nguyên chữ hoa/thường; seed = 42.
- Embedding dimension: 256. Transformer có 2 lớp và 4 attention head.

| Thí nghiệm | Tokenizer | Context train | Batch train | Epoch đã train | Tham số (triệu) |
|---|---|---:|---:|---:|---:|
| CNN word64 | Word | 64 | 32 | 14 | 15,981 |
| LSTM word64 | Word | 64 | 128 | 15 | 16,441 |
| Transformer word32 | Word | 32 | 16 | 15 | 16,970 |
| Transformer word64 | Word | 64 | 32 | 10 | 16,970 |
| Transformer word128 | Word | 128 | 32 | 10 | 16,970 |
| Transformer subword128 | BPE | 128 | 32 | 15 | 16,970 |

Nguồn cấu hình: [`experiment_config.csv`](evaluation_results/20261109_115651_report_4e4b99fd/experiment_config.csv). Cột epoch lấy theo thông tin checkpoint/summary; riêng Transformer word64 có 11 hàng history trong khi summary ghi 10 epoch. Khi huấn luyện lại, cần đặt cấu hình trong notebook theo thí nghiệm mong muốn; các giá trị mặc định hiện tại có thể khác bộ kết quả này.

## Kết quả đã lưu

Q1 và Q2 sử dụng **251.038 vị trí đích chung** trên tập test, chấm token cuối cửa sổ từ vị trí 128. Kết quả dưới đây được làm tròn từ CSV, không phải số liệu chạy mới.

### Q1 — So sánh kiến trúc

| Mô hình | NLL ↓ | PPL ↓ | Top-1 (%) ↑ | Top-5 (%) ↑ |
|---|---:|---:|---:|---:|
| CNN word64 | 4,8127 | 123,06 | 24,41 | 44,07 |
| LSTM word64 | 3,8005 | 44,72 | 32,56 | 54,91 |
| Transformer word64 | 3,7455 | 42,33 | 32,37 | 55,61 |

Transformer word64 có NLL/PPL thấp nhất và Top-5 cao nhất trong nhóm; LSTM word64 có Top-1 nhỉnh hơn. Xem [`q1_architecture.csv`](evaluation_results/20261109_115651_report_4e4b99fd/q1_architecture.csv) để đối chiếu số liệu đầy đủ, tốc độ và bộ nhớ.

CNN trong bảng nhận input 64 token nhưng receptive field của kiến trúc hiện tại chỉ là **15 token**, do kernel 3 và dilations `(1,2,4)`. Dự đoán cuối chỉ phụ thuộc tối đa 15 token cuối; vì vậy chưa thể quy toàn bộ khoảng cách cho bản thân convolution. Bảng context 64 cũ được giữ nguyên.

Đánh giá bổ sung cùng 15 token cuối cho cả ba checkpoint bằng [evaluate_q1_context15.py](evaluate_q1_context15.py), dùng cùng vị trí đích và quy tắc PAD/EOS/UNK như Q1 cũ. Đây là ablation lúc suy luận trên checkpoint đã train với cửa sổ 64, không huấn luyện lại. Xem [EVALUATION.md](EVALUATION.md#q1-bổ-sung-bảng-cùng-context-15) để chạy và diễn giải.

Kết quả context 15 mới trên cùng **251.038 target**:

| Mô hình (checkpoint Word64) | Test Loss (NLL) | Test PPL | Top-1 (%) | Top-5 (%) |
|---|---:|---:|---:|---:|
| CNN | 4,812655 | 123,057900 | 24,4071 | 44,0706 |
| LSTM | 3,923038 | 50,553773 | 31,6888 | 53,8831 |
| Transformer | 3,888288 | 48,827218 | 31,4574 | 54,2643 |

CNN khớp bảng context 64 trong tolerance số học, phù hợp receptive field 15; đây là kết quả chấm mới, không sao chép. Ở cùng input 15 token, các checkpoint LSTM/Transformer vẫn có kết quả cao hơn CNN; Transformer có NLL/PPL thấp nhất và Top-5 cao nhất, LSTM có Top-1 cao nhất. Chênh lệch vẫn tồn tại khi giới hạn lịch sử đầu vào như nhau, nhưng ngân sách train khác nhau và Transformer đặt lại positional encoding theo cửa sổ nên chưa thể kết luận ưu thế thuần túy của kiến trúc.

Nguồn: [q1_context15.csv](evaluation_results/20261130_141519_report_q1_context15_cbe35241/q1_context15.csv), [báo cáo gồm bảng context 64 cũ và context 15 mới](evaluation_results/20261130_141519_report_q1_context15_cbe35241/report_summary.md). Lượt bổ sung chỉ chạy context 15, không sweep hay benchmark.

### Q2 — So sánh độ dài ngữ cảnh

| Mô hình | NLL ↓ | PPL ↓ | Top-1 (%) ↑ | Top-5 (%) ↑ |
|---|---:|---:|---:|---:|
| Transformer word32 | 3,9026 | 49,53 | 31,39 | 54,06 |
| Transformer word64 | 3,7455 | 42,33 | 32,37 | 55,61 |
| Transformer word128 | 3,6963 | 40,30 | 32,74 | 56,20 |

Trong ba checkpoint đã lưu, word128 đạt kết quả tốt nhất theo các chỉ số trên. Đây là ba lần huấn luyện riêng với ngân sách khác nhau. Phép thử thay context trên cùng word128 nằm trong [`q2_context_ablation.csv`](evaluation_results/20261109_115651_report_4e4b99fd/q2_context_ablation.csv).

### Q3 — So sánh tokenizer

| Tokenizer | UNK (%) ↓ | Token/từ | Từ hoàn chỉnh/128 token |
|---|---:|---:|---:|
| Word | 5,04 | 1,20 | 107,40 |
| BPE | 0,00 | 1,31 | 99,00 |

Thống kê được tính trên 2.891 dòng test sau làm sạch, gồm 206.478 từ theo định nghĩa lexical-word trong mã đánh giá. BPE không có UNK trên tập đã đo nhưng dùng nhiều token cho mỗi từ hơn. Không so sánh trực tiếp token-level PPL/accuracy giữa Word và BPE vì đơn vị token khác nhau.

Nguồn: [`q3_tokenization.csv`](evaluation_results/20261109_115651_report_4e4b99fd/q3_tokenization.csv). Báo cáo đầy đủ, cấu hình môi trường và giới hạn: [`report_summary.md`](evaluation_results/20261109_115651_report_4e4b99fd/report_summary.md).

Đánh giá bổ sung Test Loss (NLL), Test PPL, Top-1 và Top-5 của hai checkpoint Word128/BPE128 bằng [evaluate_q3_checkpoints.py](evaluate_q3_checkpoints.py). Script dùng cùng cách chấm cuối cửa sổ 128 token như Q2, chấm tập vị trí riêng của từng tokenizer và không huấn luyện lại. Hướng dẫn nằm trong [EVALUATION.md](EVALUATION.md#bổ-sung-q3-chất-lượng-hai-checkpoint-wordbpe).

Kết quả bổ sung trên toàn bộ vị trí test đủ lịch sử, FP32/TF32 tắt, RTX 3050 Laptop GPU, batch 32:

| Checkpoint | Số target hợp lệ | Test Loss (NLL) | Test PPL | Top-1 (%) | Top-5 (%) |
|---|---:|---:|---:|---:|---:|
| Transformer Word128 | 251.038 | 3,696270 | 40,296704 | 32,7373 | 56,1955 |
| Transformer BPE128 | 273.179 | 3,979714 | 53,501709 | 31,4808 | 52,7310 |

Nguồn: [q3_checkpoint_metrics.csv](evaluation_results/20261130_121717_report_q3_a5704610/q3_checkpoint_metrics.csv) và [báo cáo bổ sung Q3](evaluation_results/20261130_121717_report_q3_a5704610/report_summary.md). Các số này chấm cuối cửa sổ, khác Test Loss/PPL dạng block trong summary train. Word và BPE có đơn vị token khác nhau; bảng trên mô tả từng checkpoint, không đủ để kết luận trực tiếp tokenizer nào tốt hơn.

Phép so sánh theo cặp dùng [evaluate_q3_paired_words.py](evaluate_q3_paired_words.py): cùng raw prefix, cùng từ đích; đo NLL trên từ known và accuracy greedy hoàn thành cả từ, tách known/OOV/all. Ngữ cảnh tối đa 96 token mỗi bên, dành 32 bước để hoàn thành từ; prefix chỉ được chọn từ quá khứ. Xem [EVALUATION.md](EVALUATION.md#q3-so-sánh-theo-cặp-trên-cùng-ngữ-cảnh-và-từ-đích) để biết căn chỉnh, ranh giới, mẫu loại và khoảng tin cậy.

Kết quả theo cặp trên **204.277 từ đủ ngữ cảnh chung** (98,9340% trong 206.478 từ lexical), gồm 192.071 từ known và 12.206 từ OOV đối với từ điển Word. Có 2.201 từ không có prefix chung hợp lệ bị loại trước khi chấm cả hai; không có lỗi căn chỉnh NLL trên các từ known còn lại.

| Chỉ số theo cặp | Word128 | BPE128 |
|---|---:|---:|
| Mean NLL/từ known (192.071 từ) | 4,405348 | 4,424079 |
| Accuracy đúng cả từ — known | 24,0885% | 25,0246% |
| Accuracy đúng cả từ — OOV | 0,0000% | 0,6554% |
| Accuracy đúng cả từ — all | 22,6491% | 23,5685% |

BPE dự đoán đúng 48.145/204.277 từ, Word đúng 46.267/204.277 từ. Chênh accuracy BPE − Word là **+0,9193 điểm phần trăm**, CI 95% bootstrap theo dòng **[+0,8063; +1,0354]**. Word có mean NLL trên từ known thấp hơn 0,018732 NLL/từ, CI 95% của BPE − Word **[0,013336; 0,023679]**. BPE đoán đúng 80/12.206 từ OOV; Word không biểu diễn được các từ đó bằng token từ vựng.

Trong hai checkpoint và giao thức này, **BPE có lợi thế về greedy accuracy dự đoán trọn từ; Word có NLL chuỗi từ known thấp hơn và biểu diễn gọn hơn**. Ngân sách train 10/15 epoch khác nhau, nên không quy toàn bộ khác biệt cho tokenizer. Bảng theo cặp dùng từ lexical và prefix chung tối đa 96 token, khác bảng token-level 128 token riêng từng bên phía trên; không ghép các mẫu số hoặc chỉ số giữa hai giao thức.

Nguồn: [NLL theo cặp](evaluation_results/20261130_131543_report_q3_paired_86231189/q3_paired_known_nll.csv), [accuracy cả từ](evaluation_results/20261130_131543_report_q3_paired_86231189/q3_whole_word_accuracy.csv), [audit và CI](evaluation_results/20261130_131543_report_q3_paired_86231189/alignment_audit.json), [báo cáo đầy đủ](evaluation_results/20261130_131543_report_q3_paired_86231189/report_summary.md). CSV từng từ trong cùng thư mục cho phép kiểm toán vị trí, prefix, dự đoán và NLL.

## Cấu trúc thư mục

```text
.
├── README.md
├── requirements.txt                # Thư viện Python cho toàn bộ dự án
├── EVALUATION.md                    # Hướng dẫn đánh giá chi tiết
├── tien_xu_ly.ipynb                 # Tiền xử lý Word
├── tien_xu_ly_subword.ipynb          # Tiền xử lý BPE
├── evaluation.ipynb                 # Đánh giá và xuất báo cáo
├── evaluate_q1_context15.py          # Bảng Q1 bổ sung: ba checkpoint cùng context 15
├── evaluate_q3_checkpoints.py        # Đánh giá bổ sung chất lượng Word128/BPE128
├── evaluate_q3_paired_words.py       # So sánh NLL/greedy trên cùng raw prefix và từ đích
├── test_q3_paired_words.py           # Kiểm tra căn chỉnh, ranh giới từ và phép đo theo cặp
├── verify_evaluation.py             # Kiểm tra công thức và notebook
├── src/
│   ├── data/                       # Dataset và DataLoader
│   ├── models/                     # CNN, LSTM, Transformer
│   ├── training/inference.py       # Dự đoán và sinh văn bản Word
│   └── evaluation.py               # Hàm đánh giá dùng chung
├── train/                          # Notebook huấn luyện 3 kiến trúc
├── data/processed/                 # Cấu hình, tokenizer, train/validation/test
├── checkpoints/                    # Sáu bộ trọng số best_model.pt đã huấn luyện
├── results/                        # History và summary của từng thí nghiệm
├── evaluation_results/             # CSV, biểu đồ và báo cáo chính
└── demo/                           # FastAPI backend và React frontend
```

## Cài đặt môi trường

Chạy các lệnh từ thư mục gốc dự án. Sử dụng Python 3.11; demo frontend cần Node.js 22.12 trở lên trong nhánh 22 hoặc một phiên bản mới hơn tương thích với Vite của dự án. Cài Git LFS trước khi clone để lấy đầy đủ hai file dữ liệu train lớn.

```powershell
git lfs install
git clone https://github.com/vinhnguyenvawn22/lstm-cnn-transformer.git
cd lstm-cnn-transformer
git lfs pull
```

Nếu máy đã có môi trường PyTorch/CUDA chạy được dự án, dùng lại môi trường đó. Với môi trường Python mới, cài PyTorch phù hợp với CPU/CUDA trước, sau đó cài các thư viện của dự án:

```powershell
python -m pip install -r requirements.txt
```

`requirements.txt` bao gồm thư viện cho notebook, huấn luyện, đánh giá, demo và kiểm tra; các thư viện chính được cố định theo môi trường đang chạy của dự án. PyTorch được khai báo là `torch==2.11.0`, chấp nhận cả bản đã cài có hậu tố CUDA như `2.11.0+cu126`. File `demo/requirements.txt` vẫn dùng được riêng cho phần demo khi máy đã có PyTorch. Notebook có thể chạy CPU hoặc CUDA; huấn luyện và đánh giá toàn bộ trên CPU có thể mất nhiều thời gian. Bộ báo cáo đã lưu sử dụng Python 3.11.5, PyTorch 2.11.0+cu126, FP32 và NVIDIA GeForce RTX 3050 Laptop GPU; chi tiết phiên bản có trong báo cáo.

## Checkpoint và dữ liệu khi tải repository về

Repository có mã nguồn, cấu hình, tokenizer, dữ liệu train/validation/test, kết quả báo cáo và **đủ sáu file `best_model.pt`** để sử dụng các mô hình đã huấn luyện. Hai file train được quản lý bằng Git LFS; các checkpoint resume như `last_checkpoint.pt` được bỏ qua bởi `.gitignore`.

Các checkpoint được lưu trực tiếp trong repository tại các đường dẫn sau; `git clone` tải chúng cùng mã nguồn:

```text
checkpoints/cnn/word_c64/best_model.pt
checkpoints/lstm/word_c64/best_model.pt
checkpoints/transformer/word_c32/best_model.pt
checkpoints/transformer/word_c64/best_model.pt
checkpoints/transformer/word_c128/best_model.pt
checkpoints/transformer/subword_c128/best_model.pt
```

Tổng dung lượng sáu checkpoint khoảng 383 MiB, nên lần clone đầu cần tải thêm lượng dữ liệu này. Giữ đúng cặp checkpoint, tokenizer và cấu hình đi kèm. Hash SHA256 để đối chiếu từng checkpoint có trong [`experiment_config.csv`](evaluation_results/20261109_115651_report_4e4b99fd/experiment_config.csv).

Hai file train đã lưu gồm `data/processed/train.pt` cho Word (khoảng 241 MiB) và `data/processed/bpe/train.npy` cho BPE (khoảng 437 MiB). Nếu đã clone trước khi hai file này được bổ sung, chạy từ thư mục dự án:

```powershell
git pull
git lfs pull
```

Nếu tải ZIP từ GitHub, hai file LFS có thể chỉ là file con trỏ nhỏ; nên clone bằng Git LFS để có dữ liệu thật. Cần tải đủ dữ liệu trước khi huấn luyện; có thể tạo lại bằng notebook tiền xử lý nếu không lấy được dữ liệu qua LFS. Để đánh giá phần dùng raw text, cung cấp cache WikiText-103 hoặc `data/raw/test.jsonl` và `data/raw/validation.jsonl`, mỗi dòng có trường `text` và giữ đúng thứ tự dữ liệu gốc.

## Chạy notebook

```powershell
python -m jupyterlab
```

### Tiền xử lý và huấn luyện

1. Nếu đã lấy đủ dữ liệu bằng Git LFS, có thể dùng ngay dữ liệu đã xử lý. Khi cần tạo lại, chạy `tien_xu_ly.ipynb` để chuẩn bị Word; `tien_xu_ly_subword.ipynb` để chuẩn bị BPE. Cần Internet khi tải WikiText-103 lần đầu.
2. Đối chiếu cấu hình tokenizer với bộ đã lưu nếu muốn dùng checkpoint cũ, đặc biệt kích thước từ vựng 30.000; tránh ghi đè tokenizer bằng một cấu hình khác.
3. Mở notebook tương ứng trong `train/`, đặt context, batch và số epoch theo thí nghiệm cần chạy. Đặt `RESUME_TRAINING = False` nếu huấn luyện từ đầu; chỉ bật khi có `last_checkpoint.pt` tương ứng. `best_model.pt` phục vụ suy luận, không thay thế checkpoint resume.
4. Chạy tuần tự các cell. Kết quả được lưu dưới `results/<kiến trúc>/<thí nghiệm>/`; trọng số nằm dưới `checkpoints/<kiến trúc>/<thí nghiệm>/`.

Các notebook train hiện dùng dữ liệu Word. Khi huấn luyện BPE, cần dùng DataLoader trong `src/data/dataset_updated.py` với `tokenizer_type='bpe'`, đặt tên thí nghiệm `subword_c128`, context 128 và khởi tạo mô hình với kích thước từ vựng BPE. Các cell suy luận Word ở cuối notebook cần được thay bằng cách encode/decode BPE tương ứng. Một số cell minh họa CNN/Transformer có đường dẫn tuyệt đối của máy huấn luyện; đổi sang đường dẫn checkpoint trên máy đang chạy trước khi dùng.

### Đánh giá

Sau khi cài môi trường, mở `evaluation.ipynb` và chạy từ trên xuống với các checkpoint đã có trong repository:

1. Dùng `MODE = 'quick'` để kiểm tra nhanh; chế độ này không lưu báo cáo.
2. Nếu thiếu cache raw và muốn tải lại dữ liệu, đặt `ALLOW_DOWNLOAD = True` khi có Internet.
3. Đặt `MODE = 'full'`, giữ `OFFICIAL_TARGET_LIMIT = None` để đánh giá toàn bộ vị trí đích hợp lệ; restart kernel và chạy lại toàn notebook.
4. Xem CSV, hình và `report_summary.md` trong thư mục `evaluation_results/<thời gian>_report_<id>/` được tạo mới.

Giảm `EVAL_BATCH_SIZE` và `BENCH_BATCH_SIZE` nếu thiếu bộ nhớ. Nếu giới hạn số target thì kết quả là đánh giá trên mẫu. PPL ở bước train và PPL trong báo cáo có thể khác nhau do cách chấm block/cửa sổ khác nhau. Xem [EVALUATION.md](EVALUATION.md) để biết phương pháp và cách diễn giải.

Để bổ sung bảng Q1 cùng context 15, dùng script riêng; bảng context 64 cũ giữ nguyên:

```powershell
python evaluate_q1_context15.py --mode quick
python evaluate_q1_context15.py --mode full
```

Để chỉ đánh giá hai checkpoint cho Q3, dùng script riêng. Lượt quick không ghi file; lượt full chấm mọi vị trí test đủ lịch sử và tạo báo cáo mới, giữ nguyên kết quả cũ:

```powershell
python evaluate_q3_checkpoints.py --mode quick
python evaluate_q3_checkpoints.py --mode full
```

So sánh theo cặp để bổ sung kết luận Q3:

```powershell
python -m pytest test_q3_paired_words.py -q
python evaluate_q3_paired_words.py --mode quick
python evaluate_q3_paired_words.py --mode full
```

## Chạy demo Language Lab

Sau khi cài thư viện Python và bổ sung các file cần thiết:

```powershell
cd demo/frontend
npm ci
npm run build
cd ../..
python -m uvicorn demo.backend.app:app --host 127.0.0.1 --port 8000
```

Mở **http://127.0.0.1:8000**. Trên Windows có thể dùng script từ thư mục gốc:

```powershell
.\demo\run.ps1
# Chọn CPU:
.\demo\run.ps1 -Device cpu
```

Demo đọc bảng so sánh từ bộ báo cáo đã lưu; các yêu cầu dự đoán và viết tiếp chạy bằng checkpoint thật. Chức năng dịch tiếng Anh sang tiếng Việt dùng mô hình huấn luyện sẵn riêng, chỉ hỗ trợ đọc hiểu và không tham gia đánh giá sáu mô hình của đề tài. Nếu cần dịch, chuẩn bị mô hình một lần khi có Internet:

```powershell
python -m demo.backend.prepare_translation
```

Xem [demo/README.md](demo/README.md) để biết cách sử dụng và phát triển giao diện.

## Kiểm tra

Sau khi có đầy đủ thư viện, checkpoint và dữ liệu raw/cache:

```powershell
python verify_evaluation.py
python -m pytest demo/backend/test_lab.py -q
```

`verify_evaluation.py` kiểm tra công thức, ranh giới input/target và thực thi notebook với 8 target, 1 prompt, đủ sáu checkpoint. Các bảng kết quả đã lưu có thể mở trực tiếp trên GitHub mà không cần chạy các lệnh này.

## Giới hạn khi diễn giải kết quả

Mỗi cấu hình chỉ có một checkpoint; batch, epoch và máy huấn luyện khác nhau. Kết quả mô tả những lần chạy đã lưu, chưa đủ để kết luận ý nghĩa thống kê hoặc tác động riêng của từng yếu tố. Văn bản viết tiếp có thể lặp hoặc thiếu mạch lạc. BPE và Word cần được so sánh bằng chỉ số có đơn vị phù hợp; không dùng trực tiếp PPL theo token để xếp hạng hai tokenizer.
