# Language Lab · So sánh và dự đoán

Ứng dụng trình bày neural language modeling, dùng dữ liệu đánh giá và checkpoint thật của dự án. Giao diện có **hai phần chính**, không có trò chơi hoặc điểm số.

## Chạy app

Từ thư mục gốc dự án:

```powershell
.\demo\run.ps1
```

Mở **http://127.0.0.1:8000**. Ctrl+C để tắt. Sau khi sửa giao diện, chạy `.\demo\run.ps1 -Rebuild`. Chọn CPU: `.\demo\run.ps1 -Device cpu`.

Nếu chạy Python trực tiếp, cần build frontend trước, rồi chạy:

```powershell
python -m uvicorn demo.backend.app:app --host 127.0.0.1 --port 8000
```

## Hai phần của ứng dụng

**So sánh:** mở ngay bảng kết quả đã lưu, không cần đợi nạp mô hình.

- **Q1 — Kiến trúc:** NLL, PPL, Top-1, Top-5 của CNN/LSTM/Transformer word64. Mở rộng để xem số tham số và benchmark. Chọn ví dụ và nhấn “Chạy so sánh” để đối chiếu dự đoán với token thật.
- **Q2 — Context:** bảng ba checkpoint word32/64/128 huấn luyện riêng; bảng ablation 8/16/32/64/128 trên cùng checkpoint word128. Ví dụ trực tiếp cũng dùng duy nhất word128; chuyển mức để xem ngữ cảnh, top-5 và biểu đồ xác suất token thật. Cả năm kết quả được tính khi nhấn nút, chuyển mức không chạy lại.
- **Q3 — Tokenizer:** thống kê Word/BPE trên cùng tập test, kèm khu vực chia token trực tiếp. Chọn chip UNK để xem tên hiếm nào bị mất thông tin.

**Dự đoán:** nhập câu hoặc đoạn mở đầu tiếng Anh, chọn nhóm mô hình và kiểu đầu ra (Ctrl+Enter để chạy):

- **Viết tiếp theo số từ** (mặc định): chọn nhanh 10/20/50 từ hoặc nhập số nguyên 1–100. Nhấn “Viết tiếp văn bản” để xem các mô hình viết tiếp cạnh nhau; mỗi thẻ có số từ đã sinh, trạng thái và nút xem top-5 ở bước đầu. Nút “Dừng viết tiếp” và việc rời tab đều gửi yêu cầu dừng. Chữ xám là câu mở đầu, chữ sáng là phần mới.
- **Top-5 token tiếp theo:** giữ chức năng cũ; hiện xác suất, ngữ cảnh và ID/token thật của mô hình.

Có bốn nhóm lựa chọn: ba kiến trúc word64, ba context Transformer, word128/BPE128, hoặc một trong sáu checkpoint. Giới hạn số từ áp dụng riêng cho mỗi mô hình, không tính đoạn nhập và dấu câu. Từ được đếm bằng regex lexical-word của mã đánh giá (gồm từ/số và dấu nháy nằm trong từ); BPE cần xác nhận ranh giới từ cuối nên có thể tính thêm token mà không hiển thị từ tiếp theo. Mô hình có thể dừng sớm ở EOS; app không ép đủ từ bằng cách bỏ EOS. Có giới hạn thời gian 90 giây mỗi yêu cầu và số token hữu hạn để dừng các trường hợp lặp dấu câu hoặc token không tạo thành từ.

Viết tiếp dùng sampling temperature 0,8, top-k 20, seed 42 riêng cho từng mô hình; chặn PAD/UNK. Top-5 hiển thị là phân phối gốc trước khi chặn hoặc lấy mẫu, nên token được sinh không nhất thiết là token top-1. Không dùng tốc độ hiển thị hoặc số từ đạt được làm chỉ số xếp hạng chất lượng.

### Dịch kết quả sang tiếng Việt

Sau khi một mô hình viết tiếp xong (hoặc đã dừng và có nội dung), nhấn **“Dịch sang tiếng Việt”** trên thẻ tương ứng. Bản tiếng Anh giữ nguyên; bản dịch hiện bên dưới, gồm **cả câu mở đầu và phần viết tiếp** để có đủ ngữ cảnh. Có nút ẩn/hiện và thử lại khi lỗi. Không tự dịch liên tục trong lúc mô hình đang sinh.

Bộ dịch là [Helsinki-NLP/opus-mt-en-vi](https://huggingface.co/Helsinki-NLP/opus-mt-en-vi), MarianMT huấn luyện sẵn, revision `989c9fb9ec63987901022baf0182dcec3e149be6`, giấy phép Apache-2.0. Chỉ dùng để hỗ trợ đọc hiểu; không phải đầu ra dịch của sáu checkpoint huấn luyện từ đầu và không dùng để đánh giá/xếp hạng chúng. Văn bản sinh chưa mạch lạc có thể dẫn đến bản dịch không chính xác.

Trên máy hiện tại bộ dịch đã có trong cache Hugging Face. Khi chuyển sang máy khác, cài dependencies rồi chuẩn bị một lần khi có Internet:

```powershell
python -m demo.backend.prepare_translation
```

Tải khoảng 290 MB trọng số/tokenizer vào cache thông thường, không sao chép vào dự án. Khi demo, chỉ đọc cache local, **không gửi văn bản ra ngoài và không tự tải mô hình**. Bộ dịch nạp khi nhấn lần đầu, chạy CPU để giữ GPU cho mô hình của đề tài; xử lý lần lượt, có thông báo bận. Kết quả lặp lại được cache tối đa 64 đoạn trong RAM. Đoạn dài được chia thành nhiều phần theo giới hạn tokenizer, không âm thầm cắt đầu vào. Bản dịch toàn đoạn không phân biệt riêng từ nào thuộc câu mở đầu và từ nào thuộc phần sinh.

## Kịch bản demo khoảng hai phút

1. **0:00–0:40:** mở So sánh/Q1. Chỉ ra Transformer có PPL thấp hơn, nhưng LSTM nhỉnh hơn Top-1; không kết luận từ một chỉ số. Có thể chạy một ví dụ để đối chiếu.
2. **0:40–1:00:** chuyển Q2 và Q3, giải thích ngắn về context và UNK.
3. **1:00–2:00:** chuyển Dự đoán, dùng câu mẫu hoặc nhập câu do giảng viên yêu cầu, chọn 10 từ và nhấn viết tiếp. Ba thẻ kết quả xuất hiện cạnh nhau. Chuyển kiểu đầu ra sang Top-5 nếu muốn giải thích xác suất một bước dự đoán.

Trước buổi trình bày, dự đoán một lần ở từng nhóm muốn dùng để nạp checkpoint vào bộ nhớ. Font và icon được đóng gói local; khi đã cài đặt, không cần Internet để demo.

## Ý nghĩa và giới hạn

- Bảng đọc trực tiếp từ `evaluation_results/20261109_115651_report_4e4b99fd/`; không đánh giá lại toàn tập khi mở app. Chỉ số chất lượng word-level dựa trên 251.038 vị trí đích chung. Benchmark là kết quả đã lưu trên RTX 3050 Laptop FP32, không phải thời gian chờ hiện tại trên app.
- Ví dụ lấy từ `valid.pt` theo seed 42: hoán vị dòng, chọn vị trí đã có ít nhất 128 token ngữ cảnh trong dòng và token đích dạng từ đã biết. Chọn ba dòng khác nhau; không chọn dựa trên kết quả mô hình. Dùng trực tiếp ID trước vị trí đích, giữ nguyên UNK; không đưa token đích vào đầu vào. Một token cùng loại có thể đã xuất hiện trước đó trong câu.
- Mọi dự đoán trực tiếp dùng `eval()` và `inference_mode()`. Top-5 lấy softmax toàn từ vựng, không chặn hoặc chuẩn hóa lại token đặc biệt. Chế độ viết tiếp chặn PAD/UNK riêng khi lấy mẫu và dừng tại EOS. BPE hiển thị biểu diễn token gốc ở top-5; Ġ thường chỉ khoảng trắng và một token có thể là một phần từ/byte.
- Không tính accuracy cho câu người dùng tự nhập vì không có token gốc để đối chiếu. Không so sánh trực tiếp xác suất/PPL để xếp hạng chất lượng giữa Word và BPE. Ngữ cảnh dài hơn không bảo đảm mọi câu đều dự đoán tốt hơn.
- Cửa sổ lấy các token cuối, không thêm EOS hoặc padding. Nếu câu ngắn hơn cửa sổ, dùng toàn bộ câu; các checkpoint context khác nhau có thể nhận cùng số token. Trong ablation, vị trí bắt đầu đặt lại từ 0 theo từng cửa sổ như mã đánh giá.
- Mô hình nạp khi cần và được giữ trong bộ nhớ, tối đa sáu checkpoint (~380 MiB trọng số FP32, cộng bộ nhớ suy luận). Backend chỉ xử lý một yêu cầu suy luận tại một thời điểm; yêu cầu khác nhận thông báo bận. Dừng được kiểm tra giữa các bước suy luận; nếu đang nạp mô hình, cần đợi nạp xong. Kết quả viết tiếp giữ tối đa 32 lượt trong RAM, hết hạn sau hai giờ khi có lượt mới; không lưu câu nhập hoặc kết quả dự đoán ra đĩa.

## Cài đặt / phát triển

Python 3.11+, Node.js 22.12+ và PyTorch đang hoạt động của dự án. Không thay bản PyTorch/CUDA khi đã chạy được.

```powershell
python -m pip install -r demo/requirements.txt
cd demo/frontend
npm ci
npm run build
cd ../..
.\demo\run.ps1
```

Backend dev từ gốc: `python -m uvicorn demo.backend.app:app --reload`. Frontend từ `demo/frontend`: `npm run dev`; Vite proxy API tới cổng 8000. Dùng một worker để tái sử dụng bộ nhớ mô hình. `ARENA_DEVICE=auto|cpu|cuda` vẫn là biến môi trường lựa chọn thiết bị để tương thích với script khởi động.

## Kiểm tra

```powershell
python -m pytest demo/backend/test_lab.py -q
cd demo/frontend
npm run build
npx playwright install chromium
node e2e.mjs
```

E2E cần app đang chạy tại cổng 8000; đặt `ARENA_URL` để đổi địa chỉ. `ARENA_SCREENSHOT_DIR` là thư mục ảnh kiểm tra tùy chọn, mặc định không lưu ảnh. Các bài kiểm tra đối chiếu CSV gốc, softmax thật, input của các context, tokenizer BPE, ablation cùng checkpoint, CPU, giới hạn request và MIME JavaScript trên Windows. E2E kiểm tra cả sáu checkpoint, điều hướng, nhập câu, bàn phím, toàn màn hình và kích thước laptop/điện thoại.

Dependencies đóng gói font Be Vietnam Pro và icon Lucide; license kèm trong package. Công cụ: [React](https://react.dev/learn), [Vite](https://vite.dev/guide/), [FastAPI](https://fastapi.tiangolo.com/), [Playwright](https://playwright.dev/docs/intro).
