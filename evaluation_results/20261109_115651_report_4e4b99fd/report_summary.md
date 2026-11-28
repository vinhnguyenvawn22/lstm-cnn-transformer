# Kết quả đánh giá neural language modeling

**Đánh giá chính thức — phạm vi mẫu được ghi bên dưới.**

## Cấu hình đánh giá

```json

{
  "mode": "full",
  "created_vietnam": "2026-11-09T11:19:55.496864+07:00",
  "seed": 42,
  "device": "cuda",
  "device_name": "NVIDIA GeForce RTX 3050 Laptop GPU",
  "versions": {
    "torch": "2.11.0+cu126",
    "numpy": "1.26.4",
    "pandas": "2.2.3",
    "tokenizers": "0.13.3",
    "datasets": "4.4.1",
    "tqdm": "4.67.1"
  },
  "python": "3.11.5",
  "precision": "float32; TF32 disabled",
  "cpu_threads": 4,
  "eval_batch_size": 32,
  "benchmark_batch_size": 4,
  "benchmark_repeats": 10,
  "benchmark_warmup": 2,
  "benchmark_generation_steps": 32,
  "target_limit": null,
  "selected_targets": 251038,
  "eligible_targets": 251038,
  "target_sampling": "sorted numpy.default_rng(seed).choice(arange(128,len(test)), limit, replace=False); all if limit=None",
  "positional_encoding": "starts at 0 per window; score final position only; cross EOS allowed",
  "raw_line_limit": null,
  "raw_line_sampling": "sorted default_rng(seed).choice(clean line indices, limit, replace=False)",
  "prompt_count_requested": 5,
  "prompt_sampling": "sorted choice among validation lines >=40 lexical words; prompt = first 16 lexical words with original punctuation",
  "generation_tokens": 64,
  "generation_words": 32,
  "generation_token_cap_for_word_budget": 256,
  "temperature": 0.8,
  "top_k": 20,
  "generation_repeats": 3,
  "generation_seed": "seed + prompt_id - 1",
  "cache": "none, full-window forward, LSTM state reset",
  "word_definition": "\\w+(?:['’]\\w+)*",
  "tokenizer_compatibility": "pair merges converted in memory for legacy tokenizers; verify against saved IDs",
  "tokenizer_files": [
    "data/processed/word2idx.json",
    "data/processed/bpe/tokenizer.json"
  ],
  "enabled": {
    "q1": true,
    "q2": true,
    "ablation": true,
    "q3": true,
    "generation": true
  },
  "status": [
    "Chưa triển khai whole-word prediction accuracy; không tính BPB/BPC.",
    "Transformer word64: history có 11 hàng, summary ghi 10 epoch; dùng summary để mô tả, cần đối chiếu lịch sử train nếu kết luận ngân sách."
  ],
  "checkpoints": [
    {
      "name": "cnn_word_c64",
      "checkpoint": "checkpoints\\cnn\\word_c64\\best_model.pt",
      "checkpoint_sha256": "f9c976016d7bbc6854df35ff6f9111cffdcc6dcb4f4c8337ed96ce7a29d70167"
    },
    {
      "name": "lstm_word_c64",
      "checkpoint": "checkpoints\\lstm\\word_c64\\best_model.pt",
      "checkpoint_sha256": "c493bb7c753e5b6fdf00f60fc2c861390fe57f87858eb8ff6092369a2a666914"
    },
    {
      "name": "transformer_word_c32",
      "checkpoint": "checkpoints\\transformer\\word_c32\\best_model.pt",
      "checkpoint_sha256": "9d7b788fcbbe5fb4cf162074b0f6fbe21f87df048be10028466e864a2f997b83"
    },
    {
      "name": "transformer_word_c64",
      "checkpoint": "checkpoints\\transformer\\word_c64\\best_model.pt",
      "checkpoint_sha256": "8cc9f58f2099176e98e468fbbfb84aa8be159a76f4b449c3c72fb8c3f6ec8c2b"
    },
    {
      "name": "transformer_word_c128",
      "checkpoint": "checkpoints\\transformer\\word_c128\\best_model.pt",
      "checkpoint_sha256": "0330fbeee41a64d9db4fd204ee981bcdacdf2685453ce36bf8bd635ab35eadf5"
    },
    {
      "name": "transformer_subword_c128",
      "checkpoint": "checkpoints\\transformer\\subword_c128\\best_model.pt",
      "checkpoint_sha256": "5a4e512837f1d424ae1c2f59e1e81971f948f64b39c55a740478b97695929610"
    }
  ],
  "source_sha256": {
    "src\\evaluation.py": "531101017fa442094de74bbca0b3908c2f24c1aa27db7682a98e23506b4d44e5",
    "data\\processed\\word2idx.json": "24cada034e1325da8526db42c7df824d90a83e9d5b17ded427c2d089f23a631e",
    "data\\processed\\bpe\\tokenizer.json": "aa00b627ddca9f8770b32f1f7b33d94c07314680f2e8ba4f602e8dae2d607336",
    "src\\models\\cnn.py": "27dd07571ce866d77eae96d498f78c72bed883d5ddcb5896a35bee4660daaa30",
    "src\\models\\lstm.py": "2b791c06b633e26186b61db4a5c0d606c014ca641e8da4585037d6cfbe58887d",
    "src\\models\\transformer.py": "cc41c698251cc2de9cdb1dbae9ca0be2fafbece69551c074000656bc003c351b",
    "train\\cnn_training.ipynb": "e7c83102d4bc5188d4eb54294491ab83422491afb6721488bf4f5b1eaccceb0c",
    "train\\lstm_training.ipynb": "8f7e0e778e46491cc9d19dc64e028b579cca353376be66405c255f6bce3529fc",
    "train\\transformer_training.ipynb": "0f2935dd7079da0bdfc40b7044d7c07753b72bea60b668ff3b2c46d3150a8789",
    "data\\processed\\test.pt": "f3007cf631321b0fb258257376c715940cc5234f6e50f875730f27ed7bd5c2f9",
    "data\\processed\\bpe\\test.npy": "309ec17113d6164f9a7d6e09587b2ee0c8ce576c76ed3097281535edc7761116"
  },
  "test_raw": {
    "source": "C:\\Users\\PLC\\.cache\\huggingface\\datasets\\Salesforce___wikitext\\wikitext-103-raw-v1\\0.0.0\\b08601e04326c79dfdd32d625aee71d232d685c3\\wikitext-test.arrow",
    "clean_lines": 2891,
    "sha256": "ca238bcac1d006afc2ce173d6685622edc0f5549590363b580d07245bcfbfe99",
    "verification": "all word/BPE IDs match"
  },
  "validation_raw": {
    "source": "C:\\Users\\PLC\\.cache\\huggingface\\datasets\\Salesforce___wikitext\\wikitext-103-raw-v1\\0.0.0\\b08601e04326c79dfdd32d625aee71d232d685c3\\wikitext-validation.arrow",
    "clean_lines": 2461,
    "sha256": "5dc46c4e4439e0d74ac76187e441397e21ad4b1e61ef55217c0a5020b7bd2294",
    "verification": "all word/BPE IDs match"
  },
  "test_lines_evaluated": 2891,
  "actual_prompt_count": 5,
  "completed_vietnam": "2026-11-09T11:56:51.404709+07:00"
}

```

## Cấu hình các thí nghiệm

| Mô hình | Tokenizer | Context train | Tham số (triệu) | Embedding dim | Số lớp | Số head | CNN receptive field | Batch train | Epoch đã train | Số hàng history |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CNN word64 | Word | 64 | 15.981 | 256 | 3 | N/A | 15.000 | 32 | 14 | 14 |
| LSTM word64 | Word | 64 | 16.441 | 256 | 2 | N/A | N/A | 128 | 15 | 15 |
| Transformer word32 | Word | 32 | 16.970 | 256 | 2 | 4.000 | N/A | 16 | 15 | 15 |
| Transformer word64 | Word | 64 | 16.970 | 256 | 2 | 4.000 | N/A | 32 | 10 | 11 |
| Transformer word128 | Word | 128 | 16.970 | 256 | 2 | 4.000 | N/A | 32 | 10 | 10 |
| Transformer subword128 | BPE | 128 | 16.970 | 256 | 2 | 4.000 | N/A | 32 | 15 | 15 |

## Q1 — Kiến trúc

| Mô hình | Số target | Target không UNK | NLL ↓ | PPL ↓ | Top-1 (%) ↑ | Top-5 (%) ↑ | Top-1 không UNK (%) ↑ | Tham số (triệu) | Forward (token/s) ↑ | Sinh (ms/token) ↓ | Peak GPU (MiB) ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CNN word64 | 251038 | 238529 | 4.813 | 123.058 | 24.407 | 44.071 | 23.508 | 15.981 | 61,370.283 | 4.569 | 101.042 |
| LSTM word64 | 251038 | 238529 | 3.801 | 44.725 | 32.562 | 54.914 | 31.868 | 16.441 | 2,121.560 | 111.236 | 102.796 |
| Transformer word64 | 251038 | 238529 | 3.745 | 42.328 | 32.366 | 55.608 | 32.062 | 16.970 | 45,347.457 | 5.202 | 105.070 |

Trong lượt đánh giá này, Transformer word64 có NLL thấp nhất (3.7455), PPL=42.33, Top-1=32.37%. Đây là mô tả checkpoint hiện tại, không phải ưu thế tổng quát của kiến trúc.

## Q2 — Ba checkpoint

| Mô hình | Context | Số target | NLL ↓ | PPL ↓ | Top-1 (%) ↑ | Top-5 (%) ↑ | Forward (token/s) ↑ | Peak GPU (MiB) ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Transformer word32 | 32 | 251038 | 3.903 | 49.532 | 31.387 | 54.064 | 18,833.362 | 90.292 |
| Transformer word64 | 64 | 251038 | 3.745 | 42.328 | 32.366 | 55.608 | 45,347.457 | 105.070 |
| Transformer word128 | 128 | 251038 | 3.696 | 40.297 | 32.737 | 56.195 | 55,122.815 | 134.630 |

PPL theo context: 32: 49.53; 64: 42.33; 128: 40.30. Cần đọc cùng batch/epoch trong bảng cấu hình.

## Q2 — Cắt context cùng word128

| Context | Số target | NLL ↓ | PPL ↓ | Top-1 (%) ↑ | Giảm NLL so với 8 ↑ |
| --- | --- | --- | --- | --- | --- |
| 8 | 251038 | 4.066 | 58.319 | 29.900 | 0.000 |
| 16 | 251038 | 3.882 | 48.508 | 31.465 | 0.184 |
| 32 | 251038 | 3.778 | 43.711 | 32.221 | 0.288 |
| 64 | 251038 | 3.719 | 41.207 | 32.558 | 0.347 |
| 128 | 251038 | 3.696 | 40.297 | 32.737 | 0.370 |

NLL(context 8) − NLL(context 128) = 0.3697. Giá trị dương nghĩa là thêm lịch sử giúp checkpoint này trên tập target đã chọn.

## Q3 — Tokenization và tốc độ

| Tokenizer | Số dòng test | Từ gốc (lexical) | Token (không EOS) | UNK (%) ↓ | Token/từ | Từ hoàn chỉnh/128 token | Số cửa sổ coverage | Prompt validation | Sinh (từ/s) ↑ | Sinh (byte/s) ↑ | Chỉ forward (từ/s) ↑ | Encode (ms/prompt) | Decode (ms/prompt) | Đạt budget từ (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BPE | 2891 | 206478 | 270416 | 0.000 | 1.310 | 98.997 | 1115 | 5 | 82.044 | 474.595 | 106.002 | 0.215 | 1.805 | 80.000 |
| Word | 2891 | 206478 | 248275 | 5.041 | 1.202 | 107.402 | 940 | 5 | 99.955 | 599.731 | 131.660 | 0.029 | 0.430 | 40.000 |

UNK trên test: bpe: 0.00%; word: 5.04%. Đây là độ bao phủ tokenizer; không đủ kết luận chất lượng sinh. Tốc độ lấy từ prompt validation, không phải cùng văn bản test.

## Ví dụ sinh đã chọn trước

| Mô hình | Phép đánh giá | Prompt ID | Prompt | Văn bản sinh | Lý do dừng |
| --- | --- | --- | --- | --- | --- |
| CNN word64 | Q1/Q2: token | 1 | In addition to the larger islets mentioned above there are various other isles and skerries around | the same day . The game also began the series and the episode debuted on the Billboard 200 . This episode is released for the album . | eos |
| CNN word64 | Q1/Q2: token | 2 | In the mid @-@ 2000s , German sect experts expressed concerns that Scientologists were becoming active in the | south , but the company ' s father and is not , but the most popular and his relationship were the same time , although a second @ - @ ever @ - @ the @ - @ to @ - @ the @ - @ a @ - @ the @ - @ side for the first round . | eos |
| CNN word64 | Q1/Q2: token | 3 | The German Church of Scientology has repeatedly challenged the legality of this surveillance in court . In | the war of the United States of the British government in his life , the United States , and was born under the first time in the country , was also the first other new in the season . After a series of @ - @ line , a new with the first season of the American , he ' s The " " | token_limit |
| CNN word64 | Q1/Q2: token | 4 | Milan Pořádek , the fan whom Blythe admitted to shoving off the stage , testified on the third | @ - @ century game " , was named a film that " " " I , to get the first @ - @ party album with a good , " s " , and a " a " much of a " " a " " I ' m a " the greatest song , a more " , and is a film | token_limit |
| CNN word64 | Q1/Q2: token | 5 | The rapid Allied defeat in the Pacific caused many Australians to fear that the Japanese would | have been also the king of the United States , the first , the most significant and as was the new state . The first year of the U . S . Navy @ - @ class battleships was in the United States . | eos |
| LSTM word64 | Q1/Q2: token | 1 | In addition to the larger islets mentioned above there are various other isles and skerries around | the world . | eos |
| LSTM word64 | Q1/Q2: token | 2 | In the mid @-@ 2000s , German sect experts expressed concerns that Scientologists were becoming active in the | nation ' s history . The " " most likely to become the most important " of the human religion was that the " war " of the Communist Party ' s organization was " the most obvious thing in history " . The Communist Party of Russia ' s first movement was a national referendum at the conference . The Soviet party ' | token_limit |
| LSTM word64 | Q1/Q2: token | 3 | The German Church of Scientology has repeatedly challenged the legality of this surveillance in court . In | the same day , the U . S . Department of Transportation and the District of Columbia announced that the federal security system had a jurisdiction of the U . S . Department of Defense . A review of the investigation , that " a public outcry was made in the United States and the United States . " A review of the report | token_limit |
| LSTM word64 | Q1/Q2: token | 4 | Milan Pořádek , the fan whom Blythe admitted to shoving off the stage , testified on the third | day of the event ' s release . | eos |
| LSTM word64 | Q1/Q2: token | 5 | The rapid Allied defeat in the Pacific caused many Australians to fear that the Japanese would | have been in the fighting . The British withdrew to the north @ - @ east of the Russian line , while the British had suffered heavy losses and were forced to abandon the North Koreans . | eos |
| Transformer word32 | Q1/Q2: token | 1 | In addition to the larger islets mentioned above there are various other isles and skerries around | the world . | eos |
| Transformer word32 | Q1/Q2: token | 2 | In the mid @-@ 2000s , German sect experts expressed concerns that Scientologists were becoming active in the | past and were unable to afford to take a number of the works of art . | eos |
| Transformer word32 | Q1/Q2: token | 3 | The German Church of Scientology has repeatedly challenged the legality of this surveillance in court . In | the opinion that these statements were not permitted , but that it was not until that time , when he was given the jurisdiction to the court ' s lawyers to consider the Court ' s jurisdiction , and he had to rely on the case to enforce the laws of the courts of the courts to implement , such as the Court of | token_limit |
| Transformer word32 | Q1/Q2: token | 4 | Milan Pořádek , the fan whom Blythe admitted to shoving off the stage , testified on the third | stage of the Tour ' s final day of the stage . On October 8 , 2010 , she was interviewed by the British and Asian Broadcasting Company at Madison Square Garden in Los Angeles and then went on to become the first African television series to win the World Series . The network ' s network were broadcast in the United States on | token_limit |
| Transformer word32 | Q1/Q2: token | 5 | The rapid Allied defeat in the Pacific caused many Australians to fear that the Japanese would | not be seen as an effective target . These included the Japanese advance of the Japanese , while US forces remained neutral . | eos |
| Transformer word64 | Q1/Q2: token | 1 | In addition to the larger islets mentioned above there are various other isles and skerries around | the same tree . The main sequence of the tree is the location of the tree , but the only other being the object is to be discovered by a giant reed . The tree is in the tree to give a green tree . In the second , it is found in the tree , the tree is located near the tree stumps | token_limit |
| Transformer word64 | Q1/Q2: token | 2 | In the mid @-@ 2000s , German sect experts expressed concerns that Scientologists were becoming active in the | political climate of the country , and they did not know what the people would know . They were concerned about the situation . While investigating the incident , the media reported that the Scientology investigation was done by the American Civil Liberties Association to provide information about their cause . In May 2005 , the Supreme Court confirmed that the Scientology decision to | token_limit |
| Transformer word64 | Q1/Q2: token | 3 | The German Church of Scientology has repeatedly challenged the legality of this surveillance in court . In | the 1970s the organization was made a state @ - @ maintained basis for the Scientology . | eos |
| Transformer word64 | Q1/Q2: token | 4 | Milan Pořádek , the fan whom Blythe admitted to shoving off the stage , testified on the third | day of the match : " It ' s not the way you can get a bit and not just to get away when you want this , if they don ' t think they can ' t be just a lot of people , but I just don ' t want to know it . " | eos |
| Transformer word64 | Q1/Q2: token | 5 | The rapid Allied defeat in the Pacific caused many Australians to fear that the Japanese would | not be the most successful invasion of Japan for a few weeks . | eos |
| Transformer word128 | Q1/Q2: token | 1 | In addition to the larger islets mentioned above there are various other isles and skerries around | the world . | eos |
| Transformer word128 | Q3: từ | 1 | In addition to the larger islets mentioned above there are various other isles and skerries around | the world . | eos |
| Transformer word128 | Q1/Q2: token | 2 | In the mid @-@ 2000s , German sect experts expressed concerns that Scientologists were becoming active in the | movement , and that their organization was a member of the LDS Church . | eos |
| Transformer word128 | Q3: từ | 2 | In the mid @-@ 2000s , German sect experts expressed concerns that Scientologists were becoming active in the | movement , and that their organization was a member of the LDS Church . | eos |
| Transformer word128 | Q1/Q2: token | 3 | The German Church of Scientology has repeatedly challenged the legality of this surveillance in court . In | the 1980s , several of the Church ' s members were convicted of conspiracy charges . The Church of Scientology has described the church ' s " religious convictions " as " a landmark . | eos |
| Transformer word128 | Q3: từ | 3 | The German Church of Scientology has repeatedly challenged the legality of this surveillance in court . In | the 1980s , several of the Church ' s members were convicted of conspiracy charges . The Church of Scientology has described the church ' s " religious convictions " as " a landmark . | eos |
| Transformer word128 | Q1/Q2: token | 4 | Milan Pořádek , the fan whom Blythe admitted to shoving off the stage , testified on the third | stage of the Giro that would have been at least a second stage , with the winner remaining at the stage , finishing his place , a second stage with the win . The final stage was held at the Giro di San Paolo on the stage and finished the stage . The next stage , the Giro was finished in stages , at | token_limit |
| Transformer word128 | Q3: từ | 4 | Milan Pořádek , the fan whom Blythe admitted to shoving off the stage , testified on the third | stage of the Giro that would have been at least a second stage , with the winner remaining at the stage , finishing his place , a second stage with the win . The final stage | word_budget |
| Transformer word128 | Q1/Q2: token | 5 | The rapid Allied defeat in the Pacific caused many Australians to fear that the Japanese would | not be the first Japanese attack on Japanese islands in the Philippines . The Japanese ships were relieved by the Japanese Japanese fleet in the Battle of Leyte , and the Japanese forces would not be able to reach Vladivostok on the same day . The Japanese force was able to break up the Japanese attack and destroy Japanese shipping . Japanese forces , | token_limit |
| Transformer word128 | Q3: từ | 5 | The rapid Allied defeat in the Pacific caused many Australians to fear that the Japanese would | not be the first Japanese attack on Japanese islands in the Philippines . The Japanese ships were relieved by the Japanese Japanese fleet in the Battle of Leyte , and the Japanese forces would | word_budget |
| Transformer subword128 | Q3: từ | 1 | In addition to the larger islets mentioned above there are various other isles and skerries around |  the world . | eos |
| Transformer subword128 | Q3: từ | 2 | In the mid @-@ 2000s , German sect experts expressed concerns that Scientologists were becoming active in the |  U.S. and the U.S. Department of Environment , and the U.S. Department of Environmental Protection and Environmental Protection , and the Protection of Environmental Protection . In 2007 , the U.S. Department | word_budget |
| Transformer subword128 | Q3: từ | 3 | The German Church of Scientology has repeatedly challenged the legality of this surveillance in court . In |  the aftermath of the war , the Court held a meeting on the grounds that it was not a member of Church of Scientology , but the Supreme Court stated that the Church of | word_budget |
| Transformer subword128 | Q3: từ | 4 | Milan Pořádek , the fan whom Blythe admitted to shoving off the stage , testified on the third |  stage of the race in his final stage of a second stage , but she was able to continue to climb to a point on . On stage 14 March , another group was held | word_budget |
| Transformer subword128 | Q3: từ | 5 | The rapid Allied defeat in the Pacific caused many Australians to fear that the Japanese would |  not be captured . The Australians were unable to take their positions and the Australians were able to push the Australians away from their positions . In response to the Australians ' advance , the Australians | word_budget |

## Biểu đồ

![q1_architecture](figures/q1_architecture.png)

![q2_context](figures/q2_context.png)

![q2_context_ablation](figures/q2_context_ablation.png)

## Giới hạn và phần chưa đánh giá

- NLL/PPL chấm vị trí cuối mỗi cửa sổ, không phải PPL block trong CSV train cũ. PAD bị loại; EOS và UNK được chấm; accuracy không UNK là cột riêng.
- Q1/Q2 dùng cùng target đủ 128 lịch sử, lấy mẫu không hoàn lại theo seed nếu có giới hạn. Cửa sổ có thể qua EOS như train; positional encoding bắt đầu 0 mỗi cửa sổ.
- CNN receptive field 15; LSTM reset h,c mỗi forward. Kiến trúc được đối chiếu strict state_dict và số tham số; heads=4, dropout=.2, max position=256, dilations=(1,2,4) theo source hiện tại, không có manifest của từng lần train để xác minh độc lập.
- Khác batch size, epoch và máy train; chỉ một checkpoint/setting. Không kết luận nhân quả hay ý nghĩa thống kê từ chênh lệch nhỏ. Thời gian train cũ không được dùng xếp hạng tốc độ.
- Benchmark FP32, warm-up, CUDA synchronize, cùng batch; forward token/s đếm B×T output, không phải số target cuối cửa sổ. Peak là tổng memory allocated gồm model/input/output, không phải toàn VRAM hay peak train. CPU trả N/A.
- Generation latency Q1: batch=1, greedy, cửa sổ cố định, không dừng EOS; không cache/state. Q3: sampling, dừng EOS/budget; median thời gian lặp cùng seed trên từng prompt, cộng số từ/byte chia tổng median thời gian. Q3 loop gồm forward, sampling, append và decode; loại encode/H2D prompt. Chỉ forward được báo riêng; đồng bộ từng bước có overhead.
- Từ là regex lexical \w+(?:['’]\w+)*, gồm chữ/số/underscore, không gồm dấu câu; áp dụng như nhau trên raw và continuation. UNK rate loại EOS. Coverage đếm từ hoàn chỉnh trong cửa sổ đủ 128 token, không chồng lấp và không qua dòng. Các tokenizer có tập cửa sổ coverage khác nhau.
- Word decode chèn khoảng trắng giữa regex token; byte/s phản ánh văn bản được hiển thị, không phải khôi phục byte nguyên gốc. Không so token PPL/accuracy word với BPE; không tính BPB/BPC trên word làm mất thông tin; chưa triển khai whole-word prediction accuracy.
- Prompt chọn trước từ validation, dùng cùng text/seed/decoding; số token prompt thực dùng có thể khác. Q3 sinh dư để xác nhận ranh giới từ rồi cắt theo budget, bỏ từ cuối chưa xác nhận khi chạm cap. Timing gồm cả phần sinh dư. EOS có thể không đạt budget. Tốc độ mẫu ngắn không thay thế benchmark dài.
- Ít UNK không chứng minh văn bản sinh tốt hơn. Lặp 4-gram là chỉ số phụ, cần đọc mẫu để nhận xét ngữ pháp, mạch lạc và liên quan. Không có nhận xét chất lượng thủ công tự động.

- Chưa triển khai whole-word prediction accuracy; không tính BPB/BPC.

- Transformer word64: history có 11 hàng, summary ghi 10 epoch; dùng summary để mô tả, cần đối chiếu lịch sử train nếu kết luận ngân sách.
