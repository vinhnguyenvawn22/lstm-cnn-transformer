"""Optional, local English-to-Vietnamese reading aid; not an evaluated LM."""
from collections import OrderedDict
import os
import threading

import torch

MODEL_ID = 'Helsinki-NLP/opus-mt-en-vi'
REVISION = '989c9fb9ec63987901022baf0182dcec3e149be6'


class TranslationUnavailable(Exception):
    pass


class Translator:
    def __init__(self):
        self.lock = threading.Lock()
        self.tokenizer = None
        self.model = None
        self.cache = OrderedDict()

    def load(self):
        if self.model is not None:
            return
        # Avoid importing TensorFlow/Flax merely to use this small PyTorch model.
        os.environ.setdefault('USE_TF', '0')
        os.environ.setdefault('USE_FLAX', '0')
        try:
            from transformers import MarianMTModel, MarianTokenizer
            tokenizer = MarianTokenizer.from_pretrained(MODEL_ID, revision=REVISION, local_files_only=True)
            model = MarianMTModel.from_pretrained(MODEL_ID, revision=REVISION, local_files_only=True).cpu().eval()
        except (ImportError, OSError) as exc:
            raise TranslationUnavailable('Bộ dịch chưa sẵn sàng trên máy này. Hãy hoàn tất cài đặt bộ dịch rồi thử lại.') from exc
        if '>>vie<<' not in tokenizer.supported_language_codes:
            raise TranslationUnavailable('Bộ dịch chưa có cấu hình tiếng Việt phù hợp.')
        self.tokenizer, self.model = tokenizer, model

    def split_text(self, text, budget=240):
        """Fit every source chunk without truncating the supplied English text."""
        def length(value):
            return len(self.tokenizer.encode('>>vie<< ' + value, add_special_tokens=True, verbose=False))
        remaining, chunks = text.strip(), []
        while remaining:
            if length(remaining) <= budget:
                chunks.append(remaining)
                break
            low, high, best = 1, len(remaining), 0
            while low <= high:
                mid = (low + high) // 2
                if length(remaining[:mid]) <= budget:
                    best, low = mid, mid + 1
                else:
                    high = mid - 1
            if not best:
                raise ValueError('Đoạn văn không thể chia thành các phần phù hợp để dịch.')
            boundary = max(remaining.rfind(' ', 0, best+1), remaining.rfind('\n', 0, best+1))
            end = boundary if boundary > 0 else best
            piece = remaining[:end].strip()
            if length(piece) > budget:
                end, piece = best, remaining[:best].strip()
            chunks.append(piece)
            remaining = remaining[end:].lstrip()
        return chunks

    @torch.inference_mode()
    def translate(self, text):
        text = text.strip()
        if not text:
            raise ValueError('Chưa có văn bản tiếng Anh để dịch.')
        if len(text) > 12000:
            raise ValueError('Đoạn văn quá dài để dịch. Hãy giảm độ dài câu mở đầu hoặc phần viết tiếp.')
        # Called under lock by the app. This also bounds lazy loading and CPU use.
        if text in self.cache:
            self.cache.move_to_end(text)
            return {**self.cache[text], 'cached': True}
        self.load()
        chunks = self.split_text(text)
        translations = []
        for chunk in chunks:
            encoded = self.tokenizer('>>vie<< ' + chunk, return_tensors='pt', truncation=False)
            output = self.model.generate(**encoded, max_new_tokens=480, num_beams=2, do_sample=False)
            if output.shape[-1] >= 481:
                # Never silently present a length-limited fragment as a full translation.
                raise ValueError('Bản dịch vượt giới hạn độ dài. Hãy thử đoạn mở đầu hoặc phần viết tiếp ngắn hơn.')
            translations.append(self.tokenizer.decode(output[0], skip_special_tokens=True))
        result = {'source_text': text, 'translation': ' '.join(translations),
                  'model': MODEL_ID, 'direction': 'en-vi', 'chunks': len(chunks), 'cached': False}
        self.cache[text] = result
        while len(self.cache) > 64:
            self.cache.popitem(last=False)
        return result.copy()
