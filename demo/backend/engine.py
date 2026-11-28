"""Read-only experiment results and live inference for the presentation app."""
from __future__ import annotations

import csv
import copy
import logging
import os
import re
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from src.evaluation import Evaluation, NAMES, PATTERN, WORDS
from .translation import Translator

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / 'evaluation_results/20261109_115651_report_4e4b99fd'
MODELS = ('cnn_word_c64', 'lstm_word_c64', 'transformer_word_c64')
LEVELS = (8, 16, 32, 64, 128)
log = logging.getLogger(__name__)


def word_limited(text, limit):
    """Cap lexical words, preserving leading whitespace needed by BPE output."""
    matches = list(WORDS.finditer(text))
    if len(matches) > limit:
        text = text[:matches[limit-1].end()]
    return text.rstrip(), min(len(matches), limit), len(matches)


class BusyError(Exception):
    pass


class LanguageLab:
    def __init__(self, device=None):
        selected = device or os.environ.get('ARENA_DEVICE', 'auto')
        if selected == 'auto':
            selected = 'cuda' if torch.cuda.is_available() else 'cpu'
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        self.ev = Evaluation(ROOT, selected)
        self.models = {}
        self.lock = threading.Lock()
        self.jobs_lock = threading.RLock()
        self.jobs = {}
        self.translator = Translator()
        self.activity = 'ready'
        self.examples = self._examples()
        self.report = self._read_report()

    @contextmanager
    def compute(self):
        if not self.lock.acquire(blocking=False):
            raise BusyError('Máy đang suy luận. Hãy đợi yêu cầu hiện tại hoàn thành rồi thử lại.')
        try:
            yield
        finally:
            self.activity = 'ready'
            self.lock.release()

    def model(self, name):
        if name not in self.models:
            self.activity = 'loading:' + name
            self.models[name] = self.ev.load(name)
        self.activity = 'predicting:' + name
        return self.models[name]

    def health(self):
        device = self.ev.device
        return {'ready': True, 'device': str(device),
                'device_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
                'activity': self.activity, 'loaded': list(self.models),
                'models': [{'id': name, 'label': NAMES[name], 'kind': spec['kind'], 'context': spec['context']}
                           for name, spec in self.ev.specs.items()]}

    def _read_report(self):
        def read(filename, mapping):
            with (REPORT / filename).open(encoding='utf-8-sig', newline='') as f:
                rows = list(csv.DictReader(f))
            return [{key: (row[column] if key in ('model', 'tokenizer') else float(row[column]))
                     for key, column in mapping.items()} for row in rows]

        quality = {'model': 'Mô hình', 'nll': 'NLL ↓', 'ppl': 'PPL ↓',
                   'top1': 'Top-1 (%) ↑', 'top5': 'Top-5 (%) ↑'}
        return {
            'source': REPORT.name, 'targets': 251038,
            'architecture': read('q1_architecture.csv', {**quality, 'parameters': 'Tham số (triệu)',
                'generation_ms': 'Sinh (ms/token) ↓', 'forward_tps': 'Forward (token/s) ↑'}),
            'context': read('q2_context.csv', {**quality, 'context': 'Context'}),
            'ablation': read('q2_context_ablation.csv', {'context': 'Context', 'nll': 'NLL ↓',
                'ppl': 'PPL ↓', 'top1': 'Top-1 (%) ↑'}),
            'tokenization': read('q3_tokenization.csv', {'tokenizer': 'Tokenizer', 'tokens': 'Token (không EOS)',
                'unk': 'UNK (%) ↓', 'tokens_per_word': 'Token/từ', 'coverage': 'Từ hoàn chỉnh/128 token'}),
            'examples': [{'id': i, 'label': f'Ngữ cảnh validation {i+1}',
                          'prefix': self.ev.decode(e['prefix'][-64:], 'word')}
                         for i, e in enumerate(self.examples)],
        }

    def _examples(self):
        # One target per distinct validation line, seed 42; no performance-based selection.
        ids = self.ev.tokens('word', 'valid')
        bounds = np.r_[-1, np.flatnonzero(ids == self.ev.configs['word']['eos_id'])]
        rng = np.random.default_rng(42)
        result = []
        for line in rng.permutation(len(bounds)-1):
            start, end = int(bounds[line])+1, int(bounds[line+1])
            candidates = [p for p in range(start+128, end)
                          if int(ids[p]) > 2 and re.fullmatch(r"[A-Za-z][A-Za-z'’]{2,}", self.ev.inverse[int(ids[p])])]
            if candidates:
                pos = int(rng.choice(candidates))
                result.append({'prefix': list(map(int, ids[pos-128:pos])),
                               'target': int(ids[pos]), 'position': pos})
            if len(result) == 3:
                return result
        raise ValueError('Không có đủ ví dụ validation để trình diễn.')

    @torch.inference_mode()
    def predict(self, name, prefix, target=None, context=None):
        spec = self.ev.specs[name]
        length = context or spec['context']
        input_ids = prefix[-length:]
        if not input_ids:
            raise ValueError('Nội dung cần có ít nhất một token.')
        x = torch.tensor([input_ids], dtype=torch.long, device=self.ev.device)
        probabilities = self.model(name)(x)[0,-1].float().softmax(-1).cpu()
        values, indices = probabilities.topk(5)
        def token(i):
            return self.ev.inverse[i] if spec['kind'] == 'word' else self.ev.bpe.id_to_token(i)
        top = [{'id': int(i), 'token': token(int(i)), 'probability': float(p)}
               for p, i in zip(values, indices)]
        result = {'model': name, 'label': NAMES[name], 'kind': spec['kind'], 'context_limit': length,
                  'input_tokens': len(input_ids), 'total_tokens': len(prefix), 'top': top,
                  'winner': top[0], 'input_ids': input_ids,
                  'input_pieces': [token(i) for i in input_ids],
                  'unknown': input_ids.count(self.ev.configs[spec['kind']]['unk_id'])}
        if target is not None:
            result.update(target_probability=float(probabilities[target]),
                          target_rank=int((probabilities > probabilities[target]).sum()) + 1,
                          correct=top[0]['id'] == target)
        return result

    def predict_text(self, text, names):
        text = text.strip()
        if not text:
            raise ValueError('Hãy nhập một câu hoặc đoạn mở đầu tiếng Anh.')
        self.validate_names(names)
        with self.compute():
            encoded = {kind: self.ev.encode(text, kind) for kind in {self.ev.specs[n]['kind'] for n in names}}
            return {'text': text, 'predictions': [self.predict(n, encoded[self.ev.specs[n]['kind']]) for n in names]}

    def validate_names(self, names):
        if not names or len(names) != len(set(names)) or any(n not in self.ev.specs for n in names):
            raise ValueError('Hãy chọn các mô hình hợp lệ, không trùng nhau.')

    def start_generation(self, text, names, max_words):
        text = text.strip()
        if not text:
            raise ValueError('Hãy nhập một câu hoặc đoạn mở đầu tiếng Anh.')
        self.validate_names(names)
        if not isinstance(max_words, int) or not 1 <= max_words <= 100:
            raise ValueError('Số từ viết tiếp cần nằm trong khoảng 1–100.')
        encoded = {kind: self.ev.encode(text, kind) for kind in {self.ev.specs[n]['kind'] for n in names}}
        if any(not ids for ids in encoded.values()):
            raise ValueError('Nội dung cần có ít nhất một token.')
        if not self.lock.acquire(blocking=False):
            raise BusyError('Máy đang suy luận. Hãy chờ hoặc dừng lượt viết tiếp hiện tại.')
        jid = uuid.uuid4().hex
        job = {'id': jid, 'text': text, 'max_words': max_words, 'status': 'running', 'error': None,
               'seed': 42, 'temperature': .8, 'top_k': 20, 'created': time.monotonic(),
               'cancel': threading.Event(), 'outputs': [
                   {'model': name, 'label': NAMES[name], 'kind': self.ev.specs[name]['kind'],
                    'text': '', 'words': 0, 'tokens': 0, 'status': 'waiting', 'reason': None,
                    'prediction': None} for name in names]}
        with self.jobs_lock:
            # Keep only recent presentation results in RAM; never write prompts to disk.
            self.jobs = {k:v for k,v in self.jobs.items() if time.monotonic()-v['created'] < 7200}
            while len(self.jobs) >= 32:
                self.jobs.pop(next(iter(self.jobs)))
            self.jobs[jid] = job
        try:
            threading.Thread(target=self._generate, args=(job, encoded), daemon=True).start()
        except Exception:
            self.lock.release()
            with self.jobs_lock:
                self.jobs.pop(jid, None)
            raise
        return self.generation(jid)

    @torch.inference_mode()
    def _generate(self, job, encoded):
        cancel = job['cancel']
        deadline = time.monotonic() + 90
        try:
            for entry in job['outputs']:
                if cancel.is_set() or time.monotonic() >= deadline:
                    break
                spec = self.ev.specs[entry['model']]
                kind, context = spec['kind'], spec['context']
                with self.jobs_lock:
                    entry['status'] = 'loading'
                model = self.model(entry['model'])
                if cancel.is_set() or time.monotonic() >= deadline:
                    break
                prediction = self.predict(entry['model'], encoded[kind])
                with self.jobs_lock:
                    entry.update(status='running', prediction=prediction)
                history = encoded[kind][-context:]
                produced = []
                generator = torch.Generator(device=self.ev.device).manual_seed(job['seed'])
                cfg = self.ev.configs[kind]
                reason = 'token_limit'
                # A bounded loop also handles punctuation-only or pathological BPE outputs.
                for _ in range(min(1024, max(64, job['max_words'] * 12 + 32))):
                    if cancel.is_set():
                        reason = 'cancelled'
                        break
                    if time.monotonic() >= deadline:
                        reason = 'timeout'
                        break
                    x = torch.tensor([history], dtype=torch.long, device=self.ev.device)
                    logits = model(x)[0,-1].float().clone()
                    logits[cfg['pad_id']] = logits[cfg['unk_id']] = -torch.inf
                    values, indices = (logits / job['temperature']).topk(job['top_k'])
                    selected = int(indices[torch.multinomial(values.softmax(-1), 1, generator=generator)].item())
                    if selected == cfg['eos_id']:
                        reason = 'eos'
                        break
                    produced.append(selected)
                    history = (history + [selected])[-context:]
                    decoded = self.ev.decode(produced, kind)
                    display, words, observed = word_limited(decoded, job['max_words'])
                    with self.jobs_lock:
                        entry.update(text=display, words=words, tokens=len(produced))
                    # Word tokens are complete. BPE needs a following lexical word
                    # to confirm the final requested word wasn't just its first piece.
                    reached_limit = observed >= job['max_words'] if kind == 'word' else observed > job['max_words']
                    if reached_limit:
                        reason = 'word_limit'
                        break
                with self.jobs_lock:
                    entry.update(status='cancelled' if reason == 'cancelled' else 'done', reason=reason)
            with self.jobs_lock:
                for entry in job['outputs']:
                    if entry['status'] in ('waiting', 'loading'):
                        entry.update(status='cancelled' if cancel.is_set() else 'done',
                                     reason='cancelled' if cancel.is_set() else 'timeout')
                job['status'] = 'cancelled' if cancel.is_set() else 'done'
        except Exception:
            log.exception('Generation failed')
            with self.jobs_lock:
                job.update(status='error', error='Không thể viết tiếp lúc này. Hãy thử lại với đoạn mở đầu ngắn hơn.')
                for entry in job['outputs']:
                    if entry['status'] in ('waiting', 'loading', 'running'):
                        entry.update(status='error', reason='error')
        finally:
            self.activity = 'ready'
            self.lock.release()

    def generation(self, jid):
        with self.jobs_lock:
            if jid not in self.jobs:
                raise ValueError('Kết quả viết tiếp đã hết hạn. Hãy chạy lại.')
            return copy.deepcopy({k:v for k,v in self.jobs[jid].items() if k not in ('cancel','created')})

    def cancel_generation(self, jid):
        with self.jobs_lock:
            if jid not in self.jobs:
                raise ValueError('Lượt viết tiếp đã hết hạn.')
            job = self.jobs[jid]
            if job['status'] in ('running','stopping'):
                job['cancel'].set()
                job['status'] = 'stopping'
            return self.generation(jid)

    def translate_generation(self, jid, name):
        with self.jobs_lock:
            if jid not in self.jobs:
                raise ValueError('Kết quả viết tiếp đã hết hạn. Hãy tạo lại trước khi dịch.')
            job = self.jobs[jid]
            entry = next((o for o in job['outputs'] if o['model'] == name), None)
            if entry is None:
                raise ValueError('Không tìm thấy kết quả mô hình cần dịch.')
            if entry['status'] not in ('done','cancelled') or not entry['text'].strip():
                raise ValueError('Hãy đợi mô hình hoàn thành hoặc dừng viết tiếp trước khi dịch.')
            # Translate exactly what is shown, including the opening for context.
            source = job['text'] + (' ' if entry['kind'] == 'word' else '') + entry['text']
        if not self.translator.lock.acquire(blocking=False):
            raise BusyError('Bộ dịch đang xử lý một đoạn khác. Hãy đợi một chút rồi thử lại.')
        try:
            return self.translator.translate(source)
        finally:
            self.translator.lock.release()

    def compare_example(self, section, index):
        if not 0 <= index < len(self.examples):
            raise ValueError('Ví dụ không hợp lệ.')
        item = self.examples[index]
        with self.compute():
            if section == 'architecture':
                prefix = item['prefix'][-64:]
                predictions = [self.predict(n, prefix, item['target']) for n in MODELS]
            else:
                prefix = item['prefix']
                predictions = [self.predict('transformer_word_c128', prefix, item['target'], context=c) for c in LEVELS]
            return {'section': section, 'example': index, 'prefix': self.ev.decode(prefix, 'word'),
                    'prefix_tokens': [self.ev.inverse[i] for i in prefix],
                    'target': self.ev.inverse[item['target']], 'predictions': predictions,
                    'source': 'WikiText-103 · validation · seed 42 · suy luận trực tiếp'}

    def tokenize(self, text):
        text = text.strip()
        if not text:
            raise ValueError('Hãy nhập một câu tiếng Anh.')
        output = {'text': text, 'results': []}
        lexical = [m.span() for m in WORDS.finditer(text)]
        for kind in ('word', 'bpe'):
            if kind == 'word':
                spans = [m.span() for m in PATTERN.finditer(text)]
                ids = self.ev.encode(text, kind)
                tokens = [self.ev.inverse[i] for i in ids]
            else:
                enc = self.ev.bpe.encode(text, add_special_tokens=False)
                ids, spans, tokens = enc.ids, enc.offsets, enc.tokens
            end = spans[min(127, len(spans)-1)][1] if spans else 0
            unknown = self.ev.configs[kind]['unk_id']
            output['results'].append({'kind': kind, 'count': len(ids), 'unknown': ids.count(unknown),
                'coverage_end': end, 'coverage_words': sum(b <= end for a, b in lexical),
                'budget_full': len(ids) >= 128,
                'tokens': [{'id': i, 'token': t, 'start': int(a), 'end': int(b),
                            'original': text[a:b], 'unknown': i == unknown}
                           for i, t, (a, b) in zip(ids, tokens, spans)]})
        return output
