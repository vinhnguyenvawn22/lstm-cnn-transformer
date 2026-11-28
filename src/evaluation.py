"""Read-only checkpoint evaluation used by evaluation.ipynb (no training)."""
from pathlib import Path
import gc
import hashlib
import json
import math
import re
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from tqdm.auto import tqdm
from src.models.cnn import CNNLanguageModel
from src.models.lstm import LSTMLanguageModel
from src.models.transformer import TransformerLanguageModel

PATTERN = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]", re.UNICODE)
WORDS = re.compile(r"\w+(?:['’]\w+)*", re.UNICODE)
NAMES = {
    'cnn_word_c64': 'CNN word64', 'lstm_word_c64': 'LSTM word64',
    'transformer_word_c32': 'Transformer word32',
    'transformer_word_c64': 'Transformer word64',
    'transformer_word_c128': 'Transformer word128',
    'transformer_subword_c128': 'Transformer subword128',
}


def clean_text(text):
    text = text.strip()
    text = re.sub(r"^\s*=+\s*(.*?)\s*=+\s*$", r"\1", text)
    return re.sub(r"\s+", " ", text)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


class Evaluation:
    def __init__(self, root, device):
        self.root, self.device = Path(root), torch.device(device)
        self.data = self.root / 'data/processed'
        self.vocab = json.loads((self.data / 'word2idx.json').read_text(encoding='utf-8'))
        self.inverse = {v: k for k, v in self.vocab.items()}
        tokenizer_path = self.data / 'bpe/tokenizer.json'
        self.tokenizer_compatibility = 'native'
        try:
            self.bpe = Tokenizer.from_file(str(tokenizer_path))
        except Exception:
            # tokenizers 0.13 expects string merges; newer versions save pairs.
            content = json.loads(tokenizer_path.read_text(encoding='utf-8'))
            merges = content['model']['merges']
            if not all(isinstance(pair, list) and len(pair) == 2 for pair in merges):
                raise
            if content['model'].get('ignore_merges', False):
                raise ValueError('Upgrade tokenizers: ignore_merges=True is unsupported by legacy loader')
            content['model']['merges'] = [' '.join(pair) for pair in merges]
            self.bpe = Tokenizer.from_str(json.dumps(content))
            self.tokenizer_compatibility = 'pair merges converted in memory for legacy tokenizers; verify against saved IDs'
        self.configs = {k: json.loads((p / 'config.json').read_text(encoding='utf-8'))
                        for k, p in [('word', self.data), ('bpe', self.data / 'bpe')]}
        for kind in self.configs:
            actual_size = len(self.vocab) if kind == 'word' else self.bpe.get_vocab_size()
            if actual_size != int(self.configs[kind]['vocab_size']):
                raise ValueError(f'Vocabulary/config mismatch: {kind}')
            for name in ['pad', 'unk', 'eos']:
                actual = self.vocab[f'<{name}>'] if kind == 'word' else self.bpe.token_to_id(f'<{name}>')
                assert actual == self.configs[kind][f'{name}_id']
        self.specs = {}
        for arch, experiment, kind, context in [
            ('cnn', 'word_c64', 'word', 64), ('lstm', 'word_c64', 'word', 64),
            ('transformer', 'word_c32', 'word', 32),
            ('transformer', 'word_c64', 'word', 64),
            ('transformer', 'word_c128', 'word', 128),
            ('transformer', 'subword_c128', 'bpe', 128)]:
            name = f'{arch}_{experiment}'
            summary = pd.read_csv(self.root / 'results' / arch / experiment / 'summary.csv').iloc[0].to_dict()
            assert int(summary['context_length']) == context
            self.specs[name] = dict(arch=arch, experiment=experiment, kind=kind, context=context,
                                    path=self.root / 'checkpoints' / arch / experiment / 'best_model.pt',
                                    training=summary)

    def load(self, name):
        s = self.specs[name]
        state = torch.load(s['path'], map_location='cpu', weights_only=True)
        vocab, dim = state['embedding.embedding.weight'].shape
        assert vocab == (len(self.vocab) if s['kind'] == 'word' else self.bpe.get_vocab_size())
        if s['arch'] == 'cnn':
            model = CNNLanguageModel(vocab, dim, state['fc.weight'].shape[1],
                                     kernel_size=3, dilations=(1, 2, 4), dropout=0.2)
        elif s['arch'] == 'lstm':
            model = LSTMLanguageModel(vocab, dim, state['fc.weight'].shape[1], num_layers=2, dropout=0.2)
        else:
            model = TransformerLanguageModel(vocab, dim, num_heads=4, num_layers=2,
                                             ffn_dim=1024, dropout=0.2, max_seq_len=256)
        model.load_state_dict(state, strict=True)
        assert sum(p.numel() for p in model.parameters()) == int(s['training']['parameters'])
        return model.to(self.device).eval()

    def tokens(self, kind='word', split='test'):
        directory = self.data if kind == 'word' else self.data / 'bpe'
        if (directory / f'{split}.npy').exists():
            return np.load(directory / f'{split}.npy', mmap_mode='r')
        return np.asarray(torch.load(directory / f'{split}.pt', weights_only=True, map_location='cpu'), dtype=np.int64)

    def encode(self, text, kind):
        return ([self.vocab.get(w, self.vocab['<unk>']) for w in PATTERN.findall(text)]
                if kind == 'word' else self.bpe.encode(text, add_special_tokens=False).ids)

    def decode(self, ids, kind):
        if kind == 'bpe':
            return self.bpe.decode(ids, skip_special_tokens=True)
        return ' '.join(self.inverse[i] for i in ids)

    def sync(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    def release(self):
        """Call after deleting model references in the caller."""
        gc.collect()
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()


def target_positions(tokens, limit, seed, minimum=128):
    if limit is not None and (not isinstance(limit, int) or limit <= 0):
        raise ValueError('Target limit must be a positive integer or None')
    positions = np.arange(minimum, len(tokens), dtype=np.int64)
    if limit is not None and len(positions) > limit:
        positions = np.sort(np.random.default_rng(seed).choice(positions, limit, replace=False))
    assert len(positions) and len(np.unique(positions)) == len(positions)
    return positions


@torch.inference_mode()
def score(ev, model, tokens, positions, context, batch_size, kind='word', progress=True):
    """One final-position prediction per target; no target appears in its input."""
    if context < 1 or batch_size < 1:
        raise ValueError('Context and batch size must be positive')
    model.eval()
    assert min(positions) >= context and max(positions) < len(tokens)
    assert len(np.unique(positions)) == len(positions)
    cfg = ev.configs[kind]
    n = known_n = correct1 = correct5 = known1 = known5 = 0
    loss_sum = 0.0
    for offset in tqdm(range(0, len(positions), batch_size), desc=f'Chấm context={context}',
                       disable=not progress, leave=False):
        p = positions[offset:offset + batch_size]
        x = torch.tensor(np.stack([tokens[t-context:t] for t in p]), dtype=torch.long, device=ev.device)
        y = torch.tensor(np.asarray(tokens[p]).copy(), dtype=torch.long, device=ev.device)
        logits = model(x)[:, -1, :]
        keep = y != cfg['pad_id']
        logits, y = logits[keep], y[keep]
        if not y.numel():
            continue
        loss_sum += F.cross_entropy(logits, y, reduction='none').double().sum().item()
        top = logits.topk(min(5, logits.shape[-1]), dim=-1).indices
        hit1, hit5 = top[:, 0] == y, (top == y[:, None]).any(dim=-1)
        known = y != cfg['unk_id']
        n += y.numel()
        known_n += known.sum().item()
        correct1 += hit1.sum().item()
        correct5 += hit5.sum().item()
        known1 += (hit1 & known).sum().item()
        known5 += (hit5 & known).sum().item()
    if not n:
        raise ValueError('No non-PAD targets')
    return dict(n_targets=n, n_nonunk_targets=known_n, nll=loss_sum/n, ppl=math.exp(loss_sum/n),
                top1=correct1/n, top5=correct5/n,
                top1_nonunk=known1/known_n if known_n else np.nan,
                top5_nonunk=known5/known_n if known_n else np.nan, context=context)


@torch.inference_mode()
def benchmark(ev, model, tokens, context, batch_size=4, repeats=5, warmup=2, steps=16):
    """FP32, no KV/state cache, H2D and tokenization excluded."""
    if min(context, batch_size, repeats, warmup, steps) < 1:
        raise ValueError('Benchmark sizes/repeats/warmup must be positive')
    model.eval()
    x = torch.tensor(np.stack([tokens[i:i+context] for i in range(batch_size)]),
                     dtype=torch.long, device=ev.device)
    for _ in range(warmup):
        out = model(x)
        del out
    ev.sync()
    if ev.device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(ev.device)
    times = []
    for _ in range(repeats):
        ev.sync()
        start = time.perf_counter()
        out = model(x)
        ev.sync()
        times.append(time.perf_counter()-start)
        del out
    peak = torch.cuda.max_memory_allocated(ev.device)/2**20 if ev.device.type == 'cuda' else np.nan
    # Warm up the batch=1 autoregressive path separately.
    history = x[:1].clone()
    for _ in range(warmup):
        nxt = model(history)[:, -1].argmax(-1, keepdim=True)
        history = torch.cat([history[:, 1:], nxt], dim=1)
    ev.sync()
    generation = []
    for _ in range(repeats):
        # Fixed context length at each step: append and evict oldest token.
        history = x[:1].clone()
        ev.sync()
        start = time.perf_counter()
        for _ in range(steps):
            nxt = model(history)[:, -1].argmax(-1, keepdim=True)
            history = torch.cat([history[:, 1:], nxt], dim=1)
        ev.sync()
        generation.append((time.perf_counter()-start)*1000/steps)
    return dict(forward_tokens_per_second=batch_size*context/np.median(times),
                forward_ms_median=1000*np.median(times), forward_ms_p25=1000*np.quantile(times, .25),
                forward_ms_p75=1000*np.quantile(times, .75), generation_ms_per_token=np.median(generation),
                peak_forward_gpu_mib=peak, benchmark_batch_size=batch_size, benchmark_repeats=repeats,
                generation_steps=steps, precision='float32', cache='none; full forward; LSTM state reset',
                timing_scope='device-resident forward; generation includes argmax+append; excludes tokenization/H2D')


def raw_lines(root, split, allow_download=False):
    """Local JSONL first; then HF Arrow cache; network only if explicitly enabled."""
    local = Path(root) / 'data/raw' / f'{split}.jsonl'
    if local.exists():
        texts = [json.loads(s)['text'] for s in local.read_text(encoding='utf-8').splitlines() if s.strip()]
        source = str(local)
    else:
        from datasets import Dataset, config
        cached = sorted((Path(config.HF_DATASETS_CACHE) / 'Salesforce___wikitext' / 'wikitext-103-raw-v1').glob(f'**/wikitext-{split}.arrow'))
        if len(cached) == 1:
            texts = Dataset.from_file(str(cached[0]))['text']
            source = str(cached[0])
        elif allow_download:
            from datasets import load_dataset
            data = load_dataset('Salesforce/wikitext', 'wikitext-103-raw-v1', split=split)
            texts, source = data['text'], 'Salesforce/wikitext:wikitext-103-raw-v1'
        else:
            raise FileNotFoundError(f'Raw {split}: cache absent/ambiguous. Provide data/raw/{split}.jsonl '
                                    '(one JSON object with text per original row), or set ALLOW_DOWNLOAD=True.')
    cleaned = [clean_text(t) for t in texts]
    return [t for t in cleaned if t], source


def verify_raw(ev, lines, split, progress=True):
    """Full ID equality also checks cleaning, order, tokenizer and EOS policy."""
    for kind in ['word', 'bpe']:
        encoded = []
        for line in tqdm(lines, desc=f'Xác minh {split}/{kind}', disable=not progress, leave=False):
            encoded.extend(ev.encode(line, kind))
            encoded.append(ev.configs[kind]['eos_id'])
        actual = ev.tokens(kind, 'valid' if split == 'validation' else split)
        if not np.array_equal(np.asarray(encoded), actual):
            raise ValueError(f'Raw {split} does not reproduce saved {kind} IDs. Stop raw-text comparisons.')


def tokenization_table(ev, lines, progress=True):
    rows = []
    # Same lexical-word definition for raw text and decoded continuations.
    # Punctuation is a word-model token but is not a lexical word. EOS excluded.
    words = sum(len(WORDS.findall(t)) for t in lines)
    if words == 0:
        raise ValueError('No lexical words in selected raw text')
    byte_count = sum(len(t.encode('utf-8')) for t in lines)
    for kind in ['word', 'bpe']:
        count = unknown = 0
        coverage = []
        for line in tqdm(lines, desc=f'Tokenizer {kind}', disable=not progress, leave=False):
            ids = ev.encode(line, kind)
            count += len(ids)
            unknown += ids.count(ev.configs[kind]['unk_id'])
            spans = [m.span() for m in WORDS.finditer(line)]
            if kind == 'word':
                offsets = [m.span() for m in PATTERN.finditer(line)]
            else:
                offsets = ev.bpe.encode(line, add_special_tokens=False).offsets
            for start in range(0, len(ids)-127, 128):
                left, right = offsets[start][0], offsets[start+127][1]
                coverage.append(sum(a >= left and b <= right for a, b in spans))
        rows.append(dict(tokenizer=kind, clean_lines=len(lines), text_tokens=count,
                         unk_tokens=unknown, unk_rate=unknown/count, lexical_words=words,
                         tokens_per_word=count/words, utf8_bytes=byte_count, bytes_per_token=byte_count/count,
                         mean_complete_words_per_128_tokens=np.mean(coverage) if coverage else np.nan,
                         coverage_windows=len(coverage), eos_in_denominator=False,
                         coverage_policy='disjoint full 128-token windows within each cleaned line'))
    return pd.DataFrame(rows)


@torch.inference_mode()
def generate(ev, model, prompt, kind, context, seed, max_tokens=64, word_budget=None,
             temperature=.8, top_k=20):
    if context < 1 or max_tokens < 1 or temperature <= 0 or top_k < 1:
        raise ValueError('Invalid generation configuration')
    if word_budget is not None and word_budget < 1:
        raise ValueError('Word budget must be positive')
    model.eval()
    encode_start = time.perf_counter()
    encoded = ev.encode(prompt, kind)
    encode_seconds = time.perf_counter() - encode_start
    history = torch.tensor([encoded[-context:]], dtype=torch.long, device=ev.device)
    if history.shape[1] == 0:
        raise ValueError('Empty prompt')
    rng = torch.Generator(device=ev.device).manual_seed(seed)
    produced = []
    model_seconds = 0.0
    decode_seconds = 0.0
    ev.sync()
    start = time.perf_counter()
    stopped = 'token_limit'
    for _ in range(max_tokens):
        ev.sync()
        forward_start = time.perf_counter()
        logits = model(history[:, -context:])[:, -1, :].clone()
        ev.sync()
        model_seconds += time.perf_counter()-forward_start
        logits[:, [ev.configs[kind]['pad_id'], ev.configs[kind]['unk_id']]] = -torch.inf
        values, indices = (logits/temperature).topk(min(top_k, logits.shape[-1]-2), dim=-1)
        selected = torch.multinomial(values.softmax(-1), 1, generator=rng)
        nxt = indices.gather(-1, selected).item()
        if nxt == ev.configs[kind]['eos_id']:
            stopped = 'eos'
            break
        produced.append(nxt)
        history = torch.cat([history, torch.tensor([[nxt]], device=ev.device)], dim=1)[:, -context:]
        dstart = time.perf_counter()
        text = ev.decode(produced, kind)
        decode_seconds += time.perf_counter()-dstart
        # Require the next lexical word (or EOS) to confirm the last word's boundary.
        if word_budget and len(WORDS.findall(text)) > word_budget:
            stopped = 'word_budget'
            break
    dstart = time.perf_counter()
    text = ev.decode(produced, kind)
    if word_budget:
        matches = list(WORDS.finditer(text))
        complete = len(matches)
        # At a cap, the last BPE word may be partial. Apply the same conservative
        # boundary rule to both tokenizers and expose whether the budget was met.
        if (stopped == 'token_limit' and matches
                and text[matches[-1].end():] in ('', "'", '’')):
            complete -= 1
        keep = min(word_budget, complete)
        if keep == 0:
            text = ''
        elif len(matches) > keep:
            text = text[:matches[keep-1].end()]
    decode_seconds += time.perf_counter()-dstart
    ev.sync()
    elapsed = time.perf_counter()-start
    ws = WORDS.findall(text)
    fourgrams = list(zip(ws, ws[1:], ws[2:], ws[3:]))
    return dict(continuation=text, generated_tokens=len(produced), generated_words=len(ws),
                generated_bytes=len(text.encode('utf-8')), stop_reason=stopped,
                word_budget_met=(word_budget is None or len(ws) >= word_budget),
                repetition4=1-len(set(fourgrams))/len(fourgrams) if fourgrams else np.nan,
                prompt_tokens=len(encoded), prompt_tokens_used=min(len(encoded), context),
                prompt_encode_seconds=encode_seconds,
                model_seconds=model_seconds, decode_seconds=decode_seconds,
                generation_loop_seconds=elapsed, words_per_model_second=len(ws)/model_seconds,
                bytes_per_model_second=len(text.encode('utf-8'))/model_seconds,
                words_per_loop_second=len(ws)/elapsed,
                bytes_per_loop_second=len(text.encode('utf-8'))/elapsed)


def audit_checkpoints(ev, progress=True):
    rows = []
    for name, spec in tqdm(ev.specs.items(), desc='Kiểm tra 6 checkpoint', disable=not progress):
        if not spec['path'].is_file():
            raise FileNotFoundError(f'{NAMES[name]}: thiếu checkpoint {spec["path"]}')
        model = ev.load(name)
        tokens = ev.tokens(spec['kind'])
        if min(tokens) < 0 or max(tokens) >= ev.configs[spec['kind']]['vocab_size']:
            raise ValueError(f'Token IDs outside vocabulary: {name}')
        with torch.inference_mode():
            x = torch.tensor(np.asarray(tokens[:8]).copy()[None], dtype=torch.long, device=ev.device)
            assert model(x).shape == (1, 8, ev.configs[spec['kind']]['vocab_size'])
        history_path = ev.root / 'results' / spec['arch'] / spec['experiment'] / 'history.csv'
        history_rows = len(pd.read_csv(history_path)) if history_path.exists() else np.nan
        layers = model.cnn.layers if spec['arch'] == 'cnn' else (model.lstm.layers if spec['arch'] == 'lstm' else model.layers)
        rows.append(dict(name=name, tokenizer=spec['kind'], context=spec['context'],
                         parameters=sum(p.numel() for p in model.parameters()),
                         embedding_dim=model.embedding.embedding.embedding_dim, layers=len(layers),
                         heads=model.layers[0].attention.num_heads if spec['arch'] == 'transformer' else np.nan,
                         receptive_field=getattr(model, 'receptive_field', np.nan),
                         train_batch_size=spec['training']['batch_size'],
                         epochs=spec['training']['epochs_trained'], history_rows=history_rows,
                         checkpoint=str(spec['path'].relative_to(ev.root)),
                         checkpoint_sha256=digest(spec['path'])))
        del model, x
        ev.release()
    return pd.DataFrame(rows)


def choose_lines(lines, limit, seed):
    if limit is not None and limit <= 0:
        raise ValueError('Line limit must be positive or None')
    indices = np.arange(len(lines))
    if limit is not None and limit < len(indices):
        indices = np.sort(np.random.default_rng(seed).choice(indices, limit, replace=False))
    return indices


def choose_prompts(lines, count, seed):
    """Choose before generation, no selection based on generated quality."""
    eligible = [i for i, line in enumerate(lines) if len(WORDS.findall(line)) >= 40]
    if not eligible:
        raise ValueError('Validation has no lines with at least 40 lexical words')
    chosen = np.sort(np.random.default_rng(seed).choice(eligible, min(count, len(eligible)), replace=False))
    return [dict(prompt_id=j+1, line_index=int(i),
                 prompt=lines[i][:list(WORDS.finditer(lines[i]))[15].end()]) for j, i in enumerate(chosen)]


def generation_examples(ev, prompts, seed, token_budget=64, word_budget=32,
                        repeats=3, temperature=.8, top_k=20, progress=True):
    """Save one continuation per preselected prompt; aggregate timing repeats in memory."""
    rows, speed = [], []
    for name, spec in tqdm(ev.specs.items(), desc='Sinh minh họa', disable=not progress):
        model = ev.load(name)
        # Warm-up outside timed trials (same sampling path, tiny output).
        generate(ev, model, prompts[0]['prompt'], spec['kind'], spec['context'], seed,
                 max_tokens=2, temperature=temperature, top_k=top_k)
        modes = ['q1_q2_tokens'] if spec['kind'] == 'word' else []
        if name in ['transformer_word_c128', 'transformer_subword_c128']:
            modes.append('q3_words')
        totals = []
        for item in prompts:
            for budget in modes:
                word_limit = word_budget if budget == 'q3_words' else None
                trials = []
                for _ in range(repeats if word_limit else 1):
                    trials.append(generate(ev, model, item['prompt'], spec['kind'], spec['context'],
                                           seed + item['prompt_id'] - 1,
                                           max_tokens=word_budget*8 if word_limit else token_budget,
                                           word_budget=word_limit, temperature=temperature, top_k=top_k))
                first = trials[0]
                if any(t['continuation'] != first['continuation'] for t in trials):
                    raise RuntimeError(f'{name}: output changes across same-seed timing repeats')
                # Store only necessary example fields; no per-repeat files.
                rows.append(dict(name=name, budget=budget, **item, continuation=first['continuation'],
                                 generated_tokens=first['generated_tokens'], generated_words=first['generated_words'],
                                 stop_reason=first['stop_reason'], word_budget_met=first['word_budget_met'] if word_limit else np.nan,
                                 repetition4=first['repetition4'], prompt_tokens_used=first['prompt_tokens_used']))
                if word_limit:
                    totals.append(dict(words=first['generated_words'], bytes=first['generated_bytes'],
                                       loop=np.median([t['generation_loop_seconds'] for t in trials]),
                                       model=np.median([t['model_seconds'] for t in trials]),
                                       encode=np.median([t['prompt_encode_seconds'] for t in trials]),
                                       decode=np.median([t['decode_seconds'] for t in trials]),
                                       met=first['word_budget_met']))
        if totals:
            t = pd.DataFrame(totals)
            speed.append(dict(tokenizer=spec['kind'], generation_prompts=len(prompts),
                              generated_words=int(t.words.sum()), generated_bytes=int(t.bytes.sum()),
                              words_per_second=t.words.sum()/t.loop.sum(),
                              bytes_per_second=t.bytes.sum()/t.loop.sum(),
                              model_words_per_second=t.words.sum()/t.model.sum(),
                              encode_ms_per_prompt=1000*t.encode.mean(),
                              decode_ms_per_prompt=1000*t.decode.mean(),
                              budget_met_rate=t.met.mean(), timing_repeats=repeats))
        del model
        ev.release()
    return pd.DataFrame(rows), pd.DataFrame(speed)


# Compact report tables. CSV values retain full precision; formatting is display-only.
REPORT_COLUMNS = {
    'experiment_config': {
        'name': 'Mô hình', 'tokenizer': 'Tokenizer', 'context': 'Context train',
        'parameters_m': 'Tham số (triệu)', 'embedding_dim': 'Embedding dim', 'layers': 'Số lớp',
        'heads': 'Số head', 'receptive_field': 'CNN receptive field',
        'train_batch_size': 'Batch train', 'epochs': 'Epoch đã train', 'history_rows': 'Số hàng history',
        'checkpoint': 'Checkpoint', 'checkpoint_sha256': 'SHA256 checkpoint'},
    'q1_architecture': {
        'name': 'Mô hình', 'n_targets': 'Số target', 'n_nonunk_targets': 'Target không UNK',
        'nll': 'NLL ↓', 'ppl': 'PPL ↓', 'top1_pct': 'Top-1 (%) ↑', 'top5_pct': 'Top-5 (%) ↑',
        'top1_nonunk_pct': 'Top-1 không UNK (%) ↑', 'parameters_m': 'Tham số (triệu)',
        'forward_tokens_per_second': 'Forward (token/s) ↑', 'generation_ms_per_token': 'Sinh (ms/token) ↓',
        'peak_forward_gpu_mib': 'Peak GPU (MiB) ↓'},
    'q2_context': {
        'name': 'Mô hình', 'context': 'Context', 'n_targets': 'Số target', 'nll': 'NLL ↓', 'ppl': 'PPL ↓',
        'top1_pct': 'Top-1 (%) ↑', 'top5_pct': 'Top-5 (%) ↑',
        'forward_tokens_per_second': 'Forward (token/s) ↑', 'peak_forward_gpu_mib': 'Peak GPU (MiB) ↓'},
    'q2_context_ablation': {
        'context': 'Context', 'n_targets': 'Số target', 'nll': 'NLL ↓', 'ppl': 'PPL ↓',
        'top1_pct': 'Top-1 (%) ↑', 'nll_reduction_vs_8': 'Giảm NLL so với 8 ↑'},
    'q3_tokenization': {
        'tokenizer': 'Tokenizer', 'clean_lines': 'Số dòng test', 'lexical_words': 'Từ gốc (lexical)',
        'text_tokens': 'Token (không EOS)', 'unk_rate_pct': 'UNK (%) ↓',
        'tokens_per_word': 'Token/từ', 'mean_complete_words_per_128_tokens': 'Từ hoàn chỉnh/128 token',
        'coverage_windows': 'Số cửa sổ coverage', 'generation_prompts': 'Prompt validation',
        'words_per_second': 'Sinh (từ/s) ↑', 'bytes_per_second': 'Sinh (byte/s) ↑',
        'model_words_per_second': 'Chỉ forward (từ/s) ↑',
        'encode_ms_per_prompt': 'Encode (ms/prompt)', 'decode_ms_per_prompt': 'Decode (ms/prompt)',
        'budget_met_rate_pct': 'Đạt budget từ (%)'},
    'generation_examples': {
        'name': 'Mô hình', 'budget': 'Phép đánh giá', 'prompt_id': 'Prompt ID',
        'line_index': 'Dòng validation (0-based)', 'prompt': 'Prompt', 'continuation': 'Văn bản sinh',
        'prompt_tokens_used': 'Token prompt thực dùng', 'generated_tokens': 'Token đã sinh',
        'generated_words': 'Từ đầu ra', 'stop_reason': 'Lý do dừng',
        'word_budget_met': 'Đạt budget từ', 'repetition4_pct': 'Lặp 4-gram (%) ↓'},
}


def report_table(key, frame, compact=False):
    out = frame.copy()
    for col in ['top1', 'top5', 'top1_nonunk', 'unk_rate', 'budget_met_rate', 'repetition4']:
        if col in out:
            out[col + '_pct'] = out[col] * 100
    if 'parameters' in out:
        out['parameters_m'] = out['parameters'] / 1e6
    if 'name' in out:
        out['name'] = out['name'].map(NAMES).fillna(out['name'])
    if 'tokenizer' in out:
        out['tokenizer'] = out['tokenizer'].replace({'word': 'Word', 'bpe': 'BPE'})
    if 'budget' in out:
        out['budget'] = out['budget'].replace({'q1_q2_tokens': 'Q1/Q2: token', 'q3_words': 'Q3: từ'})
    mapping = REPORT_COLUMNS[key]
    out = out.reindex(columns=list(mapping)).rename(columns=mapping)
    if compact and key == 'experiment_config':
        out = out.drop(columns=['Checkpoint', 'SHA256 checkpoint'])
    return out


def styled_table(key, frame):
    out = report_table(key, frame, compact=True)
    styles = out.style.format(precision=3, na_rep='N/A')
    formats = {c: '{:,.2f}' for c in out.columns if any(s in c for s in ['(%)', '(triệu)', '(MiB)', '(ms/', '(token/s)', '(từ/s)', '(byte/s)', 'PPL'])}
    styles = styles.format(formats, na_rep='N/A')
    # Highlight only comparable quality measurements, not generation or tokenizer tradeoffs.
    if key in ['q1_architecture', 'q2_context', 'q2_context_ablation'] and not out.empty:
        for column in [c for c in out if c.startswith(('NLL', 'PPL', 'Top-1', 'Top-5'))]:
            if out[column].notna().any():
                fn = styles.highlight_min if '↓' in column else styles.highlight_max
                styles = fn(subset=[column], color='#e2f3e7')
    return styles


def make_figures(tables, mode):
    import matplotlib.pyplot as plt
    figures = {}
    suffix = ' — CHẠY THỬ' if mode == 'quick' else ''
    q1, q2, ab = (tables.get(k, pd.DataFrame()) for k in ['q1_architecture', 'q2_context', 'q2_context_ablation'])
    if not q1.empty:
        fig, axes = plt.subplots(2, 2, figsize=(11, 7))
        names = q1['name'].map(NAMES).str.replace(' word64', '', regex=False)
        for ax, col, title in zip(axes.flat,
                                  ['ppl', 'top1', 'forward_tokens_per_second', 'peak_forward_gpu_mib'],
                                  ['PPL ↓', 'Top-1 (%) ↑', 'Forward (token/s) ↑', 'Peak GPU (MiB) ↓']):
            values = q1[col] * (100 if col == 'top1' else 1)
            if values.notna().any():
                ax.bar(names, values, color=['#4878a8', '#59a14f', '#e29c45'])
                ax.grid(axis='y', alpha=.2)
            else:
                ax.text(.5, .5, 'N/A — đánh giá trên CPU', ha='center', transform=ax.transAxes)
            ax.set_title(title)
        fig.suptitle('Q1: Chất lượng và chi phí' + suffix)
        fig.tight_layout()
        figures['q1_architecture'] = fig
    if not q2.empty:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, col, label in zip(axes, ['ppl', 'top1'], ['PPL ↓', 'Top-1 (%) ↑']):
            ax.plot(q2.context, q2[col] * (100 if col == 'top1' else 1), 'o-')
            ax.set(xlabel='Context train/test', ylabel=label, xticks=[32, 64, 128])
            ax.grid(alpha=.2)
        fig.suptitle('Q2: Ba checkpoint; batch/epoch train khác nhau' + suffix)
        fig.tight_layout()
        figures['q2_context'] = fig
    if not ab.empty:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, col, label in zip(axes, ['nll', 'nll_reduction_vs_8'], ['NLL ↓', 'Giảm NLL so với context 8 ↑']):
            ax.plot(ab.context, ab[col], 'o-')
            ax.set(xlabel='Context lúc đánh giá', ylabel=label, xticks=[8, 16, 32, 64, 128])
            ax.grid(alpha=.2)
        fig.suptitle('Q2: Cùng checkpoint word128, cùng target' + suffix)
        fig.tight_layout()
        figures['q2_context_ablation'] = fig
    return figures


def _markdown(frame):
    """No optional tabulate dependency; escape text including generated Markdown."""
    if frame.empty:
        return '*Chưa có kết quả cho phần này.*'
    def value(x):
        if pd.isna(x):
            return 'N/A'
        if isinstance(x, (float, np.floating)):
            return f'{x:,.3f}'
        return str(x).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;').replace('|', '&#124;').replace('\n', '<br>').replace('\r', '')
    return '\n'.join(['| ' + ' | '.join(map(str, frame.columns)) + ' |',
                      '| ' + ' | '.join(['---'] * len(frame.columns)) + ' |'] +
                     ['| ' + ' | '.join(value(x) for x in row) + ' |' for row in frame.itertuples(index=False, name=None)])


LIMITATIONS = '''- NLL/PPL chấm vị trí cuối mỗi cửa sổ, không phải PPL block trong CSV train cũ. PAD bị loại; EOS và UNK được chấm; accuracy không UNK là cột riêng.
- Q1/Q2 dùng cùng target đủ 128 lịch sử, lấy mẫu không hoàn lại theo seed nếu có giới hạn. Cửa sổ có thể qua EOS như train; positional encoding bắt đầu 0 mỗi cửa sổ.
- CNN receptive field 15; LSTM reset h,c mỗi forward. Kiến trúc được đối chiếu strict state_dict và số tham số; heads=4, dropout=.2, max position=256, dilations=(1,2,4) theo source hiện tại, không có manifest của từng lần train để xác minh độc lập.
- Khác batch size, epoch và máy train; chỉ một checkpoint/setting. Không kết luận nhân quả hay ý nghĩa thống kê từ chênh lệch nhỏ. Thời gian train cũ không được dùng xếp hạng tốc độ.
- Benchmark FP32, warm-up, CUDA synchronize, cùng batch; forward token/s đếm B×T output, không phải số target cuối cửa sổ. Peak là tổng memory allocated gồm model/input/output, không phải toàn VRAM hay peak train. CPU trả N/A.
- Generation latency Q1: batch=1, greedy, cửa sổ cố định, không dừng EOS; không cache/state. Q3: sampling, dừng EOS/budget; median thời gian lặp cùng seed trên từng prompt, cộng số từ/byte chia tổng median thời gian. Q3 loop gồm forward, sampling, append và decode; loại encode/H2D prompt. Chỉ forward được báo riêng; đồng bộ từng bước có overhead.
- Từ là regex lexical \\w+(?:['’]\\w+)*, gồm chữ/số/underscore, không gồm dấu câu; áp dụng như nhau trên raw và continuation. UNK rate loại EOS. Coverage đếm từ hoàn chỉnh trong cửa sổ đủ 128 token, không chồng lấp và không qua dòng. Các tokenizer có tập cửa sổ coverage khác nhau.
- Word decode chèn khoảng trắng giữa regex token; byte/s phản ánh văn bản được hiển thị, không phải khôi phục byte nguyên gốc. Không so token PPL/accuracy word với BPE; không tính BPB/BPC trên word làm mất thông tin; chưa triển khai whole-word prediction accuracy.
- Prompt chọn trước từ validation, dùng cùng text/seed/decoding; số token prompt thực dùng có thể khác. Q3 sinh dư để xác nhận ranh giới từ rồi cắt theo budget, bỏ từ cuối chưa xác nhận khi chạm cap. Timing gồm cả phần sinh dư. EOS có thể không đạt budget. Tốc độ mẫu ngắn không thay thế benchmark dài.
- Ít UNK không chứng minh văn bản sinh tốt hơn. Lặp 4-gram là chỉ số phụ, cần đọc mẫu để nhận xét ngữ pháp, mạch lạc và liên quan. Không có nhận xét chất lượng thủ công tự động.'''


def render_report(tables, metadata, figure_names=()):
    quick = metadata['mode'] == 'quick'
    lines = ['# Kết quả đánh giá neural language modeling',
             '**CHẠY THỬ — không dùng để kết luận báo cáo.**' if quick else '**Đánh giá chính thức — phạm vi mẫu được ghi bên dưới.**',
             '## Cấu hình đánh giá', '```json', json.dumps(metadata, ensure_ascii=False, indent=2, default=str), '```']
    titles = {'experiment_config': 'Cấu hình các thí nghiệm', 'q1_architecture': 'Q1 — Kiến trúc',
              'q2_context': 'Q2 — Ba checkpoint', 'q2_context_ablation': 'Q2 — Cắt context cùng word128',
              'q3_tokenization': 'Q3 — Tokenization và tốc độ', 'generation_examples': 'Ví dụ sinh đã chọn trước'}
    for key, title in titles.items():
        frame = tables.get(key, pd.DataFrame())
        view = report_table(key, frame, compact=True)
        if key == 'generation_examples' and not frame.empty:
            view = view[['Mô hình', 'Phép đánh giá', 'Prompt ID', 'Prompt', 'Văn bản sinh', 'Lý do dừng']]
        lines += ['## ' + title, _markdown(view)]
        if quick or frame.empty:
            continue
        if key == 'q1_architecture':
            best = frame.loc[frame.nll.idxmin()]
            lines.append(f'Trong lượt đánh giá này, {NAMES[best["name"]]} có NLL thấp nhất ({best.nll:.4f}), '
                         f'PPL={best.ppl:.2f}, Top-1={best.top1*100:.2f}%. Đây là mô tả checkpoint hiện tại, không phải ưu thế tổng quát của kiến trúc.')
        elif key == 'q2_context':
            lines.append('PPL theo context: ' + '; '.join(f'{int(r.context)}: {r.ppl:.2f}' for r in frame.itertuples()) + '. Cần đọc cùng batch/epoch trong bảng cấu hình.')
        elif key == 'q2_context_ablation':
            ordered = frame.sort_values('context')
            lines.append(f'NLL(context 8) − NLL(context 128) = {ordered.iloc[0].nll-ordered.iloc[-1].nll:.4f}. '
                         'Giá trị dương nghĩa là thêm lịch sử giúp checkpoint này trên tập target đã chọn.')
        elif key == 'q3_tokenization' and 'unk_rate' in frame and frame.unk_rate.notna().all():
            lines.append('UNK trên test: ' + '; '.join(f'{r.tokenizer}: {r.unk_rate*100:.2f}%' for r in frame.itertuples()) +
                         '. Đây là độ bao phủ tokenizer; không đủ kết luận chất lượng sinh. Tốc độ lấy từ prompt validation, không phải cùng văn bản test.')
    lines += ['## Biểu đồ'] + [f'![{name}](figures/{name}.png)' for name in figure_names]
    lines += ['## Giới hạn và phần chưa đánh giá', LIMITATIONS]
    for message in metadata.get('status', []):
        lines.append('- ' + message)
    return '\n\n'.join(lines) + '\n'


def export_report(directory, tables, figures, metadata):
    """Only six CSVs, up to three PNGs, and one Markdown report; fresh directory."""
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError(f'Report directory already exists: {directory}')
    directory.mkdir(parents=True)
    for key in REPORT_COLUMNS:
        report_table(key, tables.get(key, pd.DataFrame())).to_csv(directory / f'{key}.csv', index=False,
                                                               encoding='utf-8-sig', na_rep='N/A')
    if len(figures) > 3:
        raise ValueError('Only three report figures are expected')
    if figures:
        (directory / 'figures').mkdir()
        for name, fig in figures.items():
            fig.savefig(directory / 'figures' / f'{name}.png', dpi=180, bbox_inches='tight')
    (directory / 'report_summary.md').write_text(render_report(tables, metadata, figures), encoding='utf-8')
    return directory
