"""Paired known-word NLL and independently generated whole-word accuracy for Q3."""
import argparse
from bisect import bisect_left
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import gc
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import sys
import time
import uuid

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from src.evaluation import Evaluation, PATTERN, WORDS, digest, raw_lines, verify_raw


ROOT = Path(__file__).resolve().parent
CONTEXT_BUDGET = 96
GENERATION_BUDGET = 32
CHECKPOINTS = {'word': 'transformer_word_c128', 'bpe': 'transformer_subword_c128'}


@dataclass(slots=True)
class Example:
    line_id: int
    start: int
    end: int
    context_start: int
    context_end: int
    target: str
    known: bool
    word_id: int
    word_prefix: np.ndarray
    bpe_prefix: np.ndarray
    bpe_target: np.ndarray
    alignment: str
    context_has_unk: bool


def common_context(ev, past, budget=CONTEXT_BUDGET):
    """Only past text is accepted: neither the answer nor its length is available."""
    matches = list(PATTERN.finditer(past))
    if not matches:
        return None
    encoding = ev.bpe.encode(past, add_special_tokens=False)
    if not encoding.ids:
        return None
    starts = [m.start() for m in matches]
    index = max(0, len(matches) - budget)
    if len(encoding.ids) > budget:
        # Begin at a whole regex token at/after the tail of the PAST BPE stream.
        index = max(index, bisect_left(starts, encoding.offsets[-budget][0]))
    while index < len(matches):
        start = starts[index]
        text = past[start:]
        word = np.asarray(ev.encode(text, 'word'), dtype=np.int32)
        bpe = np.asarray(ev.encode(text, 'bpe'), dtype=np.int32)
        if len(word) and len(bpe) and max(len(word), len(bpe)) <= budget:
            return start, text, word, bpe
        index += 1
    return None


def align_target(ev, context, separator, target, word_prefix, bpe_prefix, word_id):
    """Require a stable prefix and an exact reversible target token span."""
    text = context + separator + target
    encoding = ev.bpe.encode(text, add_special_tokens=False)
    cut = len(bpe_prefix)
    if encoding.ids[:cut] != bpe_prefix.tolist():
        return np.array([], dtype=np.int32), 'bpe_prefix_unstable'
    offsets = encoding.offsets[cut:]
    if not offsets or any(a < len(context) or b > len(text) or a >= b for a, b in offsets):
        return np.array([], dtype=np.int32), 'bpe_boundary_crossing'
    ids = np.asarray(encoding.ids[cut:], dtype=np.int32)
    if ev.decode(ids.tolist(), 'bpe') != separator + target:
        return ids, 'bpe_target_not_reversible'
    if ev.encode(text, 'word') != word_prefix.tolist() + [word_id]:
        return ids, 'word_boundary_unstable'
    if len(ids) > GENERATION_BUDGET:
        return ids, 'nll_target_over_budget'
    return ids, 'ok'


def build_examples(ev, lines, progress=True):
    examples = []
    audit = Counter()
    previous = (-1, -1)
    for line_id, text in enumerate(tqdm(lines, desc='Align raw test words', disable=not progress, mininterval=2)):
        for match in WORDS.finditer(text):
            key = (line_id, match.start())
            if key <= previous:
                raise ValueError('Repeated or unordered raw word positions')
            previous = key
            audit['raw_lexical_words'] += 1
            target = match.group()
            word_id = ev.vocab.get(target, ev.configs['word']['unk_id'])
            known = word_id not in [ev.configs['word'][f'{x}_id'] for x in ['pad', 'unk', 'eos']]
            audit['raw_known_words' if known else 'raw_oov_words'] += 1
            end_past = match.start()
            while end_past and text[end_past-1].isspace():
                end_past -= 1
            past = text[:end_past]
            selected = common_context(ev, past)
            if selected is None:
                audit['accuracy_excluded_no_common_context'] += 1
                audit['excluded_known' if known else 'excluded_oov'] += 1
                continue
            start, context, word_prefix, bpe_prefix = selected
            separator = text[end_past:match.start()]
            bpe_target, status = align_target(ev, context, separator, target,
                                              word_prefix, bpe_prefix, word_id)
            audit['alignment_' + status] += 1
            if known:
                audit['known_alignment_' + status] += 1
            examples.append(Example(line_id, match.start(), match.end(), start, end_past,
                                    target, known, word_id, word_prefix, bpe_prefix, bpe_target,
                                    status, bool((word_prefix == ev.configs['word']['unk_id']).any())))
    if not examples:
        raise ValueError('No words have a usable shared context')
    if audit['raw_lexical_words'] != len(examples) + audit['accuracy_excluded_no_common_context']:
        raise ValueError('Raw word coverage accounting failed')
    audit['accuracy_eligible_words'] = len(examples)
    audit['nll_eligible_known_words'] = sum(e.known and e.alignment == 'ok' for e in examples)
    return examples, dict(audit)


@contextmanager
def project_positions(model, row_ids, positions):
    def select(_module, inputs):
        hidden, = inputs
        return (hidden[row_ids, positions].contiguous(),)
    handle = model.fc.register_forward_pre_hook(select)
    try:
        yield
    finally:
        handle.remove()


@torch.inference_mode()
def selected_logits(model, sequences, row_ids, positions, device, pad_id):
    lengths = [len(x) for x in sequences]
    if not lengths or min(lengths) < 1 or max(lengths) > 128:
        raise ValueError('Expected non-empty inputs no longer than 128 tokens')
    array = np.full((len(sequences), max(lengths)), pad_id, dtype=np.int64)
    for i, sequence in enumerate(sequences):
        array[i, :len(sequence)] = sequence
    x = torch.as_tensor(array, device=device)
    rows = torch.as_tensor(row_ids, dtype=torch.long, device=device)
    pos = torch.as_tensor(positions, dtype=torch.long, device=device)
    if any(p < 0 or p >= lengths[r] for r, p in zip(row_ids, positions)):
        raise ValueError('Projection position refers to padding or a future target')
    with project_positions(model, rows, pos):
        logits = model(x)
    if logits.ndim != 2 or len(logits) != len(positions):
        raise ValueError('Unexpected projected logits shape')
    return logits


def nll_batch(ev, model, examples, kind):
    sequences, row_ids, positions, targets = [], [], [], []
    sizes = []
    for i, example in enumerate(examples):
        prefix = example.word_prefix if kind == 'word' else example.bpe_prefix
        target = [example.word_id] if kind == 'word' else example.bpe_target.tolist()
        sequences.append(prefix.tolist() + target[:-1])
        sizes.append(len(target))
        for j, token in enumerate(target):
            row_ids.append(i)
            positions.append(len(prefix)-1+j)
            targets.append(token)
    logits = selected_logits(model, sequences, row_ids, positions, ev.device, ev.configs[kind]['pad_id'])
    y = torch.tensor(targets, dtype=torch.long, device=ev.device)
    losses = F.cross_entropy(logits, y, reduction='none').double().cpu().numpy()
    sums = np.add.reduceat(losses, np.cumsum([0] + sizes[:-1]))
    return sums


def first_completed_word(text, eos=False):
    """No answer is accepted as input; apostrophes and partial UTF-8 need lookahead."""
    if '\ufffd' in text:
        return None, 'incomplete_utf8'
    text = text.lstrip()
    if not text:
        return (None, 'empty_eos') if eos else (None, 'pending')
    match = WORDS.match(text)
    if match is None:
        return None, 'leading_nonword'
    end = match.end()
    if end == len(text):
        return (match.group(), 'completed') if eos else (None, 'pending')
    if text[end] in "'’" and end + 1 == len(text) and not eos:
        return None, 'pending'
    return match.group(), 'completed'


def greedy_batch(ev, model, prefixes, kind):
    """Independent greedy decoding; never receives reference target strings or IDs."""
    sequences = [p.tolist() for p in prefixes]
    generated = [[] for _ in prefixes]
    results = [None] * len(prefixes)
    active = list(range(len(prefixes)))
    special = {ev.configs[kind][f'{x}_id']: x for x in ['pad', 'unk', 'eos']}
    for step in range(1, GENERATION_BUDGET + 1):
        logits = selected_logits(model, [sequences[i] for i in active], list(range(len(active))),
                                 [len(sequences[i])-1 for i in active], ev.device, ev.configs[kind]['pad_id'])
        next_ids = logits.argmax(-1).cpu().tolist()
        pending = []
        for index, token in zip(active, next_ids):
            predicted = None
            if token in special:
                label = special[token]
                if label == 'eos':
                    predicted, reason = first_completed_word(ev.decode(generated[index], kind), eos=True)
                    if predicted is None:
                        reason = 'empty_or_invalid_eos'
                else:
                    reason = 'special_' + label
            else:
                generated[index].append(token)
                if kind == 'word':
                    # Each lexical Word token is indivisible and its decoder inserts a
                    # separator before any following token, so its end is already known.
                    predicted, reason = first_completed_word(ev.decode(generated[index], kind), eos=True)
                else:
                    predicted, reason = first_completed_word(ev.decode(generated[index], kind))
                if predicted is None and reason in ['pending', 'incomplete_utf8']:
                    if step == GENERATION_BUDGET:
                        reason = 'generation_cap'
                    else:
                        sequences[index].append(token)
                        pending.append(index)
                        continue
            results[index] = (predicted or '', reason, step)
        active = pending
        if not active:
            break
    if any(result is None for result in results):
        raise ValueError('Every sample must finish with a prediction or an explicit failure')
    return results


def retry_batch(function, items, ev):
    """Split only a failed CUDA batch; keep each sample exactly once."""
    try:
        return function(items), len(items)
    except torch.cuda.OutOfMemoryError:
        if ev.device.type != 'cuda' or len(items) == 1:
            raise
    gc.collect()
    torch.cuda.empty_cache()
    middle = len(items)//2
    left, left_size = retry_batch(function, items[:middle], ev)
    right, right_size = retry_batch(function, items[middle:], ev)
    return list(left) + list(right), min(left_size, right_size)


@torch.inference_mode()
def evaluate_model(ev, model, examples, kind, batch_size, progress):
    nll = np.full(len(examples), np.nan)
    generated = [None] * len(examples)
    valid = [i for i, e in enumerate(examples) if e.known and e.alignment == 'ok']
    valid.sort(key=lambda i: len(examples[i].word_prefix) if kind == 'word'
               else len(examples[i].bpe_prefix)+len(examples[i].bpe_target)-1)
    effective_batch = batch_size
    for start in tqdm(range(0, len(valid), batch_size), desc=f'NLL/{kind}', disable=not progress, mininterval=2):
        indices = valid[start:start+batch_size]
        losses, used = retry_batch(lambda ids: nll_batch(ev, model, [examples[i] for i in ids], kind), indices, ev)
        nll[indices] = losses
        effective_batch = min(effective_batch, used)
    ordered = sorted(range(len(examples)), key=lambda i: len(examples[i].word_prefix if kind == 'word' else examples[i].bpe_prefix))
    for start in tqdm(range(0, len(ordered), batch_size), desc=f'Greedy whole-word/{kind}', disable=not progress, mininterval=2):
        indices = ordered[start:start+batch_size]
        output, used = retry_batch(lambda ids: greedy_batch(ev, model,
                                  [examples[i].word_prefix if kind == 'word' else examples[i].bpe_prefix for i in ids], kind), indices, ev)
        for i, prediction in zip(indices, output):
            generated[i] = prediction
        effective_batch = min(effective_batch, used)
    if not np.isfinite(nll[valid]).all() or (nll[valid] < 0).any():
        raise ValueError('Invalid known-word NLL')
    if any(x is None for x in generated):
        raise ValueError('Missing greedy result')
    return nll, generated, effective_batch


@torch.inference_mode()
def verify_inference(ev, model, examples, kind):
    chosen = [e for e in examples if e.known and e.alignment == 'ok'][:5]
    if not chosen:
        raise ValueError('No aligned known words for the reference check')
    batched = nll_batch(ev, model, chosen, kind)
    reference = []
    for example in chosen:
        prefix = example.word_prefix.tolist() if kind == 'word' else example.bpe_prefix.tolist()
        target = [example.word_id] if kind == 'word' else example.bpe_target.tolist()
        total = 0.0
        for j, token in enumerate(target):
            # Truncated unpadded forward cannot see the current/future target.
            x = torch.tensor([prefix+target[:j]], device=ev.device)
            logits = model(x)[:, -1, :]
            total += F.cross_entropy(logits, torch.tensor([token], device=ev.device)).item()
        reference.append(total)
    np.testing.assert_allclose(batched, reference, rtol=2e-6, atol=2e-5)
    prefixes = [e.word_prefix if kind == 'word' else e.bpe_prefix for e in chosen[:3]]
    batch_predictions = greedy_batch(ev, model, prefixes, kind)
    singleton_predictions = [greedy_batch(ev, model, [p], kind)[0] for p in prefixes]
    if batch_predictions != singleton_predictions:
        raise ValueError('Greedy results changed with padding or batch size')
    print(f'PASS {kind}: padded/selected NLL equals sequential unpadded teacher forcing; independent greedy batches match.', flush=True)


def paired_ci(values, mask, line_ids, line_count, seed, repeats):
    values, line_ids = np.asarray(values)[mask], np.asarray(line_ids)[mask]
    if not len(values):
        return {'n': 0, 'mean': None, 'ci95_low': None, 'ci95_high': None}
    sums = np.bincount(line_ids, weights=values, minlength=line_count)
    counts = np.bincount(line_ids, minlength=line_count)
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(repeats):
        drawn = rng.integers(0, line_count, size=line_count)
        n = counts[drawn].sum()
        if n:
            estimates.append(sums[drawn].sum()/n)
    low, high = np.quantile(estimates, [.025, .975])
    return {'n': len(values), 'mean': float(values.mean()), 'ci95_low': float(low), 'ci95_high': float(high)}


def summarize(examples, scores, audit, line_count, args):
    pairs = pd.DataFrame([dict(line_id=e.line_id, char_start=e.start, char_end=e.end,
        context_char_start=e.context_start, context_char_end=e.context_end, target=e.target,
        known_to_word=e.known, context_word_tokens=len(e.word_prefix), context_bpe_tokens=len(e.bpe_prefix),
        context_has_word_unk=e.context_has_unk, bpe_target_pieces=len(e.bpe_target), alignment=e.alignment)
        for e in examples])
    accuracy_rows, nll_rows = [], []
    for kind, (losses, generations, effective_batch, seconds) in scores.items():
        pairs[f'{kind}_nll'] = losses
        pairs[f'{kind}_prediction'] = [x[0] for x in generations]
        pairs[f'{kind}_status'] = [x[1] for x in generations]
        pairs[f'{kind}_steps'] = [x[2] for x in generations]
        pairs[f'{kind}_correct'] = pairs[f'{kind}_prediction'].eq(pairs.target) & pairs[f'{kind}_status'].eq('completed')
        mask = pairs[f'{kind}_nll'].notna()
        nll_rows.append(dict(model=CHECKPOINTS[kind], n_words=int(mask.sum()),
                             sum_nll=float(losses[mask].sum()), mean_nll_per_known_word=float(losses[mask].mean()),
                             coverage_pct_of_evaluated_known_words=100*mask.sum()/pairs.known_to_word.sum(),
                             effective_min_batch_size=effective_batch, evaluation_seconds=seconds))
        for group, selected in [('known', pairs.known_to_word), ('oov', ~pairs.known_to_word), ('all', np.ones(len(pairs), dtype=bool))]:
            subset = pairs[selected]
            count = len(subset)
            correct = int(subset[f'{kind}_correct'].sum())
            failures = subset[f'{kind}_status'].ne('completed')
            accuracy_rows.append(dict(model=CHECKPOINTS[kind], group=group, n_words=count, n_correct=correct,
                accuracy_pct=100*correct/count if count else np.nan,
                n_incorrect_completed=int((~subset[f'{kind}_correct'] & ~failures).sum()),
                n_generation_failures=int(failures.sum()),
                n_generation_cap=int(subset[f'{kind}_status'].eq('generation_cap').sum()),
                mean_generated_steps=float(subset[f'{kind}_steps'].mean()) if count else np.nan))
    if not pairs.word_nll.notna().equals(pairs.bpe_nll.notna()):
        raise ValueError('NLL must be computed on exactly the same known words')
    comparisons = {'nll_bpe_minus_word': paired_ci(
        pairs.bpe_nll.fillna(0)-pairs.word_nll.fillna(0), pairs.word_nll.notna(),
        pairs.line_id, line_count, args.seed, args.bootstrap)}
    for group, mask in [('known', pairs.known_to_word), ('oov', ~pairs.known_to_word), ('all', np.ones(len(pairs), dtype=bool))]:
        comparisons[f'accuracy_word_minus_bpe_pp_{group}'] = paired_ci(
            100*(pairs.word_correct.astype(int)-pairs.bpe_correct.astype(int)), mask,
            pairs.line_id, line_count, args.seed, args.bootstrap)
    return pairs, pd.DataFrame(nll_rows), pd.DataFrame(accuracy_rows), comparisons


def export_report(examples, scores, audit, lines, source, args, ev, started):
    pairs, nll, accuracy, comparisons = summarize(examples, scores, audit, len(lines), args)
    if args.mode == 'quick':
        print(nll.to_string(index=False))
        print(accuracy.to_string(index=False))
        print('QUICK MODE: sampled examples, no report files saved.', flush=True)
        return None
    folder = args.output_dir.resolve() if args.output_dir else ROOT/'evaluation_results'/f'{started:%Y%m%d_%H%M%S}_report_q3_paired_{uuid.uuid4().hex[:8]}'
    folder.mkdir(parents=True, exist_ok=False)
    nll.to_csv(folder/'q3_paired_known_nll.csv', index=False, encoding='utf-8-sig')
    accuracy.to_csv(folder/'q3_whole_word_accuracy.csv', index=False, encoding='utf-8-sig')
    pairs.to_csv(folder/'q3_paired_words.csv', index=False, encoding='utf-8-sig', na_rep='N/A')
    files = [Path(__file__).resolve(), ROOT/'src/evaluation.py', ROOT/'src/models/transformer.py',
             ROOT/'data/processed/test.pt', ROOT/'data/processed/bpe/test.npy',
             ROOT/'data/processed/word2idx.json', ROOT/'data/processed/bpe/tokenizer.json',
             ROOT/'data/processed/config.json', ROOT/'data/processed/bpe/config.json']
    files += [ev.specs[name]['path'] for name in CHECKPOINTS.values()]
    metadata = dict(started_utc7=started.isoformat(), mode=args.mode, raw_source=source,
        cleaned_raw_sha256=hashlib.sha256('\n'.join(lines).encode('utf-8')).hexdigest(),
        full_test_ids_verified=True, alignment_audit=audit, evaluated_words=len(examples),
        context_budget=CONTEXT_BUDGET, generation_budget=GENERATION_BUDGET,
        requested_batch_size=args.batch_size, seed=args.seed, cpu_threads=args.threads,
        device=str(ev.device), device_name=torch.cuda.get_device_name(ev.device) if ev.device.type=='cuda' else 'CPU',
        precision='float32; TF32 disabled; no autocast',
        versions={p:importlib.metadata.version(p) for p in ['torch','numpy','pandas','tokenizers','datasets']},
        python=platform.python_version(), hashes={str(p.relative_to(ROOT)):digest(p) for p in files},
        bootstrap_unit='cleaned raw test line', bootstrap_repeats=args.bootstrap,
        paired_comparisons=comparisons)
    old_q3 = ROOT/'evaluation_results/20261109_115651_report_4e4b99fd/q3_tokenization.csv'
    old_stats = pd.read_csv(old_q3) if old_q3.exists() else None
    (folder/'alignment_audit.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    report = [
        '# Q3 — So sánh theo cặp trên cùng ngữ cảnh và từ đích', '',
        'Đánh giá hai checkpoint có sẵn, không huấn luyện lại. Không ghi đè kết quả token-level cũ.', '',
        f'- Bắt đầu (UTC+7): {started.isoformat()}.',
        f"- Thiết bị: {metadata['device_name']}; FP32, TF32 tắt; batch yêu cầu {args.batch_size}.",
        f"- Raw test: {len(lines)} dòng sau làm sạch; {audit['raw_lexical_words']} từ lexical.",
        '- Encode lại toàn bộ raw test và xác minh khớp chính xác cả Word/BPE IDs đã lưu.',
        f"- Accuracy: {len(examples)} từ đủ ngữ cảnh; loại trước đánh giá {audit.get('accuracy_excluded_no_common_context',0)} từ không có ngữ cảnh chung hợp lệ.",
        f"- NLL: {int(pairs.word_nll.notna().sum())} từ đã biết có căn chỉnh an toàn; mẫu số giống nhau cho hai mô hình.", '',
        '## Ngữ cảnh và ranh giới', '',
        '- Chỉ dùng văn bản quá khứ trong cùng dòng. Bỏ khoảng trắng ngay trước từ đích khỏi prefix, tính nó vào chuỗi target BPE.',
        '- Chọn đầu suffix tại ranh giới regex token nằm sau cả mốc 96 regex token cuối và mốc 96 BPE token cuối của quá khứ. Encode lại suffix; nếu còn vượt 96 token ở bất kỳ bên nào thì bỏ thêm regex token bên trái.',
        '- Cùng raw prefix cho hai checkpoint, tối đa 96 token mỗi tokenizer. Quy tắc không biết từ đích hay số mảnh đích. Dành 32 bước cố định; input không vượt 128 token, không trượt cửa sổ trong lúc hoàn thành từ.',
        '- Word có thể mất thông tin trong prefix qua UNK; CSV ghi context_has_word_unk. Đây là so sánh hai pipeline hiện có, không bảo đảm hai biểu diễn chứa lượng thông tin bằng nhau.',
        '- Căn chỉnh NLL đòi hỏi prefix BPE ổn định, không token cắt qua ranh giới prefix/target, decode target khớp đúng khoảng trắng + từ. Các mẫu không căn chỉnh được hoặc trên 32 mảnh chỉ bị loại khỏi NLL, vẫn giữ trong accuracy.', '',
        '## NLL trên cùng tập từ đã biết', '',
        '| Checkpoint | Số từ | Mean NLL/từ |', '|---|---:|---:|']
    for row in nll.itertuples():
        report.append(f'| {row.model} | {row.n_words} | {row.mean_nll_per_known_word:.6f} |')
    delta = comparisons['nll_bpe_minus_word']
    report += ['', f"Chênh lệch BPE − Word: {delta['mean']:.6f} NLL/từ; CI 95% [{delta['ci95_low']:.6f}, {delta['ci95_high']:.6f}]. Giá trị dương nghiêng về Word.", '',
        'Teacher-force chỉ các mảnh quá khứ của từ; chấm bằng causal mask. Đây là likelihood chuỗi token chuẩn, chưa lấy tổng trên mọi tokenization, chưa thêm xác suất kết thúc từ và không phải PPL toàn corpus.', '',
        '## Accuracy sinh đúng cả từ', '',
        '- Greedy từ prefix, không cung cấp đáp án cho hàm sinh. Không chặn PAD/UNK/EOS hay sửa logits.',
        '- Bỏ khoảng trắng đầu continuation; ký tự đầu còn lại phải mở đầu một lexical-word. Giữ hoa/thường; dấu câu đứng trước từ được tính thất bại ở cả hai.',
        '- Word: một token lexical nguyên vẹn đã xác nhận hết từ vì decoder luôn chèn khoảng trắng trước token tiếp theo.',
        '- BPE: phải có dấu phân cách hoặc EOS xác nhận hết từ. Tiền tố như cat chưa được tính là cat nếu bước sau có thể thêm s. Dấu nháy ở cuối và UTF-8 chưa hoàn chỉnh phải chờ; không xác nhận trước giới hạn thì thất bại.',
        '- PAD/UNK trước khi xác nhận hết từ, EOS rỗng, đầu ra không bắt đầu bằng từ và chạm 32 bước đều được giữ trong mẫu số như thất bại. OOV Word không được tính UNK là đúng.', '',
        '| Nhóm | Checkpoint | Số từ | Đúng | Accuracy (%) | Thất bại sinh |', '|---|---|---:|---:|---:|---:|']
    for row in accuracy.itertuples():
        report.append(f'| {row.group} | {row.model} | {row.n_words} | {row.n_correct} | {row.accuracy_pct:.4f} | {row.n_generation_failures} |')
    report += ['', 'Chênh lệch accuracy Word − BPE, đơn vị điểm phần trăm; CI 95% bootstrap theo dòng:']
    for group in ['known','oov','all']:
        result=comparisons[f'accuracy_word_minus_bpe_pp_{group}']
        report.append(f"- {group}: {result['mean']:.4f}; CI [{result['ci95_low']:.4f}, {result['ci95_high']:.4f}].")
    report += ['', '## Kết luận và phạm vi', '',
        f"- Trên các từ known được căn chỉnh, {'Word' if delta['mean'] > 0 else 'BPE'} có mean NLL thấp hơn; chênh lệch BPE − Word là {delta['mean']:.6f} NLL/từ. Đây là likelihood chuỗi token chuẩn trên nhóm known, không phải toàn corpus.",
        '- Nhóm known đo các từ trong từ điển Word; nhóm oov kiểm tra từ Word không biểu diễn được. Kết quả all chỉ áp dụng các vị trí có prefix hợp lệ theo giao thức này.',
        '- Word train 10 epoch, BPE train 15 epoch; mỗi setting một checkpoint. CI phản ánh biến thiên theo dòng test, không phản ánh bất định do huấn luyện; không quy khác biệt hoàn toàn cho tokenizer.',
        '- Ngữ cảnh đã đổi thành raw prefix dùng chung tối đa 96 token, nên không ghép trực tiếp với NLL/PPL của lượt 128 token riêng mỗi bên.',
        '- UNK, coverage, độ dài và tốc độ đã lưu tại ../20261109_115651_report_4e4b99fd/q3_tokenization.csv vẫn là bằng chứng bổ sung. Thời gian các giai đoạn ở CSV không phải benchmark tốc độ sinh chuẩn hóa.',
        '- Không báo BPB/BPC hay lấy exp(mean NLL) làm PPL toàn corpus. Accuracy là greedy exact match có xác nhận ranh giới; không phải khả năng sinh mọi biến thể đúng về nghĩa.', '',
        '## Chạy lại', '', '```powershell',
        'python evaluate_q3_paired_words.py --mode quick',
        f'python evaluate_q3_paired_words.py --mode full --batch-size {args.batch_size} --bootstrap {args.bootstrap} --seed {args.seed}',
        '```', '',
        'Các file: q3_paired_known_nll.csv; q3_whole_word_accuracy.csv; q3_paired_words.csv (từng mẫu để kiểm toán); alignment_audit.json (coverage, hash, cấu hình, CI); report_summary.md.', '']
    all_accuracy = accuracy[accuracy.group.eq('all')].set_index('model')
    word_accuracy = all_accuracy.loc[CHECKPOINTS['word'],'accuracy_pct']
    bpe_accuracy = all_accuracy.loc[CHECKPOINTS['bpe'],'accuracy_pct']
    conclusion = [
        '## Diễn giải số liệu đã đo', '',
        f'Accuracy toàn bộ vị trí đủ điều kiện: Word {word_accuracy:.4f}%, BPE {bpe_accuracy:.4f}%. '
        f"{'Word' if word_accuracy > bpe_accuracy else 'BPE'} đạt tỷ lệ cao hơn trong giao thức greedy, ngữ cảnh chung và giới hạn 32 bước này. "
        'Cần đọc CI theo dòng ở trên trước khi nhận xét độ ổn định.',
        f"Raw test có {audit['raw_oov_words']} từ ngoài từ điển Word / {audit['raw_lexical_words']} từ lexical "
        f"({100*audit['raw_oov_words']/audit['raw_lexical_words']:.4f}%). Đây là mẫu số lexical, khác UNK/token trong bảng cũ.",
        f"Trong các prefix đã chấm có {int(pairs.context_has_word_unk.sum())} trường hợp Word chứa UNK; "
        'cùng raw prefix không có nghĩa hai mô hình giữ được cùng thông tin trong biểu diễn.', '']
    if old_stats is not None:
        conclusion += ['Bằng chứng tokenizer/tốc độ đã lưu (không chạy benchmark lại):', '',
            '| Tokenizer | UNK/token (%) | Token/từ lexical | Từ hoàn chỉnh/128 token | Sinh (từ/s) |',
            '|---|---:|---:|---:|---:|']
        for _, row in old_stats.iterrows():
            conclusion.append(f'| {row.iloc[0]} | {row.iloc[4]:.4f} | {row.iloc[5]:.4f} | {row.iloc[6]:.4f} | {row.iloc[9]:.4f} |')
        conclusion += ['', 'Các tốc độ cũ dùng prompt validation và sampling, không phải tốc độ greedy của phép đo mới. '
            'Word gọn hơn trên corpus đã đo; BPE không có UNK trong tập đã đo. '
            'Lựa chọn cuối cùng phụ thuộc ưu tiên dự đoán cả từ, từ hiếm hay chi phí; không suy ra tokenizer tốt hơn nói chung.', '']
    report += conclusion
    (folder/'report_summary.md').write_text('\n'.join(report), encoding='utf-8')
    print(nll.to_string(index=False))
    print(accuracy.to_string(index=False))
    print(f'REPORT: {folder}', flush=True)
    return folder


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['quick','full'], default='quick')
    parser.add_argument('--device', choices=['auto','cpu','cuda'], default='auto')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--quick-words', type=int, default=256)
    parser.add_argument('--bootstrap', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--allow-download', action='store_true')
    parser.add_argument('--no-progress', action='store_true')
    parser.add_argument('--output-dir', type=Path)
    args=parser.parse_args()
    if min(args.batch_size,args.quick_words,args.bootstrap,args.threads)<1:
        parser.error('Numeric sizes must be positive')
    if args.output_dir and (args.mode!='full' or args.output_dir.exists()):
        parser.error('Output directory must be new and used only in full mode')
    if hasattr(sys.stdout,'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    if device=='cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable')
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
    torch.set_float32_matmul_precision('highest')
    started=datetime.now(timezone(timedelta(hours=7)))
    ev=Evaluation(ROOT,device)
    lines,source=raw_lines(ROOT,'test',args.allow_download)
    verify_raw(ev,lines,'test',progress=not args.no_progress)
    print(f'PASS full raw test IDs; {len(lines)} cleaned lines; device={device}; FP32/TF32 off.',flush=True)
    examples,audit=build_examples(ev,lines,progress=not args.no_progress)
    print('ALIGNMENT:',json.dumps(audit,sort_keys=True),flush=True)
    if args.mode=='quick' and len(examples)>args.quick_words:
        selected=np.sort(np.random.default_rng(args.seed).choice(len(examples),args.quick_words,replace=False))
        examples=[examples[i] for i in selected]
    scores={}
    for kind,name in CHECKPOINTS.items():
        model=ev.load(name).float().eval()
        verify_inference(ev,model,examples,kind)
        ev.sync()
        begin=time.perf_counter()
        losses,generations,batch=evaluate_model(ev,model,examples,kind,args.batch_size,not args.no_progress)
        ev.sync()
        seconds=time.perf_counter()-begin
        scores[kind]=(losses,generations,batch,seconds)
        print(f'DONE {kind}: {len(examples)} greedy cases; {np.isfinite(losses).sum()} known-word NLL cases; {seconds:.2f}s; minimum batch={batch}',flush=True)
        del model
        ev.release()
    export_report(examples,scores,audit,lines,source,args,ev,started)


if __name__=='__main__':
    main()
