"""Evaluate the saved Word/BPE checkpoints; never trains or overwrites old reports."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import gc
import importlib.metadata
import math
from pathlib import Path
import platform
import sys
import time
import uuid

import numpy as np
import pandas as pd
import torch

from src.evaluation import Evaluation, digest, score, target_positions


ROOT = Path(__file__).resolve().parent
CONTEXT = 128
CHECKPOINTS = ('transformer_word_c128', 'transformer_subword_c128')


@contextmanager
def final_position_projection(model):
    """Preserve the original forward; project only the hidden state being scored."""
    def last_hidden(_module, inputs):
        hidden, = inputs
        if hidden.ndim != 3:
            raise ValueError('Expected the Transformer output head input to be [B,T,H]')
        return (hidden[:, -1:, :].contiguous(),)

    hook = model.fc.register_forward_pre_hook(last_hidden)
    try:
        yield
    finally:
        hook.remove()


def validate_tokens(ev, tokens, kind):
    if tokens.ndim != 1 or not np.issubdtype(tokens.dtype, np.integer):
        raise ValueError(f'{kind}: test data must be a one-dimensional integer sequence')
    if len(tokens) <= CONTEXT:
        raise ValueError(f'{kind}: insufficient test data for context {CONTEXT}')
    size = int(ev.configs[kind]['vocab_size'])
    if tokens.min() < 0 or tokens.max() >= size:
        raise ValueError(f'{kind}: test token IDs are outside the saved vocabulary')


def validate_metrics(ev, tokens, positions, kind, metrics):
    if len(positions) != len(np.unique(positions)):
        raise ValueError('Duplicate target positions')
    targets = tokens[positions]
    cfg = ev.configs[kind]
    valid = targets != cfg['pad_id']
    if metrics['n_targets'] != int(valid.sum()):
        raise ValueError('Scored target count differs from the non-PAD target count')
    known = valid & (targets != cfg['unk_id'])
    if metrics['n_nonunk_targets'] != int(known.sum()):
        raise ValueError('UNK target accounting differs from the saved token IDs')
    if not math.isfinite(metrics['nll']) or metrics['nll'] < 0:
        raise ValueError('Invalid test NLL')
    if not math.isclose(metrics['ppl'], math.exp(metrics['nll']), rel_tol=1e-12):
        raise ValueError('PPL must equal exp(NLL)')
    if not 0 <= metrics['top1'] <= metrics['top5'] <= 1:
        raise ValueError('Expected 0 <= Top-1 <= Top-5 <= 1')


def score_with_retry(ev, model, tokens, positions, kind, batch_size, progress):
    while True:
        try:
            metrics = score(ev, model, tokens, positions, CONTEXT, batch_size,
                            kind=kind, progress=progress)
            return metrics, batch_size
        except torch.cuda.OutOfMemoryError:
            if ev.device.type != 'cuda' or batch_size == 1:
                raise
            batch_size = max(1, batch_size // 2)
            print(f'CUDA memory insufficient; retrying {kind} from the start with batch={batch_size}', flush=True)
        # Run outside the exception handler so its traceback no longer retains tensors.
        gc.collect()
        torch.cuda.empty_cache()


@torch.inference_mode()
def verify_projection(ev, model, tokens, positions, kind):
    """Compare original/optimized logits, metrics and unequal batch sizes."""
    selected = positions[np.linspace(0, len(positions) - 1, min(7, len(positions)), dtype=int)]
    x = torch.tensor(np.stack([tokens[t-CONTEXT:t] for t in selected[:2]]),
                     dtype=torch.long, device=ev.device)
    reference_logits = model(x)[:, -1, :].clone()
    reference = score(ev, model, tokens, selected, CONTEXT, 2, kind=kind, progress=False)
    with final_position_projection(model):
        actual_logits = model(x)[:, -1, :]
        torch.testing.assert_close(actual_logits, reference_logits, rtol=1e-5, atol=2e-5)
        optimized = score(ev, model, tokens, selected, CONTEXT, 3, kind=kind, progress=False)
    validate_metrics(ev, tokens, selected, kind, optimized)
    if not math.isclose(reference['nll'], optimized['nll'], rel_tol=1e-6, abs_tol=2e-6):
        raise ValueError('Original and optimized forward disagree on NLL')
    for key in ['n_targets', 'n_nonunk_targets', 'top1', 'top5']:
        if reference[key] != optimized[key]:
            raise ValueError(f'Original and optimized forward disagree on {key}')
    print(f'PASS {kind}: original/last-position logits and metrics; unequal batches; target accounting.', flush=True)


def write_report(frame, args, device_name, started, elapsed):
    destination = (args.output_dir.resolve() if args.output_dir else
                   ROOT / 'evaluation_results' /
                   f"{started:%Y%m%d_%H%M%S}_report_q3_{uuid.uuid4().hex[:8]}")
    destination.mkdir(parents=True, exist_ok=False)
    frame.to_csv(destination / 'q3_checkpoint_metrics.csv', index=False, encoding='utf-8-sig')
    lines = [
        '# Q3 — Đánh giá bổ sung hai checkpoint Word/BPE', '',
        'Đánh giá chính thức trên checkpoint đã huấn luyện; không huấn luyện lại.', '',
        f'- Thời gian bắt đầu (UTC+7): {started.isoformat()}',
        f'- Thiết bị: {device_name}; precision: FP32, TF32 tắt, không autocast.',
        f'- Context: {CONTEXT}; seed: {args.seed}; CPU threads: {args.threads}.',
        '- Chấm mọi vị trí từ 128 đến hết chuỗi test của từng tokenizer, không lấy mẫu, không lặp target.',
        '- Input là tokens[t-128:t], target là tokens[t]. Vị trí bắt đầu lại từ 0 ở mỗi cửa sổ; cho phép qua EOS.',
        '- Loại target PAD; giữ EOS và UNK. Top-1/Top-5 dùng logits gốc, không chặn hay lấy mẫu token.',
        '- Loss = tổng NLL / số target hợp lệ; PPL = exp(Loss); accuracy xuất theo %.',
        '- Tính toàn bộ hidden states như forward gốc, chỉ chiếu từ vựng ở vị trí cuối. Đã đối chiếu logits/metrics với forward gốc.',
        '- Hai tokenizer có chuỗi và số target riêng; không dùng chung chỉ số vị trí token.',
        f'- Tổng thời gian đánh giá và kiểm tra: {elapsed:.2f} giây.', '',
        '| Checkpoint | Tokenizer | Số token test | Số target hợp lệ | Test Loss (NLL) | Test PPL | Top-1 (%) | Top-5 (%) | Batch |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for row in frame.itertuples(index=False):
        lines.append(f'| {row.experiment} | {row.tokenizer} | {row.test_tokens} | {row.n_targets} | '
                     f'{row.test_loss:.6f} | {row.test_ppl:.6f} | {row.top1_accuracy_pct:.4f} | '
                     f'{row.top5_accuracy_pct:.4f} | {row.batch_size} |')
    lines += ['', '## Kiểm tra và tái lập', '',
              'Đã kiểm tra vocabulary/config, special IDs, strict checkpoint loading, ID test trong vocabulary, '
              'target không trùng, số target không PAD, PPL = exp(Loss) và Top-5 ≥ Top-1. '
              'Lượt full kiểm tra lại forward gốc trên tối đa 7 vị trí trải đều ở mỗi chuỗi trước khi chấm toàn bộ.', '',
              'CSV giữ đầy đủ độ chính xác, số target EOS/UNK/PAD, batch thực dùng, hash checkpoint, '
              'test data, tokenizer/config và mã nguồn. Hai file test đã xử lý được dùng trực tiếp; không tải dữ liệu mới.', '',
              f"Python {platform.python_version()}; PyTorch {torch.__version__}; "
              f"NumPy {np.__version__}; pandas {pd.__version__}; "
              f"tokenizers {importlib.metadata.version('tokenizers')}.", '',
              '```powershell',
              f'python evaluate_q3_checkpoints.py --mode full --device {args.device} --batch-size {args.batch_size} --seed {args.seed} --threads {args.threads}',
              '```', '', '## Cách diễn giải và giới hạn', '',
              '- Đây là NLL/PPL chấm cuối cửa sổ như Q2, khác cách chấm block tạo test_loss/test_ppl trong summary train cũ; không trộn hai cách tính.',
              '- Word và BPE có đơn vị token, số target và lượng văn bản trong 128 token khác nhau. Không dùng riêng token-level Loss/PPL/Accuracy để kết luận tokenizer nào tốt hơn.',
              '- Word có UNK làm mất thông tin; một dự đoán UNK đúng không có nghĩa là đoán đúng từ gốc. BPE dự đoán token có thể chỉ là một phần từ. Chưa đo whole-word accuracy hoặc BPB/BPC.',
              '- Hai checkpoint có ngân sách huấn luyện khác nhau (Word 10 epoch, BPE 15 epoch theo summary); mỗi cấu hình chỉ có một checkpoint.',
              '- Đọc cùng UNK, coverage, tốc độ và ví dụ sinh trong bộ Q3 cũ tại '
              '`../20261109_115651_report_4e4b99fd/q3_tokenization.csv`. Những số liệu Q3 cũ không được tính lại trong lượt này.', '']
    (destination / 'report_summary.md').write_text('\n'.join(lines), encoding='utf-8')
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['quick', 'full'], default='quick')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--quick-targets', type=int, default=128)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--no-progress', action='store_true')
    args = parser.parse_args()
    if min(args.batch_size, args.quick_targets, args.threads) < 1:
        parser.error('batch-size, quick-targets and threads must be positive')
    if args.mode == 'quick' and args.output_dir:
        parser.error('Quick mode does not write reports; use --output-dir only with --mode full')
    if args.output_dir and args.output_dir.exists():
        parser.error('Output directory already exists; use a new directory')
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    if device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA was requested but is unavailable')
    torch.set_num_threads(args.threads)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision('highest')
    started = datetime.now(timezone(timedelta(hours=7)))
    begin = time.perf_counter()
    ev = Evaluation(ROOT, device)
    device_name = torch.cuda.get_device_name(ev.device) if device == 'cuda' else 'CPU'
    print(f'Mode={args.mode}; device={device_name}; FP32/TF32 off; context={CONTEXT}', flush=True)
    rows = []
    for name in CHECKPOINTS:
        spec = ev.specs[name]
        kind = spec['kind']
        tokens = ev.tokens(kind, 'test')
        validate_tokens(ev, tokens, kind)
        positions = target_positions(tokens, args.quick_targets if args.mode == 'quick' else None,
                                     args.seed, minimum=CONTEXT)
        if args.mode == 'full' and not np.array_equal(positions, np.arange(CONTEXT, len(tokens))):
            raise ValueError('Full mode must cover every eligible target exactly once')
        print(f'{name}: {len(tokens):,} test tokens; {len(positions):,} selected positions', flush=True)
        model = ev.load(name).float().eval()
        verify_projection(ev, model, tokens, positions, kind)
        ev.sync()
        start_score = time.perf_counter()
        with final_position_projection(model):
            metrics, effective_batch = score_with_retry(ev, model, tokens, positions, kind,
                                                        args.batch_size, not args.no_progress)
        ev.sync()
        seconds = time.perf_counter() - start_score
        validate_metrics(ev, tokens, positions, kind, metrics)
        targets = tokens[positions]
        cfg = ev.configs[kind]
        directory = ev.data / 'bpe' if kind == 'bpe' else ev.data
        test_path = directory / ('test.npy' if (directory / 'test.npy').exists() else 'test.pt')
        tokenizer_path = directory / ('tokenizer.json' if kind == 'bpe' else 'word2idx.json')
        rows.append(dict(
            checkpoint=spec['path'].relative_to(ROOT).as_posix(), experiment=spec['experiment'],
            tokenizer='BPE' if kind == 'bpe' else 'Word', context=CONTEXT,
            test_tokens=len(tokens), eligible_positions=len(tokens)-CONTEXT, selected_positions=len(positions),
            n_targets=metrics['n_targets'], pad_targets_excluded=int((targets == cfg['pad_id']).sum()),
            unk_targets_included=int((targets == cfg['unk_id']).sum()),
            eos_targets_included=int((targets == cfg['eos_id']).sum()),
            test_loss=metrics['nll'], test_ppl=metrics['ppl'],
            top1_accuracy_pct=metrics['top1']*100, top5_accuracy_pct=metrics['top5']*100,
            device=device, device_name=device_name, precision='float32; TF32 disabled; no autocast',
            batch_size=effective_batch, requested_batch_size=args.batch_size, seed=args.seed,
            checkpoint_sha256=digest(spec['path']), test_data_sha256=digest(test_path),
            tokenizer_sha256=digest(tokenizer_path), config_sha256=digest(directory/'config.json'),
            evaluator_sha256=digest(ROOT/'src/evaluation.py'),
            transformer_sha256=digest(ROOT/'src/models/transformer.py'), script_sha256=digest(Path(__file__)),
            mode=args.mode, elapsed_seconds=seconds))
        print(f"DONE {kind}: NLL={metrics['nll']:.8f}; PPL={metrics['ppl']:.6f}; "
              f"Top-1={metrics['top1']*100:.4f}%; Top-5={metrics['top5']*100:.4f}%; "
              f"targets={metrics['n_targets']:,}; batch={effective_batch}; {seconds:.2f}s", flush=True)
        del model
        ev.release()
    frame = pd.DataFrame(rows)
    print(frame[['tokenizer', 'n_targets', 'test_loss', 'test_ppl', 'top1_accuracy_pct', 'top5_accuracy_pct']].to_string(index=False))
    if args.mode == 'full':
        destination = write_report(frame, args, device_name, started, time.perf_counter()-begin)
        print(f'REPORT: {destination}', flush=True)
    else:
        print('QUICK CHECK ONLY: sampled targets; no report files saved.', flush=True)


if __name__ == '__main__':
    main()
