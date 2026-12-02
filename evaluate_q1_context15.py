"""Evaluate the three saved Word64 checkpoints at context 15; no training."""
import argparse
from datetime import datetime, timedelta, timezone
import gc
import math
from pathlib import Path
import platform
import sys
import time
import uuid

import numpy as np
import pandas as pd
import torch

from src.evaluation import Evaluation, NAMES, digest, score, target_positions
from evaluate_q3_checkpoints import final_position_projection, validate_metrics, validate_tokens


ROOT = Path(__file__).resolve().parent
BASELINE = ROOT/'evaluation_results/20261109_115651_report_4e4b99fd/q1_architecture.csv'
CHECKPOINTS = ('cnn_word_c64', 'lstm_word_c64', 'transformer_word_c64')
CONTEXT = 15
MINIMUM_TARGET = 128


@torch.inference_mode()
def check_forward(ev, model, tokens, positions):
    chosen = positions[np.linspace(0, len(positions)-1, min(7, len(positions)), dtype=int)]
    x = torch.tensor(np.stack([tokens[t-CONTEXT:t] for t in chosen[:2]]),
                     dtype=torch.long, device=ev.device)
    original = model(x)[:, -1, :].clone()
    reference = score(ev, model, tokens, chosen, CONTEXT, 2, kind='word', progress=False)
    with final_position_projection(model):
        projected = model(x)[:, -1, :]
        torch.testing.assert_close(projected, original, rtol=1e-5, atol=2e-5)
        actual = score(ev, model, tokens, chosen, CONTEXT, 3, kind='word', progress=False)
    validate_metrics(ev, tokens, chosen, 'word', actual)
    if not math.isclose(actual['nll'], reference['nll'], rel_tol=1e-6, abs_tol=2e-6):
        raise ValueError('Optimized final-position projection changed NLL')
    for field in ['n_targets', 'n_nonunk_targets', 'top1', 'top5']:
        if actual[field] != reference[field]:
            raise ValueError(f'Optimized projection or batch size changed {field}')


def score_context15(ev, model, tokens, positions, batch_size, progress):
    while True:
        try:
            with final_position_projection(model):
                result = score(ev, model, tokens, positions, CONTEXT, batch_size,
                               kind='word', progress=progress)
            return result, batch_size
        except torch.cuda.OutOfMemoryError:
            if ev.device.type != 'cuda' or batch_size == 1:
                raise
            batch_size = max(1, batch_size//2)
            print(f'CUDA memory insufficient; restart this checkpoint with batch={batch_size}', flush=True)
        gc.collect()
        torch.cuda.empty_cache()


def write_report(frame, baseline, baseline_hash, args, device_name, started):
    if digest(BASELINE) != baseline_hash:
        raise ValueError('The saved context-64 baseline changed during evaluation')
    if set(frame.n_targets) != set(baseline['Số target']):
        raise ValueError('Context 15 and saved context 64 must have the same non-PAD target count')
    cnn = frame[frame.model.eq('cnn_word_c64')].iloc[0]
    old_cnn = baseline[baseline['Mô hình'].eq(NAMES['cnn_word_c64'])].iloc[0]
    cnn_matches = math.isclose(cnn.test_loss, old_cnn['NLL ↓'], abs_tol=1e-6, rel_tol=0)
    cnn_matches &= math.isclose(cnn.top1_accuracy_pct, old_cnn['Top-1 (%) ↑'], abs_tol=1e-10, rel_tol=0)
    cnn_matches &= math.isclose(cnn.top5_accuracy_pct, old_cnn['Top-5 (%) ↑'], abs_tol=1e-10, rel_tol=0)
    if not cnn_matches:
        raise ValueError('Measured CNN context-15 metrics differ unexpectedly from the saved context-64 metrics')
    folder = args.output_dir.resolve() if args.output_dir else ROOT/'evaluation_results'/f'{started:%Y%m%d_%H%M%S}_report_q1_context15_{uuid.uuid4().hex[:8]}'
    folder.mkdir(parents=True, exist_ok=False)
    frame.to_csv(folder/'q1_context15.csv', index=False, encoding='utf-8-sig')
    report = [
        '# Q1 — Bổ sung đánh giá cùng context 15', '',
        'Dùng nguyên ba checkpoint Word64 đã huấn luyện; không sửa kiến trúc, dilation hoặc trọng số. '
        'Giữ nguyên bảng context 64 cũ và chấm mới cả ba mô hình với 15 token cuối.', '',
        '## Phương pháp', '',
        f'- Thời gian bắt đầu (UTC+7): {started.isoformat()}.',
        f'- Thiết bị: {device_name}; FP32, TF32 tắt, không autocast.',
        f'- Seed {args.seed}; CPU threads {args.threads}; batch yêu cầu {args.batch_size}, batch thực dùng ghi trong CSV.',
        f'- Mọi vị trí t từ {MINIMUM_TARGET} đến hết chuỗi Word test, giống tập vị trí Q1 cũ. '
        f"Chấm {int(frame.n_targets.iloc[0]):,} target không PAD cho mỗi checkpoint.",
        '- Input tokens[t-15:t], target tokens[t]; chỉ chấm vị trí cuối. Không đếm trùng target, không dùng target trong input.',
        '- Loại target PAD; giữ EOS/UNK. Dùng logits gốc, không chặn special token, không lấy mẫu khi tính accuracy.',
        '- Test Loss = tổng NLL / tổng target hợp lệ; PPL = exp(Test Loss). Accuracy xuất theo %. Không lấy trung bình PPL theo batch.',
        '- Tái sử dụng Evaluation, target_positions và score. Chỉ chiếu lớp đầu ra ở vị trí cuối; đã kiểm tra logits và metric khớp forward gốc với batch không chia hết.',
        '- CNN: kernel 3, dilation (1,2,4), receptive field = 1 + (3−1)×(1+2+4) = 15.', '',
        '## Q1 context 64 đã lưu — giữ nguyên số liệu', '',
        f'Nguồn: `../20261109_115651_report_4e4b99fd/q1_architecture.csv`; SHA256 `{baseline_hash}`.', '',
        '| Mô hình | Số target | NLL | PPL | Top-1 (%) | Top-5 (%) |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for _, row in baseline.iterrows():
        report.append(f"| {row['Mô hình']} | {int(row['Số target'])} | {row['NLL ↓']:.6f} | "
                      f"{row['PPL ↓']:.6f} | {row['Top-1 (%) ↑']:.4f} | {row['Top-5 (%) ↑']:.4f} |")
    report += ['', 'CNN nhận 64 token nhưng dự đoán cuối chỉ phụ thuộc tối đa 15 token cuối theo kiến trúc. '
               'Bảng cũ hợp lệ cho ba checkpoint này, nhưng chưa thể quy toàn bộ khoảng cách cho bản thân convolution.', '',
               '## Context 15 — đánh giá mới trên toàn bộ test', '',
               '| Mô hình | Số target | Test Loss (NLL) | Test PPL | Top-1 (%) | Top-5 (%) |',
               '|---|---:|---:|---:|---:|---:|']
    for row in frame.itertuples(index=False):
        report.append(f'| {NAMES[row.model]} | {row.n_targets} | {row.test_loss:.6f} | '
                      f'{row.test_ppl:.6f} | {row.top1_accuracy_pct:.4f} | {row.top5_accuracy_pct:.4f} |')
    best_nll = frame.loc[frame.test_loss.idxmin()]
    best_top1 = frame.loc[frame.top1_accuracy_pct.idxmax()]
    report += ['', '## Nhận xét có điều kiện', '',
        '- CNN context 15 được chấm thực sự, không sao chép từ context 64. NLL khớp bảng cũ trong tolerance 1e-6; Top-1/Top-5 khớp trong 1e-10 điểm phần trăm, phù hợp receptive field 15.',
        f'- Ở context 15, {NAMES[best_nll.model]} có NLL/PPL thấp nhất trong ba checkpoint; '
        f'{NAMES[best_top1.model]} có Top-1 cao nhất. Đây là mô tả các checkpoint hiện có.',
        '- Bảng 15 token là ablation lúc suy luận trên checkpoint đã train với cửa sổ 64; không phải thí nghiệm kiểm soát toàn bộ quá trình huấn luyện. Batch/epoch train khác nhau, chỉ một checkpoint mỗi setting.',
        '- Transformer đặt lại positional encoding từ 0 ở mỗi cửa sổ theo code hiện tại; đổi context còn thay đổi vị trí tuyệt đối. LSTM reset trạng thái cho mỗi cửa sổ. Không quy toàn bộ chênh lệch cho lượng lịch sử hoặc kiến trúc.',
        '- Với trọng tâm recurrent so với self-attention, đọc LSTM/Transformer ở context 64 cũ cùng bảng 15 mới. CNN là baseline ngữ cảnh cục bộ của cấu hình hiện tại; không suy rộng receptive field 15 cho mọi CNN.',
        '- Không chạy lại context 64, không sweep context và không benchmark trong lượt này. Các số tốc độ/bộ nhớ ở báo cáo cũ giữ nguyên phạm vi đo cũ.', '',
        '## Tái lập', '',
        f'Python {platform.python_version()}; PyTorch {torch.__version__}; NumPy {np.__version__}; pandas {pd.__version__}.', '',
        f'Word test SHA256: `{digest(ROOT/"data/processed/test.pt")}`.',
        f'Word vocabulary SHA256: `{digest(ROOT/"data/processed/word2idx.json")}`.',
        f'Evaluator SHA256: `{digest(ROOT/"src/evaluation.py")}`.',
        f'Projection/validation helper SHA256: `{digest(ROOT/"evaluate_q3_checkpoints.py")}`.',
        f'Script SHA256: `{digest(Path(__file__))}`.', '',
        'Checkpoint và source model SHA256 ghi ở từng dòng CSV. Tất cả checkpoint được kiểm tra hash trước/sau lượt chấm.', '',
        '```powershell',
        'python evaluate_q1_context15.py --mode quick',
        f'python evaluate_q1_context15.py --mode full --device {args.device} --batch-size {args.batch_size} --seed {args.seed}',
        '```', '']
    (folder/'report_summary.md').write_text('\n'.join(report), encoding='utf-8')
    return folder


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['quick','full'], default='quick')
    parser.add_argument('--device', choices=['auto','cpu','cuda'], default='auto')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--quick-targets', type=int, default=128)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--no-progress', action='store_true')
    parser.add_argument('--output-dir', type=Path)
    args=parser.parse_args()
    if min(args.batch_size,args.quick_targets,args.threads)<1:
        parser.error('Sizes must be positive')
    if args.output_dir and (args.mode!='full' or args.output_dir.exists()):
        parser.error('Use a new output directory in full mode only')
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
    baseline_hash=digest(BASELINE)
    baseline=pd.read_csv(BASELINE)
    if set(baseline['Mô hình']) != {NAMES[name] for name in CHECKPOINTS}:
        raise ValueError('Expected exactly the original three Word64 checkpoint rows')
    ev=Evaluation(ROOT,device)
    tokens=ev.tokens('word','test')
    validate_tokens(ev,tokens,'word')
    positions=target_positions(tokens,args.quick_targets if args.mode=='quick' else None,args.seed,minimum=MINIMUM_TARGET)
    if args.mode=='full' and not np.array_equal(positions,np.arange(MINIMUM_TARGET,len(tokens))):
        raise ValueError('Full mode must cover exactly the saved Q1 target positions')
    device_name=torch.cuda.get_device_name(ev.device) if device=='cuda' else 'CPU'
    print(f'Mode={args.mode}; {len(positions):,} shared positions; context=15; {device_name}; FP32/TF32 off.',flush=True)
    rows=[]
    for name in CHECKPOINTS:
        spec=ev.specs[name]
        if spec['kind']!='word' or spec['context']!=64:
            raise ValueError('Expected a Word64 checkpoint')
        checkpoint_hash=digest(spec['path'])
        model=ev.load(name).float().eval()
        if name=='cnn_word_c64' and model.receptive_field!=15:
            raise ValueError('Expected the original CNN receptive field to be 15')
        check_forward(ev,model,tokens,positions)
        print(f'PASS {name}: native/projected logits, metric equivalence, uneven batches and target accounting.',flush=True)
        ev.sync()
        begin=time.perf_counter()
        metrics,batch=score_context15(ev,model,tokens,positions,args.batch_size,not args.no_progress)
        ev.sync()
        seconds=time.perf_counter()-begin
        validate_metrics(ev,tokens,positions,'word',metrics)
        if checkpoint_hash!=digest(spec['path']):
            raise ValueError('Checkpoint file changed during evaluation')
        rows.append(dict(model=name,checkpoint=spec['path'].relative_to(ROOT).as_posix(),
            context_train=64,context_eval=15,target_start=MINIMUM_TARGET,selected_positions=len(positions),
            n_targets=metrics['n_targets'],n_nonunk_targets=metrics['n_nonunk_targets'],
            test_loss=metrics['nll'],test_ppl=metrics['ppl'],
            top1_accuracy_pct=100*metrics['top1'],top5_accuracy_pct=100*metrics['top5'],
            device=device,device_name=device_name,precision='float32; TF32 disabled; no autocast',
            batch_size=batch,seed=args.seed,mode=args.mode,
            checkpoint_sha256=checkpoint_hash,model_source_sha256=digest(ROOT/'src/models'/f'{spec["arch"]}.py'),
            test_sha256=digest(ROOT/'data/processed/test.pt'),vocab_sha256=digest(ROOT/'data/processed/word2idx.json'),
            script_sha256=digest(Path(__file__)),evaluation_seconds=seconds))
        print(f"DONE {name}: NLL={metrics['nll']:.8f}; PPL={metrics['ppl']:.6f}; "
              f"Top-1={100*metrics['top1']:.4f}%; Top-5={100*metrics['top5']:.4f}%; "
              f"targets={metrics['n_targets']:,}; batch={batch}; {seconds:.2f}s",flush=True)
        del model
        ev.release()
    frame=pd.DataFrame(rows)
    if digest(BASELINE)!=baseline_hash:
        raise ValueError('The context-64 baseline must remain unchanged')
    print(frame[['model','n_targets','test_loss','test_ppl','top1_accuracy_pct','top5_accuracy_pct']].to_string(index=False))
    if args.mode=='full':
        destination=write_report(frame,baseline,baseline_hash,args,device_name,started)
        print(f'REPORT: {destination}',flush=True)
    else:
        print('QUICK MODE: sampled targets; no report files saved.',flush=True)


if __name__=='__main__':
    main()
