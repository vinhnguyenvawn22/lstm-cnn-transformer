"""Semantic checks + a tiny notebook integration run; no persistent test outputs."""
from pathlib import Path
from types import SimpleNamespace
import asyncio
import os
import nbformat
import numpy as np
import torch
from nbclient import NotebookClient
from src.evaluation import score, target_positions, generate, WORDS


def check_metrics():
    probabilities = torch.tensor([.05, .10, .40, .20, .15, .10])
    tokens = np.array([3, 4, 2, 1, 0, 3])
    positions = np.array([2, 3, 4, 5])
    seen = []

    class ConstantModel(torch.nn.Module):
        def forward(self, x):
            seen.extend(x.cpu().tolist())
            return probabilities.log().expand(x.shape[0], x.shape[1], -1)

    ev = SimpleNamespace(device=torch.device('cpu'), configs={'word': {'pad_id': 0, 'unk_id': 1, 'eos_id': 2}})
    expected_nll = -np.log([.4, .1, .2]).mean()
    for batch_size in [1, 3]:
        seen.clear()
        result = score(ev, ConstantModel(), tokens, positions, 2, batch_size, progress=False)
        assert abs(result['nll'] - expected_nll) < 1e-6
        assert abs(result['ppl'] - np.exp(expected_nll)) < 1e-6
        assert result['n_targets'] == 3 and result['n_nonunk_targets'] == 2
        assert result['top1'] == 1/3 and result['top1_nonunk'] == 1/2
        assert seen == [[3, 4], [4, 2], [2, 1], [1, 0]]
    a = target_positions(np.arange(300), 8, 42)
    assert np.array_equal(a, target_positions(np.arange(300), 8, 42))
    assert len(set(a)) == 8 and a.min() >= 128
    try:
        score(ev, ConstantModel(), tokens, np.array([2, 2]), 2, 2, progress=False)
    except AssertionError:
        pass
    else:
        raise AssertionError('Duplicate targets must be rejected')
    all_unk = score(ev, ConstantModel(), tokens, np.array([3]), 2, 1, progress=False)
    assert np.isnan(all_unk['top1_nonunk'])
    assert WORDS.findall("The cat, isn't sleeping.") == ['The', 'cat', "isn't", 'sleeping']


def check_generation_boundaries():
    class ToyEvaluation:
        device = torch.device('cpu')
        configs = {'bpe': {'pad_id': 0, 'unk_id': 1, 'eos_id': 2}}
        @staticmethod
        def encode(text, kind):
            return [3]
        @staticmethod
        def decode(ids, kind):
            return ''.join({4: 'cat', 5: 's', 6: ' ', 7: 'dog'}[i] for i in ids)
        @staticmethod
        def sync():
            pass

    class ScriptedModel(torch.nn.Module):
        def __init__(self, ids):
            super().__init__()
            self.ids, self.index = ids, 0
        def forward(self, x):
            logits = torch.full((1, x.shape[1], 8), -100.)
            logits[:, -1, self.ids[self.index]] = 100.
            self.index += 1
            return logits

    ev = ToyEvaluation()
    complete = generate(ev, ScriptedModel([4, 5, 6, 7]), 'prompt', 'bpe', 8, 42,
                        max_tokens=4, word_budget=1, top_k=1)
    assert complete['continuation'] == 'cats' and complete['word_budget_met']
    assert complete['generated_tokens'] == 4 and complete['generated_words'] == 1
    truncated = generate(ev, ScriptedModel([4, 5]), 'prompt', 'bpe', 8, 42,
                         max_tokens=2, word_budget=1, top_k=1)
    assert truncated['continuation'] == '' and not truncated['word_budget_met']
    capped_boundary = generate(ev, ScriptedModel([4, 6]), 'prompt', 'bpe', 8, 42,
                              max_tokens=2, word_budget=1, top_k=1)
    assert capped_boundary['word_budget_met'] and capped_boundary['generated_words'] == 1
    eos = generate(ev, ScriptedModel([4, 2]), 'prompt', 'bpe', 8, 42,
                   max_tokens=3, word_budget=1, top_k=1)
    assert eos['continuation'] == 'cat' and eos['stop_reason'] == 'eos' and eos['word_budget_met']


def main():
    if os.name == 'nt':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    check_metrics()
    check_generation_boundaries()
    notebook = nbformat.read('evaluation.ipynb', as_version=4)
    nbformat.validate(notebook)
    for i, cell in enumerate(notebook.cells):
        if cell.cell_type == 'code':
            compile(cell.source, f'cell_{i}', 'exec')
    notebook.cells[1].source += """
# Tiny validation overrides, in memory only.
MODE = 'quick'
TARGET_LIMIT = 8
RAW_LINE_LIMIT = 8
PROMPT_COUNT = 1
BENCH_REPEATS = 2
BENCH_GEN_STEPS = 2
GEN_TOKENS = 4
GEN_WORDS = 2
GEN_REPEATS = 2
SHOW_PROGRESS = False
display = lambda *args, **kwargs: None
"""
    notebook.cells.append(nbformat.v4.new_code_cell('''
import tempfile
from src.evaluation import REPORT_COLUMNS, tokenization_table
assert len(audit)==6
for key in ['q1_architecture','q2_context','q2_context_ablation']:
    assert (tables[key].n_targets==8).all(), key
assert len(positions)==len(np.unique(positions))==8
assert tables['q1_architecture'].query("name=='transformer_word_c64'").nll.iloc[0] == tables['q2_context'].query("name=='transformer_word_c64'").nll.iloc[0]
assert (tables['q1_architecture'].top5>=tables['q1_architecture'].top1).all()
assert len(tables['generation_examples'])==7
assert len(tables['q3_tokenization'])==2
assert metadata['test_raw']['verification']=='all word/BPE IDs match'
assert metadata['validation_raw']['verification']=='all word/BPE IDs match'
coverage=tokenization_table(ev,[' '.join(['cat']*256)],progress=False)
assert (coverage.lexical_words==256).all()
assert coverage.query("tokenizer=='word'").mean_complete_words_per_128_tokens.iloc[0]==128
assert len(figures)==3
for key,frame in tables.items():
    html=styled_table(key,frame).to_html()
    assert '<table' in html
with tempfile.TemporaryDirectory(prefix='lm-evaluation-check-') as tmp:
    destination=Path(tmp)/'report'
    export_report(destination,tables,figures,metadata)
    actual={p.relative_to(destination).as_posix() for p in destination.rglob('*') if p.is_file()}
    expected={key+'.csv' for key in REPORT_COLUMNS} | {'report_summary.md'} | {'figures/'+name+'.png' for name in figures}
    assert actual==expected, (actual,expected)
    report=(destination/'report_summary.md').read_text(encoding='utf-8')
    assert 'CHẠY THỬ' in report and 'có NLL thấp nhất' not in report
    official=render_report(tables,{**metadata,'mode':'full'},figures)
    assert 'có NLL thấp nhất' in official
    assert 'Chưa triển khai whole-word' in official
    assert len(pd.read_csv(destination/'q1_architecture.csv'))==3
print('PASS: metrics, 6 checkpoints, raw IDs, generation, tables and exactly 10 report files.')
'''))
    before = set(Path('evaluation_results').glob('*'))
    NotebookClient(notebook, timeout=300, kernel_name='python3',
                   resources={'metadata': {'path': str(Path.cwd())}}).execute()
    after = set(Path('evaluation_results').glob('*'))
    assert before == after, 'Quick mode must not create output folders'
    print('PASS: semantic checks and all notebook paths on 8 targets / 1 prompt. No persistent output files.')


if __name__ == '__main__':
    main()
