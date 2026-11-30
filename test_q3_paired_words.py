"""Semantic regression tests for shared context, word boundaries and paired scoring."""
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

import evaluate_q3_paired_words as q3
from src.evaluation import Evaluation


@pytest.fixture(scope='module')
def ev():
    return Evaluation(Path(__file__).resolve().parent, 'cpu')


def test_shared_context_does_not_depend_on_target(ev):
    past = 'The scientist discussed the history of language . '*40
    first, _ = q3.build_examples(ev, [past+'cat.'], progress=False)
    second, _ = q3.build_examples(ev, [past+'qzxwplnotinvocabulary.'], progress=False)
    a, b = first[-1], second[-1]
    assert a.context_start == b.context_start and a.context_end == b.context_end
    np.testing.assert_array_equal(a.word_prefix, b.word_prefix)
    np.testing.assert_array_equal(a.bpe_prefix, b.bpe_prefix)
    assert max(len(a.word_prefix), len(a.bpe_prefix)) <= 96
    assert a.context_end <= a.start and b.context_end <= b.start


@pytest.mark.parametrize('target', ["isn't", 'a_b', '1920s', 'caf\u00e9', '\u4f60\u597d'])
def test_alignment_preserves_contraction_unicode_and_whitespace(ev, target):
    context = 'The scientist discussed'
    word = np.asarray(ev.encode(context,'word'), dtype=np.int32)
    bpe = np.asarray(ev.encode(context,'bpe'), dtype=np.int32)
    ids, status = q3.align_target(ev, context, ' ', target, word, bpe, ev.vocab.get(target,1))
    assert status == 'ok'
    assert ev.decode(ids.tolist(),'bpe') == ' '+target


def test_word_boundary_requires_lookahead_and_handles_apostrophes():
    assert q3.first_completed_word(' cat') == (None,'pending')
    assert q3.first_completed_word(' cats') == (None,'pending')
    assert q3.first_completed_word(' cats ') == ('cats','completed')
    assert q3.first_completed_word(" can'") == (None,'pending')
    assert q3.first_completed_word(" can't ") == ("can't",'completed')
    assert q3.first_completed_word(' cat',eos=True) == ('cat','completed')
    assert q3.first_completed_word('.cat ')[1] == 'leading_nonword'
    assert q3.first_completed_word(' caf\ufffd')[1] == 'incomplete_utf8'


def scripted_greedy(tokens):
    mapping = {3:'cat',4:'s',5:' ',6:'can',7:"'",8:'t'}
    fake = SimpleNamespace(device=torch.device('cpu'), configs={'bpe':{'pad_id':0,'unk_id':1,'eos_id':2}},
                           decode=lambda ids, kind: ''.join(mapping[i] for i in ids))
    def logits(_model,sequences,*args):
        result = torch.full((len(sequences),9),-100.)
        for i,sequence in enumerate(sequences):
            step = len(sequence)-1
            result[i,tokens[min(step,len(tokens)-1)]]=100
        return result
    with patch.object(q3,'selected_logits',side_effect=logits):
        return q3.greedy_batch(fake,None,[np.array([100],dtype=np.int32)],'bpe')[0]


def test_greedy_uses_generated_pieces_instead_of_reference():
    assert scripted_greedy([3,4,5]) == ('cats','completed',3)
    assert scripted_greedy([6,7,8,5]) == ("can't",'completed',4)
    assert scripted_greedy([3,2]) == ('cat','completed',2)
    assert scripted_greedy([1])[1] == 'special_unk'
    assert scripted_greedy([3])[1:] == ('generation_cap',32)


def test_nll_sums_all_and_only_target_pieces():
    probabilities=torch.tensor([.05,.05,.05,.2,.1,.1,.2,.25])
    class Constant(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc=torch.nn.Linear(2,8)
            with torch.no_grad():
                self.fc.weight.zero_()
                self.fc.bias.copy_(probabilities.log())
        def forward(self,x):
            return self.fc(torch.ones((*x.shape,2)))
    model=Constant().eval()
    fake=SimpleNamespace(device=torch.device('cpu'),configs={'word':{'pad_id':0},'bpe':{'pad_id':0}})
    examples=[SimpleNamespace(word_prefix=np.array([7,6]), bpe_prefix=np.array([7]), word_id=3,bpe_target=np.array([3,4])),
              SimpleNamespace(word_prefix=np.array([7]), bpe_prefix=np.array([7,6,7]),word_id=4,bpe_target=np.array([5]))]
    with torch.inference_mode():
        word=q3.nll_batch(fake,model,examples,'word')
        bpe=q3.nll_batch(fake,model,examples,'bpe')
    np.testing.assert_allclose(word,[-math.log(.2),-math.log(.1)],rtol=1e-6)
    np.testing.assert_allclose(bpe,[-math.log(.2)-math.log(.1),-math.log(.1)],rtol=1e-6)
    # The forward hook must also be removed after scoring.
    assert model(torch.tensor([[7,6]])).shape==(1,2,8)


def test_cuda_retry_splits_without_dropping_or_repeating_results():
    calls=[]
    def operation(items):
        calls.append(list(items))
        if len(items)>2:
            raise torch.cuda.OutOfMemoryError('synthetic test')
        return np.asarray(items)*2
    with patch.object(q3.gc,'collect'),patch.object(torch.cuda,'empty_cache'):
        result,size=q3.retry_batch(operation,list(range(7)),SimpleNamespace(device=torch.device('cuda')))
    assert list(result)==list(np.arange(7)*2)
    assert size<=2


def test_line_bootstrap_uses_paired_counts_and_is_reproducible():
    args=([1.,1.,-1.],np.ones(3,dtype=bool),[0,0,1],2,42,1000)
    first=q3.paired_ci(*args)
    assert first==q3.paired_ci(*args)
    assert first['mean']==pytest.approx(1/3)
    assert first['ci95_low']==-1 and first['ci95_high']==1
