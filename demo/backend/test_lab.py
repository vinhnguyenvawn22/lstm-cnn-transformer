"""Integration tests against actual checkpoint, tokenizer and evaluation files."""
import csv
import threading
import time

import pytest
import torch
from fastapi.testclient import TestClient

from demo.backend.app import app
from demo.backend.engine import LanguageLab, LEVELS, MODELS, REPORT, ROOT
from src.evaluation import WORDS


@pytest.fixture(scope='module')
def client():
    with TestClient(app) as c:
        yield c


def post(client, path, body):
    r = client.post('/api' + path, json=body)
    assert r.status_code == 200, r.text
    return r.json()


def test_official_results_match_csv_without_loading_models(client):
    result = client.get('/api/report').json()
    assert result['source'] == REPORT.name
    with (REPORT / 'q1_architecture.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(result['architecture']) == 3
    for actual, source in zip(result['architecture'], rows):
        assert actual['ppl'] == float(source['PPL ↓'])
        assert actual['top1'] == float(source['Top-1 (%) ↑'])
    assert client.app.state.lab.models == {}


def test_three_models_same_input_original_probabilities_and_model_reuse(client):
    result = post(client, '/predict', {'text':'The scientist wanted to understand how language', 'models':list(MODELS)})
    lab = client.app.state.lab
    predictions = result['predictions']
    assert all(p['input_ids'] == predictions[0]['input_ids'] for p in predictions)
    with torch.inference_mode():
        x = torch.tensor([predictions[0]['input_ids']], device=lab.ev.device)
        expected = lab.models[MODELS[0]](x)[0,-1].softmax(-1).cpu()
    assert predictions[0]['winner']['id'] == int(expected.argmax())
    for t in predictions[0]['top']:
        assert t['probability'] == pytest.approx(float(expected[t['id']]), abs=1e-7)
    before = {k:id(v) for k,v in lab.models.items()}
    post(client, '/predict', {'text':'The world is', 'models':list(MODELS)})
    assert before == {k:id(v) for k,v in lab.models.items()}


def test_context_checkpoints_clip_input_to_actual_limit(client):
    names = ['transformer_word_c32','transformer_word_c64','transformer_word_c128']
    result = post(client, '/predict', {'text':'The language of the world is changing . '*30, 'models':names})
    assert [p['input_tokens'] for p in result['predictions']] == [32,64,128]
    ids = client.app.state.lab.ev.encode(result['text'],'word')
    for p in result['predictions']:
        assert p['input_ids'] == ids[-p['context_limit']:]


def test_word_and_subword_checkpoint_use_respective_tokenizers(client):
    names = ['transformer_word_c128','transformer_subword_c128']
    result = post(client, '/predict', {'text':'Robert Boulter and Ben Whishaw', 'models':names})
    lab = client.app.state.lab
    for p in result['predictions']:
        assert p['input_ids'] == lab.ev.encode(result['text'],p['kind'])
        assert len(p['top']) == 5 and sum(t['probability'] for t in p['top']) <= 1.00001
        if p['kind'] == 'bpe':
            for t in p['top']:
                assert t['token'] == lab.ev.bpe.id_to_token(t['id'])
    assert result['predictions'][0]['unknown'] > 0
    assert result['predictions'][1]['unknown'] == 0


def test_examples_use_saved_ids_before_target_and_same_word128_for_ablation(client):
    lab = client.app.state.lab
    architecture = post(client, '/compare/example', {'section':'architecture','index':0})
    original = lab.examples[0]
    saved = lab.ev.tokens('word','valid')
    pos = original['position']
    assert original['prefix'] == list(saved[pos-128:pos])
    assert original['target'] == saved[pos]
    assert all(p['input_ids'] == original['prefix'][-64:] for p in architecture['predictions'])
    context = post(client, '/compare/example', {'section':'context','index':0})
    assert [p['input_tokens'] for p in context['predictions']] == list(LEVELS)
    assert all(p['model'] == 'transformer_word_c128' for p in context['predictions'])
    assert all('target_probability' in p and 'target_rank' in p for p in context['predictions'])


def test_tokenizer_offsets_and_unknowns(client):
    result = post(client, '/tokenize', {'text':'Robert Boulter and Ben Whishaw. Language isn’t naïve — 🛰️'})
    word, bpe = result['results']
    assert word['unknown'] > 0 and bpe['unknown'] == 0
    for r in result['results']:
        assert all(t['original'] == result['text'][t['start']:t['end']] for t in r['tokens'])
        assert [t['id'] for t in r['tokens']] == client.app.state.lab.ev.encode(result['text'],r['kind'])


def test_invalid_requests_and_busy_guard(client):
    for models in [[],['bad_model'],[MODELS[0],MODELS[0]]]:
        assert client.post('/api/predict',json={'text':'The world','models':models}).status_code in (400,422)
    assert client.post('/api/predict',json={'text':' '*3,'models':list(MODELS)}).status_code == 400
    assert client.post('/api/predict',json={'text':'a'*5001,'models':list(MODELS)}).status_code == 422
    lab = client.app.state.lab
    lab.lock.acquire()
    try:
        assert client.post('/api/predict',json={'text':'The world','models':list(MODELS)}).status_code == 409
    finally:
        lab.lock.release()
    assert not any('/game' in p for p in client.get('/openapi.json').json()['paths'])


def test_cpu_inference_and_javascript_mime(client):
    cpu = LanguageLab(device='cpu')
    r = cpu.predict_text('The history of language',[MODELS[0]])
    assert r['predictions'][0]['winner']['probability'] > 0
    assert next(cpu.models[MODELS[0]].parameters()).device.type == 'cpu'
    dist = ROOT / 'demo/frontend/dist'
    if dist.exists():
        assert client.get('/').status_code == 200
        script = next((dist/'assets').glob('*.js'))
        response = client.get('/assets/'+script.name)
        assert response.headers['content-type'].startswith('text/javascript')


def finish_generation(client, jid):
    for _ in range(1500):
        result = client.get('/api/generate/'+jid).json()
        if result['status'] not in ('running','stopping'):
            return result
        time.sleep(.02)
    pytest.fail('Generation did not finish')


def test_real_generation_word_budget_both_tokenizers_and_seed(client):
    body = {'text':'The scientist wanted to understand how language',
            'models':['transformer_word_c128','transformer_subword_c128'], 'max_words':3}
    first = finish_generation(client, post(client,'/generate',body)['id'])
    assert first['status'] == 'done' and first['max_words'] == 3
    for output in first['outputs']:
        assert output['words'] == len(WORDS.findall(output['text'])) <= 3
        assert '<pad>' not in output['text'] and '<unk>' not in output['text']
        if output['reason'] == 'word_limit':
            assert output['words'] == 3
        assert output['prediction']['input_ids'] == client.app.state.lab.ev.encode(body['text'],output['kind'])
    again = finish_generation(client, post(client,'/generate',body)['id'])
    assert [o['text'] for o in again['outputs']] == [o['text'] for o in first['outputs']]
    for n in [0,101,3.5,'20']:
        assert client.post('/api/generate',json={**body,'max_words':n}).status_code == 422


class ScriptedModel(torch.nn.Module):
    """Forced tokens isolate boundary/EOS behavior while using real tokenizers."""
    def __init__(self, ids, gate=None):
        super().__init__()
        self.ids, self.calls, self.gate = ids, 0, gate

    def forward(self, x):
        if self.gate is not None:
            entered, release = self.gate
            entered.set()
            assert release.wait(5)
        # The first forward provides top-5; generation then starts at the first token.
        token = self.ids[min(max(0,self.calls-1),len(self.ids)-1)]
        self.calls += 1
        out = torch.full((*x.shape,30000),-1e9,device=x.device)
        out[...,token] = 0
        return out


def wait_lab(lab,jid):
    for _ in range(500):
        result = lab.generation(jid)
        if result['status'] not in ('running','stopping'):
            # The worker sets terminal status immediately before releasing compute.
            assert lab.lock.acquire(timeout=1)
            lab.lock.release()
            return result
        time.sleep(.01)
    pytest.fail('Scripted generation did not finish')


def test_word_count_excludes_punctuation_and_respects_early_eos():
    lab = LanguageLab(device='cpu')
    name = 'cnn_word_c64'
    lab.models[name] = ScriptedModel([lab.ev.vocab[t] for t in ['the',',','language','<eos>']])
    result = wait_lab(lab,lab.start_generation('The world',[name],2)['id'])['outputs'][0]
    assert result['text'] == 'the , language' and result['words'] == 2
    assert result['reason'] == 'word_limit'
    lab.models[name] = ScriptedModel([lab.ev.vocab['world'],lab.ev.vocab['<eos>']])
    result = wait_lab(lab,lab.start_generation('The world',[name],20)['id'])['outputs'][0]
    assert result['text'] == 'world' and result['words'] == 1 and result['reason'] == 'eos'


def test_bpe_budget_does_not_stop_at_first_piece_of_final_word():
    lab = LanguageLab(device='cpu')
    name = 'transformer_subword_c128'
    ids = lab.ev.bpe.encode(' electroencephalography and',add_special_tokens=False).ids
    assert len(ids) > 2
    lab.models[name] = ScriptedModel(ids+[lab.ev.configs['bpe']['eos_id']])
    result = wait_lab(lab,lab.start_generation('The scientist studied',[name],1)['id'])['outputs'][0]
    assert result['text'] == ' electroencephalography'
    assert result['words'] == 1 and result['tokens'] > 1 and result['reason'] == 'word_limit'


def test_stop_during_inference_releases_gpu_guard():
    lab = LanguageLab(device='cpu')
    entered, release = threading.Event(), threading.Event()
    name = 'cnn_word_c64'
    lab.models[name] = ScriptedModel([lab.ev.vocab['world']],(entered,release))
    job = lab.start_generation('The world',[name],100)
    assert entered.wait(2)
    assert lab.cancel_generation(job['id'])['status'] == 'stopping'
    release.set()
    result = wait_lab(lab,job['id'])
    assert result['status'] == 'cancelled'
    assert result['outputs'][0]['words'] == 0


def translation_fixture(lab, status='done', continuation='works.'):
    jid = 'translation-fixture'
    lab.jobs[jid] = {'text':'The scientist wanted to understand how language',
                     'cancel':threading.Event(), 'created':time.monotonic(), 'status':'done', 'outputs':[
        {'model':MODELS[0], 'kind':'word', 'text':continuation, 'status':status}]}
    return jid


def test_local_translation_of_full_result_and_ram_cache(client, monkeypatch):
    # Guard all HF HTTP calls; a cache-only translation must work without them.
    import huggingface_hub.file_download
    def no_network(*args, **kwargs):
        raise AssertionError('Translation tried to access the network')
    monkeypatch.setattr(huggingface_hub.file_download, '_request_wrapper', no_network)
    lab = client.app.state.lab
    jid = translation_fixture(lab)
    before = dict(lab.models)
    result = post(client,f'/generate/{jid}/translate',{'model':MODELS[0]})
    assert result['source_text'] == 'The scientist wanted to understand how language works.'
    assert 'ngôn ngữ' in result['translation'].lower()
    assert result['direction'] == 'en-vi' and result['chunks'] == 1
    assert result['model'] == 'Helsinki-NLP/opus-mt-en-vi'
    assert lab.jobs[jid]['outputs'][0]['text'] == 'works.'
    assert lab.models == before  # Never overwrite evaluated model weights.
    assert next(lab.translator.model.parameters()).device.type == 'cpu'
    again = post(client,f'/generate/{jid}/translate',{'model':MODELS[0]})
    assert again['cached'] and again['translation'] == result['translation']


def test_translation_rejects_incomplete_missing_and_busy_results(client):
    lab = client.app.state.lab
    jid = translation_fixture(lab,status='running')
    path = f'/api/generate/{jid}/translate'
    assert client.post(path,json={'model':MODELS[0]}).status_code == 400
    translation_fixture(lab,continuation='')
    assert client.post(path,json={'model':MODELS[0]}).status_code == 400
    translation_fixture(lab)
    assert client.post(path,json={'model':'bad-model'}).status_code == 400
    assert client.post('/api/generate/missing/translate',json={'model':MODELS[0]}).status_code == 400
    lab.translator.lock.acquire()
    try:
        assert client.post(path,json={'model':MODELS[0]}).status_code == 409
    finally:
        lab.translator.lock.release()


def test_translation_chunking_keeps_all_source_content(client):
    translator = client.app.state.lab.translator
    translator.load()
    text = ('The scientist studied language, memory and music. ' * 100).strip()
    chunks = translator.split_text(text)
    assert len(chunks) > 1
    assert ''.join(''.join(chunks).split()) == ''.join(text.split())
    assert all(len(translator.tokenizer.encode('>>vie<< '+chunk)) <= 240 for chunk in chunks)


def test_translation_missing_setup_has_friendly_error(client, monkeypatch):
    from demo.backend.translation import TranslationUnavailable
    lab = client.app.state.lab
    jid = translation_fixture(lab)
    def unavailable(text):
        raise TranslationUnavailable('Bộ dịch chưa sẵn sàng trên máy này.')
    monkeypatch.setattr(lab.translator,'translate',unavailable)
    response = client.post(f'/api/generate/{jid}/translate',json={'model':MODELS[0]})
    assert response.status_code == 503
    assert 'Bộ dịch' in response.json()['detail']
    assert not lab.translator.lock.locked()
