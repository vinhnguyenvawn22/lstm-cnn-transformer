"""One-time download to the normal HF cache; never download during a demo."""
from huggingface_hub import snapshot_download
from .translation import MODEL_ID, REVISION

if __name__ == '__main__':
    location = snapshot_download(repo_id=MODEL_ID, revision=REVISION, allow_patterns=[
        'config.json', 'generation_config.json', 'pytorch_model.bin',
        'source.spm', 'target.spm', 'tokenizer_config.json', 'vocab.json', 'README.md'])
    print('Translation model ready in local cache:', location)
