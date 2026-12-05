"""Encode fixed-split text with a second, offline retrieval encoder."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from data import ROOT
from sol_views import MANIFEST, load_questions


MODEL = 'Qwen/Qwen3-Embedding-0.6B'
REVISION = '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3'
FILE = ROOT / 'runs/router/sol_3h_20261205/qwen_embeddings.npz'
INSTRUCTIONS = ('Retrieve benchmark questions with similar topics and solution methods.',
                'Retrieve questions that require a similar kind and amount of reasoning to solve.')


def load_embeddings(ids):
    with np.load(FILE) as payload:
        assert list(payload['ids']) == ids
        assert payload['revision'].item() == REVISION
        return payload['embeddings']


def embed(questions, tokenizer, model, device, torch):
    length = np.array([len(text) for text in questions])
    order = np.argsort(length, kind='stable')
    features = np.empty((len(questions), model.config.hidden_size), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(order), 24):
            rows = order[start:start + 24]
            batch = tokenizer([questions[i] for i in rows], padding=True, truncation=True,
                              max_length=2048, return_tensors='pt').to(device)
            hidden = model(**batch, use_cache=False).last_hidden_state[:, -1].float()
            features[rows] = torch.nn.functional.normalize(hidden, dim=1).cpu().numpy()
    return features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--output', type=Path, default=FILE)
    args = parser.parse_args()
    cache = ROOT.parent / '.cache/huggingface'
    os.environ['HF_HOME'] = str(cache)
    os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    if args.prepare:
        from huggingface_hub import snapshot_download
        print(snapshot_download(MODEL, revision=REVISION, cache_dir=cache / 'hub', token=False,
                                allow_patterns=['*.json', '*.txt', '*.safetensors']), flush=True)
        return
    os.environ['HF_HUB_OFFLINE'] = '1'
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(4)
    config = {'revision': REVISION, 'cache_dir': str(cache / 'hub'), 'local_files_only': True, 'token': False}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, padding_side='left', **config)
    dtype = torch.bfloat16 if args.device == 'cuda' else torch.float32
    model = AutoModel.from_pretrained(MODEL, dtype=dtype, **config).to(args.device).eval()
    manifest = json.loads(MANIFEST.read_text())
    ids = manifest['train_ids'] + manifest['test_ids']
    rows = load_questions(ids)
    texts = [question + ('\n' + '\n'.join(options) if options else '') for question, options in rows]
    vectors = [embed([f'Instruct: {instruction}\nQuery: {query}' for query in texts], tokenizer,
                     model, args.device, torch) for instruction in INSTRUCTIONS]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix('.tmp.npz')
    np.savez_compressed(temp, ids=ids, embeddings=np.stack(vectors, axis=1), revision=REVISION,
                        instructions=INSTRUCTIONS)
    temp.replace(args.output)
    print(f'{len(ids)} queries and {len(INSTRUCTIONS)} prompt views → {args.output}', flush=True)


if __name__ == '__main__':
    main()
