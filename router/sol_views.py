"""Build offline MiniLM features for the question body and its unlabelled options."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from data import DEFAULT_SET, ROOT


REVISION = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
MANIFEST = ROOT / 'data/sampled_v4_balance/fixed_380_100/manifest.json'
VIEW_FILE = ROOT / 'runs/router/sol_3h_20261205/query_views.npz'
WINDOW = 224


def load_questions(ids):
    selected = set(ids)
    values = {}
    with DEFAULT_SET.open() as source:
        for line in source:
            row = json.loads(line)
            if row['sample_id'] in selected:
                rec = row['record']
                body = rec['turns'][0] if row['dataset'] == 'livebench' else rec['question']
                values[row['sample_id']] = (body, rec.get('options', ()))
    return [values[sample_id] for sample_id in ids]


def load_views(ids, source=VIEW_FILE):
    from sol_features import QueryViews, lexical_features

    with np.load(source) as cached:
        assert list(cached['ids']) == ids
        assert cached['encoder_revision'].item() == REVISION
        body, choice, stats = (cached[field] for field in ('body', 'choice', 'choice_stats'))
    lexical = np.stack([lexical_features(body) for body, _ in load_questions(ids)])
    return QueryViews(body, choice, stats, lexical)


def encode(texts, model, tokenizer, device, torch, segment='all'):
    tokens = tokenizer(texts, add_special_tokens=False, truncation=False, verbose=False)['input_ids']
    spans = []
    sizes = []
    for sequence in tokens:
        if segment == 'head':
            windows = [sequence[:WINDOW]]
        elif segment == 'tail':
            windows = [sequence[-WINDOW:]]
        else:
            windows = [sequence[j:j + WINDOW] for j in range(0, len(sequence), WINDOW)] or [[]]
        sizes.append([max(len(window), 1) for window in windows])
        spans.extend({'input_ids': [tokenizer.cls_token_id, *window, tokenizer.sep_token_id]}
                     for window in windows)
    embedded = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(spans), 64):
            batch = tokenizer.pad(spans[start:start + 64], return_tensors='pt').to(device)
            hidden = model(**batch).last_hidden_state
            mask = batch['attention_mask'].unsqueeze(-1)
            means = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
            embedded.extend(means.cpu().numpy())
    flat = np.array(embedded)
    result = []
    offset = 0
    for weights in sizes:
        current = np.average(flat[offset:offset + len(weights)], weights=weights, axis=0)
        result.append(current / max(np.linalg.norm(current), 1e-12))
        offset += len(weights)
    return np.array(result, dtype=np.float32)


def summarize_options(bodies, all_options, counts):
    option_mean = np.zeros_like(bodies)
    option_stats = np.zeros((len(bodies), 6), dtype=np.float32)
    offset = 0
    for row, count in enumerate(counts):
        if count >= 2:
            options = all_options[offset:offset + count]
            option_mean[row] = options.mean(axis=0)
            option_mean[row] /= max(np.linalg.norm(option_mean[row]), 1e-12)
            relatedness = np.sort(options @ bodies[row])
            agreement = (options @ options.T)[np.triu_indices(count, k=1)]
            option_stats[row] = [relatedness.mean(), relatedness.std(), relatedness[-1],
                                 relatedness[-1] - relatedness[-2], agreement.mean(), agreement.std()]
        offset += count
    return option_mean, option_stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu', choices=('cpu', 'cuda'))
    parser.add_argument('--output', type=Path, default=VIEW_FILE)
    args = parser.parse_args()
    cache = ROOT.parent / '.cache/huggingface'
    os.environ.setdefault('HF_HOME', str(cache))
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(4)
    manifest = json.loads(MANIFEST.read_text())
    ids = manifest['train_ids'] + manifest['test_ids']
    rows = load_questions(ids)
    model_id = 'sentence-transformers/all-MiniLM-L6-v2'
    options = {'revision': REVISION, 'cache_dir': str(cache / 'hub'), 'local_files_only': True}
    tokenizer = AutoTokenizer.from_pretrained(model_id, **options)
    model = AutoModel.from_pretrained(model_id, **options).to(args.device)
    bodies = encode([body for body, _ in rows], model, tokenizer, args.device, torch)
    options = encode([option for _, row_options in rows for option in row_options], model,
                     tokenizer, args.device, torch)
    option_mean, option_stats = summarize_options(bodies, options, [len(seg) for _, seg in rows])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix('.tmp.npz')
    np.savez_compressed(temp, ids=ids, body=bodies, choice=option_mean, choice_stats=option_stats,
                        encoder_revision=REVISION, context_window=WINDOW)
    temp.replace(args.output)
    print(f'{len(ids)} text-only queries, {len(options)} options → {args.output}', flush=True)


if __name__ == '__main__':
    main()
