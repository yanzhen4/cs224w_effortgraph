"""Freeze quality/fold_0's selection for every objective and future router."""
import collections
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
CONFIGS = [(m, e) for m in ('gpt-5-nano', 'gpt-5-mini', 'gpt-5') for e in ('low', 'medium', 'high')]
SETTINGS = {'quality': (1, 0), 'balanced': (0.5, 0.5), 'cost': (0.2, 0.8)}


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main():
    source = ROOT / 'data/combined_v2_800.jsonl'
    score_path = ROOT / 'runs/full/scores.jsonl'
    selection = ROOT / 'data/sampled_v2_balance/quality/fold_0/manifest.json'
    old = json.loads(selection.read_text())
    rows = read(source)
    lookup = {(s['sample_id'], s['model'], s['effort']): s for s in read(score_path)}
    pool = [q for q in rows if q['fold'] != 0]
    test = [q for q in rows if q['fold'] == 0]
    removed_ids = set(old['removed_ids'])
    train = [q for q in pool if q['sample_id'] not in removed_ids]
    removed = [q for q in pool if q['sample_id'] in removed_ids]
    assert len(train) == len(removed) == 320 and len(test) == 160
    assert len({q['sample_id'] for q in train + test + removed}) == 800
    assert collections.Counter(q['dataset'] for q in train) == {'livebench': 100, 'supergpqa': 120, 'mmlu_pro': 100}
    responses = [lookup[q['sample_id'], m, e] for q in pool for m, e in CONFIGS]
    p0, p1 = min(s['score'] for s in responses), max(s['score'] for s in responses)
    c0, c1 = min(math.log(s['cost_usd']) for s in responses), max(math.log(s['cost_usd']) for s in responses)
    labels = {}
    for setting, (alpha, beta) in SETTINGS.items():
        gold = {}
        for q in pool:
            values = [lookup[q['sample_id'], m, e] for m, e in CONFIGS]
            rewards = [alpha * (s['score']-p0)/(p1-p0) - beta * (math.log(s['cost_usd'])-c0)/(c1-c0) for s in values]
            gold[q['sample_id']] = min(range(9), key=lambda k: (-rewards[k], values[k]['cost_usd'], k))
        if setting == 'quality':
            assert all(gold[q] == 0 for q in removed_ids)
        labels[setting] = {q['sample_id']: gold[q['sample_id']] for q in train}
    for name, subset in [('train', train), ('test', test)]:
        # fold is historical metadata; split is the authoritative v3 membership.
        (OUT / f'{name}.jsonl').write_text(''.join(json.dumps({**q, 'split': name}, ensure_ascii=False)+'\n' for q in subset))
    counts = {name: dict(collections.Counter(q['dataset'] for q in subset)) for name, subset in [('train', train), ('test', test), ('removed', removed)]}
    manifest = {'version': 'sampled_v3_fixed', 'test_fold': 0, 'selection_setting': 'quality', 'selection_seed': 224,
                'configs': CONFIGS, 'settings': SETTINGS,
                'normalizer': {'score_min': p0, 'score_max': p1, 'log_cost_min': c0, 'log_cost_max': c1},
                'normalization_source': 'original fold_0 training pool (640 questions)',
                'train_ids': [q['sample_id'] for q in train], 'test_ids': [q['sample_id'] for q in test],
                'removed_ids': sorted(removed_ids), 'dataset_counts': counts,
                'train_gold_labels': labels,
                'label_counts': {s: [sum(k == i for k in gold.values()) for i in range(9)] for s, gold in labels.items()},
                'sources_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (source, score_path, selection)},
                'files_sha256': {f'{n}.jsonl': hashlib.sha256((OUT / f'{n}.jsonl').read_bytes()).hexdigest() for n in ('train', 'test')}}
    (OUT / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({'counts': counts, 'label_counts': manifest['label_counts']}, indent=2))


if __name__ == '__main__':
    main()
