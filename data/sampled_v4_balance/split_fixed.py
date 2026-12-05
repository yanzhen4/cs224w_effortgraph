"""Create the shared 380/100 split from the retained 480 questions."""
import collections
import hashlib
import json
import math
import random
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
SEED = 224


def allocate(sizes, count):
    total = sum(sizes.values())
    targets = {k: count * n / total for k, n in sizes.items()}
    result = {k: math.floor(v) for k, v in targets.items()}
    for k in sorted(sizes, key=lambda k: (-(targets[k] - result[k]), str(k)))[:count - sum(result.values())]:
        result[k] += 1
    return result


def main():
    rows = [json.loads(x) for x in (OUT / 'all.jsonl').read_text().splitlines()]
    parent = json.loads((OUT / 'manifest.json').read_text())
    configs, settings = parent['configs'], parent['settings']
    scores = [json.loads(x) for x in (ROOT / 'runs/full/scores.jsonl').read_text().splitlines()]
    lookup = {(s['sample_id'], s['model'], s['effort']): s for s in scores}

    def gold(subset, norm):
        labels = {s: {} for s in settings}
        for q in subset:
            values = [lookup[q['sample_id'], m, e] for m, e in configs]
            for s, (a, b) in settings.items():
                reward = [a * (v['score'] - norm['score_min']) / (norm['score_max'] - norm['score_min'])
                          - b * (math.log(v['cost_usd']) - norm['log_cost_min']) /
                          (norm['log_cost_max'] - norm['log_cost_min']) for v in values]
                labels[s][q['sample_id']] = min(range(9), key=lambda k: (-reward[k], values[k]['cost_usd'], k))
        return labels

    selection_gold = gold(rows, parent['selection_normalizer'])
    dataset_quota = allocate(collections.Counter(q['dataset'] for q in rows), 100)
    test_ids = set()
    for dataset, n in dataset_quota.items():
        groups = collections.defaultdict(list)
        for q in rows:
            if q['dataset'] == dataset:
                groups[q['task_group']].append(q)
        group_quota = allocate({g: len(v) for g, v in groups.items()}, n)
        for group, subset in sorted(groups.items()):
            strata = collections.defaultdict(list)
            for q in subset:
                strata[tuple(selection_gold[s][q['sample_id']] for s in settings)].append(q['sample_id'])
            take = allocate({k: len(v) for k, v in strata.items()}, group_quota[group])
            for label, ids in sorted(strata.items()):
                test_ids.update(random.Random(f'{SEED}/fixed/{group}/{label}').sample(sorted(ids), take[label]))
    # Explicit split replaces historical fold membership for this experiment.
    rows = [{k: v for k, v in q.items() if k not in ('fold', 'pilot')} for q in rows]
    train = [{**q, 'split': 'train'} for q in rows if q['sample_id'] not in test_ids]
    test = [{**q, 'split': 'test'} for q in rows if q['sample_id'] in test_ids]
    assert len(train) == 380 and len(test) == 100
    values = [lookup[q['sample_id'], m, e] for q in train for m, e in configs]
    norm = {'score_min': min(v['score'] for v in values), 'score_max': max(v['score'] for v in values),
            'log_cost_min': min(math.log(v['cost_usd']) for v in values),
            'log_cost_max': max(math.log(v['cost_usd']) for v in values)}
    labels = gold(rows, norm)
    dest = OUT / 'fixed_380_100'
    dest.mkdir(exist_ok=True)
    manifest = {'version': 'v4_fixed_380_100', 'seed': SEED, 'configs': configs, 'settings': settings,
                'normalizer': norm, 'normalization_source': '380 training questions',
                'selection_manifest_sha256': hashlib.sha256((OUT / 'manifest.json').read_bytes()).hexdigest(),
                'dataset_counts': {}, 'label_counts': {}}
    for name, subset in [('train', train), ('test', test)]:
        (dest / f'{name}.jsonl').write_text(''.join(json.dumps(q, ensure_ascii=False) + '\n' for q in subset))
        manifest[f'{name}_ids'] = [q['sample_id'] for q in subset]
        manifest[f'{name}_gold_labels'] = {s: {q['sample_id']: labels[s][q['sample_id']] for q in subset} for s in settings}
        manifest['dataset_counts'][name] = dict(collections.Counter(q['dataset'] for q in subset))
        manifest['label_counts'][name] = {s: [sum(labels[s][q['sample_id']] == k for q in subset) for k in range(9)] for s in settings}
    manifest['files_sha256'] = {f'{name}.jsonl': hashlib.sha256((dest / f'{name}.jsonl').read_bytes()).hexdigest() for name in ('train', 'test')}
    (dest / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    (dest / 'README.md').write_text('# 当前固定划分：380 训练 / 100 测试\n\n'
        '从统一筛选后的 480 题中，按 dataset、task group 和三个 setting 的标签组合分层抽样，seed=224。\n\n'
        '- Frozen、Two-Stage、Joint 共用题目和标签，训练 seed=0。\n'
        '- 训练：LiveBench 119、SuperGPQA 142、MMLU-Pro 119。\n'
        '- 测试：LiveBench 31、SuperGPQA 38、MMLU-Pro 31。\n'
        '- Reward 归一化参数仅使用这 380 道训练题计算。\n'
        '- `train.jsonl`、`test.jsonl` 保存题目；`manifest.json` 保存标签和统计。\n'
        '- 复现：`python data/sampled_v4_balance/split_fixed.py`。此前五折保留作历史划分。\n')
    print(json.dumps(manifest['dataset_counts'], indent=2))


if __name__ == '__main__':
    main()
