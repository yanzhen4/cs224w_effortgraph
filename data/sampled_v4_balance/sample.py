"""Remove 320 universally nano-low questions, then create shared five-fold splits."""
import collections
import hashlib
import json
import math
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SEED = 224
CONFIGS = [(m, e) for m in ('gpt-5-nano', 'gpt-5-mini', 'gpt-5')
           for e in ('low', 'medium', 'high')]
SETTINGS = {'quality': (1, 0), 'balanced': (.5, .5), 'cost': (.2, .8)}
QUOTAS = {'livebench': 100, 'supergpqa': 120, 'mmlu_pro': 100}


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def rows_out(path, rows):
    path.write_text(''.join(json.dumps(q, ensure_ascii=False) + '\n' for q in rows))


def main():
    source = ROOT / 'data/combined_v2_800.jsonl'
    score_path = ROOT / 'runs/full/scores.jsonl'
    rows, scores = read(source), read(score_path)
    lookup = {(s['sample_id'], s['model'], s['effort']): s for s in scores}
    assert len(lookup) == len(scores) == len(rows) * 9

    def normalizer(subset):
        v = [lookup[q['sample_id'], m, e] for q in subset for m, e in CONFIGS]
        return dict(score_min=min(s['score'] for s in v), score_max=max(s['score'] for s in v),
                    log_cost_min=min(math.log(s['cost_usd']) for s in v),
                    log_cost_max=max(math.log(s['cost_usd']) for s in v))

    def labels(subset, norm):
        result = {s: {} for s in SETTINGS}
        for q in subset:
            v = [lookup[q['sample_id'], m, e] for m, e in CONFIGS]
            for setting, (a, b) in SETTINGS.items():
                reward = [a * (s['score'] - norm['score_min']) / (norm['score_max'] - norm['score_min'])
                          - b * (math.log(s['cost_usd']) - norm['log_cost_min']) /
                          (norm['log_cost_max'] - norm['log_cost_min']) for s in v]
                result[setting][q['sample_id']] = min(range(9), key=lambda k: (-reward[k], v[k]['cost_usd'], k))
        return result

    norm = normalizer(rows)
    gold = labels(rows, norm)
    candidates = {q['sample_id'] for q in rows if all(gold[s][q['sample_id']] == 0 for s in SETTINGS)}
    removed, allocations = set(), {}
    for dataset, quota in QUOTAS.items():
        groups = collections.defaultdict(list)
        for q in rows:
            if q['dataset'] == dataset:
                groups[q['task_group']].append(q['sample_id'])
        eligible = {g: sorted(set(ids) & candidates) for g, ids in groups.items()}
        total = sum(map(len, groups.values()))
        target = {g: quota * len(ids) / total for g, ids in groups.items()}
        take = {g: min(math.floor(target[g]), len(eligible[g])) for g in groups}
        assert sum(map(len, eligible.values())) >= quota
        while sum(take.values()) < quota:
            g = min((g for g in groups if take[g] < len(eligible[g])), key=lambda g: (take[g] - target[g], g))
            take[g] += 1
        for g in sorted(groups):
            removed.update(random.Random(f'{SEED}/v4/remove/{g}').sample(eligible[g], take[g]))
            allocations[g] = {'before': len(groups[g]), 'eligible': len(eligible[g]),
                              'removed': take[g], 'after': len(groups[g]) - take[g]}
    kept = [q for q in rows if q['sample_id'] not in removed]
    assert len(removed) == 320 and len(kept) == 480 and removed <= candidates

    # Exact dataset quotas per fold; balance label tuples and task groups within them.
    assignment = {}
    for dataset in QUOTAS:
        subset = [q for q in kept if q['dataset'] == dataset]
        capacity = len(subset) // 5
        assert len(subset) % 5 == 0
        strata = collections.defaultdict(list)
        for q in subset:
            key = (q['task_group'], tuple(gold[s][q['sample_id']] for s in SETTINGS))
            strata[key].append(q['sample_id'])
        counts = [0] * 5
        group_counts = collections.defaultdict(lambda: [0] * 5)
        label_counts = collections.defaultdict(lambda: [0] * 5)
        rng = random.Random(f'{SEED}/v4/folds/{dataset}')
        for (group, label), ids in sorted(strata.items(), key=lambda x: (-len(x[1]), x[0])):
            ids = sorted(ids)
            rng.shuffle(ids)
            stratum_counts = [0] * 5
            for qid in ids:
                available = [f for f in range(5) if counts[f] < capacity]
                rng.shuffle(available)
                f = min(available, key=lambda f: (stratum_counts[f], group_counts[group][f], label_counts[label][f], counts[f]))
                assignment[qid] = f
                counts[f] += 1
                stratum_counts[f] += 1
                group_counts[group][f] += 1
                label_counts[label][f] += 1
        assert counts == [capacity] * 5
    kept = [{**q, 'source_fold': q['fold'], 'fold': assignment[q['sample_id']]} for q in kept]
    rows_out(OUT / 'all.jsonl', kept)
    statistics = {s: {'before': [sum(k == i for k in gold[s].values()) for i in range(9)],
                      'after': [sum(gold[s][q['sample_id']] == i for q in kept) for i in range(9)]}
                  for s in SETTINGS}
    manifest = {'version': 'sampled_v4_balance', 'seed': SEED, 'configs': CONFIGS, 'settings': SETTINGS,
                'selection': 'remove only questions whose gold label is nano low in all three settings',
                'selection_normalizer': norm, 'selection_normalization_source': 'original 800 questions',
                'dataset_removal_quotas': QUOTAS, 'groups': allocations,
                'eligible_ids': sorted(candidates), 'removed_ids': sorted(removed),
                'retained_ids': [q['sample_id'] for q in kept], 'label_counts': statistics,
                'sources_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in (source, score_path)}, 'folds': []}
    for f in range(5):
        train, test = [q for q in kept if q['fold'] != f], [q for q in kept if q['fold'] == f]
        assert len(train) == 384 and len(test) == 96
        folder = OUT / f'fold_{f}'
        folder.mkdir(exist_ok=True)
        fold_norm = normalizer(train)
        fold_gold = labels(kept, fold_norm)
        rows_out(folder / 'train.jsonl', train)
        rows_out(folder / 'test.jsonl', test)
        split = {'fold': f, 'normalizer': fold_norm, 'normalization_source': 'this fold training questions only'}
        for name, subset in [('train', train), ('test', test)]:
            split[f'{name}_ids'] = [q['sample_id'] for q in subset]
            split[f'{name}_gold_labels'] = {s: {q['sample_id']: fold_gold[s][q['sample_id']] for q in subset} for s in SETTINGS}
        write(folder / 'manifest.json', split)
        manifest['folds'].append({'fold': f, 'train': len(train), 'test': len(test),
                                  'test_dataset_counts': dict(collections.Counter(q['dataset'] for q in test))})
    manifest['files_sha256'] = {str(p.relative_to(OUT)): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sorted(OUT.rglob('*.jsonl'))}
    write(OUT / 'manifest.json', manifest)
    lines = ['# 统一筛选后的 480 题', '',
             '- 从原始 800 题中，删除 320 道在三个 setting 下都选择 GPT-5-nano low 的题。',
             '- seed=224；按 dataset 配额删除，并尽量保持 task group 比例。',
             '- 保留 LiveBench 150、SuperGPQA 180、MMLU-Pro 150。',
             '- 当前使用 [fixed_380_100](fixed_380_100/README.md)：380 题训练、100 题测试。此前五折保留作历史划分。',
             '- 筛选和下表使用原 800 题的归一化参数；各折训练标签和评估使用该折 384 道训练题的归一化参数。',
             '- `all.jsonl` 保存题目；`fold_*/` 保存划分及标签；`manifest.json` 保存删题 ID 和统计；`sample.py` 可复现。',
             '- `fold` 为新五折编号，`source_fold` 保留旧编号。原始题库与历史实验保留。', '',
             '| 模型＋effort | 质量优先 | 质量/成本均衡 | 省钱优先 |', '|---|---:|---:|---:|']
    for k, (m, e) in enumerate(CONFIGS):
        lines.append('| ' + m + ' ' + e + ' | ' + ' | '.join(f"{statistics[s]['after'][k]} ({statistics[s]['after'][k]/480:.2%})" for s in SETTINGS) + ' |')
    (OUT / 'README.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({'remaining': len(kept), 'removed': len(removed), 'statistics': statistics, 'groups': allocations}, indent=2))


if __name__ == '__main__':
    main()
