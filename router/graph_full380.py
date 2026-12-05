"""Width sweep on all 380 training questions; reuse the original 100 test questions as validation."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

import graph_capacity as experiment
from graph_mlp_head import MLPGraphRouter
import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--widths', nargs='+', type=int, default=[16, 32, 64, 128])
    ap.add_argument('--epochs', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--head', choices=['mlp', 'dot'], default='mlp')
    ap.add_argument('--output', default='graph_mlp_full380_seed0')
    args = ap.parse_args()
    assert torch.cuda.is_available()
    torch.set_num_threads(2)
    if args.head == 'mlp':
        experiment.GraphRouter = MLPGraphRouter
    out = experiment.data.RUNS / 'router' / args.output
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / 'runner.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    table = experiment.data.load()
    manifest_path = experiment.ROOT / 'data/sampled_v4_balance/fixed_380_100/manifest.json'
    manifest = json.loads(manifest_path.read_text())
    index = {q: i for i, q in enumerate(table.ids)}
    train = np.array([index[q] for q in manifest['train_ids']])
    valid = np.array([index[q] for q in manifest['test_ids']])
    assert len(train) == 380 and len(valid) == 100 and not set(train) & set(valid)
    config = {**vars(args), 'training_questions': 380, 'validation_questions': 100,
              'evaluation_role': 'original fixed test set reused as validation at user request',
              'selection': 'highest mean final-epoch reward across three settings; tie favors smaller width',
              'train_ids': manifest['train_ids'], 'validation_ids': manifest['test_ids'],
              'torch': torch.__version__, 'pyg': experiment.torch_geometric.__version__,
              'gpu': torch.cuda.get_device_name(),
              'split_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
              'code_sha256': {p: hashlib.sha256((experiment.ROOT / 'router' / p).read_bytes()).hexdigest()
                             for p in ('graph_full380.py', 'graph_capacity.py', 'graph_mlp_head.py')}}
    if (out / 'config.json').exists():
        assert json.loads((out / 'config.json').read_text()) == config
    else:
        experiment.write_json(out / 'config.json', config)
    features, group_ids = experiment.description_features(table, torch.device('cuda'), out)
    norm = experiment.data.Normalizer(table.P[train], table.C[train])
    reward_matrices = {s: norm.reward(table.P[valid], table.C[valid], a, b)
                       for s, (a, b) in experiment.SETTINGS.items()}
    references = {}
    for k, (model, effort) in enumerate(experiment.data.CONFIGS):
        values = {s: float(v[:, k].mean()) for s, v in reward_matrices.items()}
        references[f'{model} {effort}'] = {**values, 'composite': sum(values.values()) / 3}
    oracle = experiment.data.best(table.P[valid], table.C[valid])
    values = {s: float(v[np.arange(len(valid)), oracle].mean()) for s, v in reward_matrices.items()}
    references['Oracle: highest score, then lowest cost'] = {**values, 'composite': sum(values.values()) / 3}
    summary = {'evaluation_role': config['evaluation_role'], 'widths': {}, 'references': references}
    status = {'state': 'running', 'pid': os.getpid(), 'started': time.time(), 'completed': []}
    try:
        for width in args.widths:
            values = {}
            for setting in experiment.SETTINGS:
                status['current'] = f'width_{width}/{setting}'
                experiment.write_json(out / 'status.json', status)
                values[setting] = experiment.run_job(width, setting, train, valid, table, features,
                    group_ids, args, out / f'width_{width}' / setting)
                status['completed'].append(status['current'])
            summary['widths'][str(width)] = {'results': values, 'parameters': values['quality']['parameters'],
                                            'composite': sum(v['reward'] for v in values.values()) / 3}
            experiment.write_json(out / 'summary.json', summary)
        best = max(args.widths, key=lambda w: (summary['widths'][str(w)]['composite'], -w))
        summary['selected_width'] = best
        fixed = {k: v for k, v in references.items() if not k.startswith('Oracle:')}
        summary['best_fixed'] = max(fixed, key=lambda k: fixed[k]['composite'])
        summary['improvement_over_best_fixed'] = summary['widths'][str(best)]['composite'] - fixed[summary['best_fixed']]['composite']
        experiment.write_json(out / 'summary.json', summary)
        lines = ['# GNN + MLP head：380 训练 / 100 验证', '',
                 '原固定 100 道测试题改作验证集，用于比较宽度。seed=0，1,000 epochs，最终 checkpoint。', '',
                 '| 宽度 | 参数量 | 质量优先 | 均衡 | 省钱优先 | 综合分 |', '|---|---:|---:|---:|---:|---:|']
        for width in args.widths:
            row = summary['widths'][str(width)]
            lines.append(f'| {width} | {row["parameters"]:,} | ' + ' | '.join(
                f'{row["results"][s]["reward"]:.4f}' for s in experiment.SETTINGS) + f' | {row["composite"]:.4f} |')
        lines += ['', '| 固定策略 | 质量优先 | 均衡 | 省钱优先 | 综合分 |', '|---|---:|---:|---:|---:|']
        for name, row in references.items():
            lines.append('| ' + name + ' | ' + ' | '.join(f'{row[s]:.4f}' for s in experiment.SETTINGS) + f' | {row["composite"]:.4f} |')
        (out / 'README.md').write_text('\n'.join(lines) + '\n')
        status['state'] = 'complete'
    except Exception as exc:
        status['state'] = 'failed'; status['error'] = repr(exc)
        raise
    finally:
        status['updated'] = time.time()
        experiment.write_json(out / 'status.json', status)


if __name__ == '__main__':
    main()
