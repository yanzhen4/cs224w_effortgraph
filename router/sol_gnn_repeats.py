"""Paired training-only replication of the fixed-width GNN objective ablation."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import sol_continuous_gnn as gnn
import sol_experiment as exp


OBJECTIVES = ('outcomes', 'expected_regret')
EPOCH = 20
MARGIN = 0.015


def evaluate_seed(initialization, split, context, fold_repeats, modes):
    values = {'fixed': []}
    for objective in OBJECTIVES:
        values.update({objective + '/' + mode: [] for mode in modes})
    for repeat in range(fold_repeats):
        for fit, holdout in exp.stratified_folds(split.train.group, 440 + repeat):
            x_fit, x_hold = split.train.take(fit), split.train.take(holdout)
            y_fit, y_hold = split.train_y.take(fit), split.train_y.take(holdout)
            actual = exp.reward_cube(y_hold, y_fit.normalizer())
            fixed = exp.actions_for_query(x_hold, x_fit, y_fit, {'family': 'global'})
            values['fixed'].append(exp.picked_values(actual, fixed))
            for objective in OBJECTIVES:
                for mode in modes:
                    predicted, _ = gnn.train(context, x_fit, y_fit, x_hold, mode, (EPOCH,),
                                             objective=objective, init_seed=initialization)
                    chosen = exp.choose_actions(predicted[EPOCH], y_fit, {'margin': MARGIN})
                    picks = fixed.copy()
                    picks[:, 1] = chosen[:, 1]
                    values[objective + '/' + mode].append(exp.picked_values(actual, picks))
    return {name: exp.metrics(np.concatenate(rewards)) for name, rewards in values.items()}


def expired(deadline):
    return deadline is not None and datetime.now(timezone.utc) >= deadline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, default=12)
    parser.add_argument('--fold-repeats', type=int, default=2)
    parser.add_argument('--topology-only', action='store_true', help='Preserve edges with constant response attributes.')
    parser.add_argument('--until', type=datetime.fromisoformat, help='Skip remaining initializations after this UTC timestamp.')
    parser.add_argument('--output', type=Path, default=exp.OUTPUT)
    parser.add_argument('--descriptions', type=Path, default=exp.ROOT / 'runs/router/graph_mlp_full380_seed0')
    args = parser.parse_args()
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError('Continuous GNN replication uses CUDA')
    if args.until is not None and args.until.tzinfo is None:
        parser.error('--until requires a timezone offset')
    split, context = exp.load_split(), gnn.Context(args.descriptions)
    digest = hashlib.sha256(Path(__file__).read_bytes() + Path(gnn.__file__).read_bytes() + exp.MANIFEST.read_bytes()).hexdigest()
    modes = ('topology_only',) if args.topology_only else gnn.MODES
    variant = 'topology' if args.topology_only else 'initializations'
    scratch = exp.ROOT.parent / '.cache/sol_3h_20261205/gnn_repeats' / f'{digest[:12]}_{variant}_folds{args.fold_repeats}'
    results = []
    for seed in range(args.seeds):
        path = scratch / f'{seed}.json'
        if path.exists():
            scores = json.loads(path.read_text())
        elif expired(args.until):
            break
        else:
            scores = evaluate_seed(seed, split, context, args.fold_repeats, modes)
            exp.dumps(path, scores)
        results.append({'initialization': seed, 'metrics': scores})
        print(seed, 'complete', {name: row['composite'] for name, row in scores.items()}, flush=True)
    if not results:
        raise RuntimeError('No completed GNN replicates')
    summary = {}
    for name in results[0]['metrics']:
        values = np.array([[row['metrics'][name][s] for s in exp.SETTINGS] for row in results])
        diff = np.array([row['metrics'][name]['composite'] - row['metrics']['fixed']['composite'] for row in results])
        summary[name] = {'reward': exp.metrics(values), 'paired_composite_gain': float(diff.mean()),
                         'sd_across_initializations': float(diff.std(ddof=1)) if len(diff) > 1 else None}
    payload = {'validation_trials': 0, 'epoch': EPOCH, 'margin': MARGIN, 'fold_repeats': args.fold_repeats,
               'planned_initializations': args.seeds, 'completed_initializations': len(results),
               'only_balanced_is_adaptive': True, 'summary': summary, 'replicates': results, 'code_sha256': digest,
               'modes': modes}
    exp.dumps(args.output / f'analysis_gnn_{variant}.json', payload)


if __name__ == '__main__':
    main()
