"""Training-only evaluation of shrunk dataset-specific selectors for balanced reward."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

import sol_experiment as exp
from sol_stability import evaluate_catalog, task_folds


FIXED = {'family': 'global'}
CATALOG = (FIXED, {'family': 'prior', 'group_strength': 20},
           {'family': 'views', 'graph': 'body', 'score_ridge': 6, 'margin': 0.015},
           {'family': 'hierarchical', 'strength': 1.5, 'lexical': True, 'margin': 0.015},
           {'family': 'structured', 'mode': 'split', 'gamma': 0, 'score_ridge': 6, 'cost_ridge': 0.5,
            'action_strength': 0, 'margin': 0.03},
           {'family': 'signal', 'signal': 'linear', 'score_ridge': 6, 'margin': 0.03},
           {'family': 'kernel_mix', 'semantic': False, 'contrast': True, 'shrink': 0.015, 'margin': 0.03})
POLICIES = ('fixed', 'single_selector', 'dataset_selector', 'dataset_paired_bound')


def selectors(differences, datasets):
    general = differences.mean(axis=1)
    single = int(general.argmax())
    best, bounded = {}, {}
    for dataset in np.unique(datasets):
        own = differences[:, datasets == dataset]
        count = own.shape[1]
        shrunk = (own.sum(axis=1) + 30 * general) / (count + 30)
        penalty = own.std(axis=1, ddof=1) / np.sqrt(count)
        best[dataset] = int(shrunk.argmax())
        bounded[dataset] = int((shrunk - penalty).argmax())
    return single, best, bounded


def evaluate(split, all_folds):
    rewards = {name: [] for name in POLICIES}
    by_dataset = {name: {ds: [] for ds in np.unique(split.train.dataset)} for name in POLICIES}
    for fold, (fit, holdout) in enumerate(all_folds):
        train, query = split.train.take(fit), split.train.take(holdout)
        train_y, query_y = split.train_y.take(fit), split.train_y.take(holdout)
        inner = evaluate_catalog(train, train_y, CATALOG, seed=419 + 3 * fold, repeats=2)
        differences = inner[:, :, 1] - inner[0, :, 1]
        single, best, bounded = selectors(differences, train.dataset)
        choices = {'fixed': np.zeros(len(holdout), int), 'single_selector': np.full(len(holdout), single),
                   'dataset_selector': np.array([best[name] for name in query.dataset]),
                   'dataset_paired_bound': np.array([bounded[name] for name in query.dataset])}
        decided = {i: exp.actions_for_query(query, train, train_y, CATALOG[i])
                   for i in set(np.concatenate(list(choices.values())))}
        cube = exp.reward_cube(query_y, train_y.normalizer())
        for name, ids in choices.items():
            picks = decided[0].copy()
            for i in np.unique(ids):
                selects = ids == i
                picks[selects, 1] = decided[i][selects, 1]
            actual = exp.picked_values(cube, picks)
            rewards[name].append(actual)
            for ds in np.unique(query.dataset):
                by_dataset[name][ds].append(actual[query.dataset == ds])
    return {name: {'metrics': exp.metrics(np.concatenate(rewards[name])),
                   'by_dataset': {ds: exp.metrics(np.concatenate(rows)) for ds, rows in by_dataset[name].items()}}
            for name in POLICIES}


def replay(split, params):
    fixed = exp.validation_actions(split, FIXED)
    for dataset, fit in params['by_dataset'].items():
        rows = split.valid.dataset == dataset
        if rows.any():
            picks = exp.actions_for_query(split.valid.take(rows), split.train, split.train_y, fit)
            fixed[rows, 1] = picks[:, 1]
    return fixed


def validate_winner(split, out):
    source = json.loads((out / 'analysis_dataset_selector.json').read_text())
    candidate_names = ('dataset_selector', 'dataset_paired_bound')
    search = [{'params': {'selection': name}, 'cv': source['known_tasks'][name]['metrics']}
              for name in candidate_names]
    selected = max(search, key=lambda row: row['cv']['composite'])
    inner = evaluate_catalog(split.train, split.train_y, CATALOG, seed=419, repeats=2)
    _, mean, bounded = selectors(inner[:, :, 1] - inner[0, :, 1], split.train.dataset)
    selection = selected['params']['selection']
    group = mean if selection == 'dataset_selector' else bounded
    params = {'family': 'dataset_selector', 'selection': selection,
              'by_dataset': {str(name): CATALOG[index] for name, index in group.items()}}
    picks = replay(split, params)
    reward = exp.reward_cube(split.valid_y, split.train_y.normalizer())
    metrics = exp.metrics(exp.picked_values(reward, picks))
    artifact = {'stage': 'dataset_selector', 'cv_search': {'matched_selector': search}, 'validation_trials': 1,
                'validation_ids': split.valid_ids, 'train_ids': split.train_ids, 'settings': exp.SETTINGS,
                'actions': exp.ACTION_NAMES, 'created_utc': datetime.now(timezone.utc).isoformat(),
                'manifest_sha256': hashlib.sha256(exp.MANIFEST.read_bytes()).hexdigest(),
                'results': {selection: {'params': params, 'cv': selected['cv'], 'metrics': metrics,
                                        'picks': picks.tolist()}}}
    exp.dumps(out / 'dataset_selector.json', artifact)
    print(selection, params, metrics, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=exp.OUTPUT)
    parser.add_argument('--validate-winner', action='store_true')
    args = parser.parse_args()
    split = exp.load_split(with_views=True, with_signal=True)
    if args.validate_winner:
        validate_winner(split, args.output)
        return
    ordinary = [pair for seed in exp.CV_SEEDS for pair in exp.stratified_folds(split.train.group, seed)]
    blocked = [pair for seed in exp.CV_SEEDS for pair in task_folds(split.train, seed)]
    output = {'validation_trials': 0, 'catalog': CATALOG, 'known_tasks': evaluate(split, ordinary),
              'held_out_tasks': evaluate(split, blocked)}
    exp.dumps(args.output / 'analysis_dataset_selector.json', output)
    for mode in ('known_tasks', 'held_out_tasks'):
        print(mode, {name: row['metrics']['composite'] for name, row in output[mode].items()})


if __name__ == '__main__':
    main()
