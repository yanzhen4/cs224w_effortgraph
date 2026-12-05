"""Nested resampling inside the 380 training IDs, with a fixed candidate catalog."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

import sol_experiment as exp


FIXED = {'family': 'global'}
METHODS = ('fixed', 'cv_max', 'cv_paired_bound', 'cv_semantic', 'cv_without_semantic')
ANCHORED = ('balanced_cv_max', 'balanced_cv_paired_bound')
CONTEXT = None


def semantic_edges(params):
    family = params['family']
    if family in ('knn', 'diffusion'):
        return True
    if family in ('structured', 'kernel'):
        return bool(params['gamma'])
    if family in ('stacked', 'policy_tree'):
        return params['graph'] == 'semantic'
    if family == 'views':
        return bool(params['graph'])
    if family == 'cost_focus':
        return params['text_graph']
    if family == 'hierarchical':
        return params['lexical']
    if family == 'kernel_mix':
        return params['semantic']
    if family == 'retrieval':
        return params['view'] is not None
    if family == 'paired_gate':
        return params['graph'] is not None
    if family == 'dueling':
        return params['graph']
    if family == 'spectral':
        return params['graph'] is not None
    return False


def catalog_for(stages):
    catalog = [FIXED]
    seen = {json.dumps(FIXED, sort_keys=True)}
    for stage in stages:
        for candidates in exp.candidates(stage).values():
            for params in candidates:
                key = json.dumps(params, sort_keys=True)
                if key not in seen:
                    seen.add(key)
                    catalog.append(params)
    return catalog


def init_worker(catalog, use_views, use_signal, use_retrieval, mode, inner_repeats, anchored):
    global CONTEXT
    split = exp.load_split(with_views=use_views, with_signal=use_signal, with_retrieval=use_retrieval)
    CONTEXT = split.train, split.train_y, catalog, mode, inner_repeats, anchored


def task_folds(features, seed):
    rng = np.random.default_rng(seed)
    assignment = np.empty(len(features.dataset), dtype=int)
    for dataset in np.unique(features.dataset):
        groups = rng.permutation(np.unique(features.group[features.dataset == dataset]))
        assert len(groups) == 5
        for k, group in enumerate(groups):
            assignment[features.group == group] = k
    for k in range(5):
        yield np.flatnonzero(assignment != k), np.flatnonzero(assignment == k)


def inner_fold_data(features, outcomes, seed, repeats):
    for offset in range(repeats):
        for fit, holdout in exp.stratified_folds(features.group, seed + offset, count=4):
            x_train, y_train = features.take(fit), outcomes.take(fit)
            x_target, y_target = features.take(holdout), outcomes.take(holdout)
            yield (offset, holdout, x_train, y_train, x_target, exp.reward_cube(y_target, y_train.normalizer()))


def evaluate_catalog(features, outcomes, catalog, seed, repeats):
    folds = list(inner_fold_data(features, outcomes, seed, repeats))
    inner = np.empty((len(catalog), repeats, len(features.dataset), len(exp.SETTINGS)))
    for j, params in enumerate(catalog):
        for repeat, holdout, x_train, y_train, x_target, reward in folds:
            picks = exp.actions_for_query(x_target, x_train, y_train, params)
            inner[j, repeat, holdout] = exp.picked_values(reward, picks)
    return inner.mean(axis=1)


def choose(inner, catalog, anchored):
    means = inner.mean(axis=1)
    delta = inner - inner[0]
    bound = delta.mean(axis=1) - delta.std(axis=1, ddof=1) / np.sqrt(inner.shape[1])
    graph = np.array([semantic_edges(params) for params in catalog])
    graph[0] = True
    no_graph = np.array([not semantic_edges(params) for params in catalog])
    choices = (np.zeros(len(exp.SETTINGS), dtype=int), means.argmax(axis=0), bound.argmax(axis=0),
               np.where(graph[:, None], means, -np.inf).argmax(axis=0),
               np.where(no_graph[:, None], means, -np.inf).argmax(axis=0))
    result = dict(zip(METHODS, choices))
    if anchored:
        for method, source in zip(ANCHORED, ('cv_max', 'cv_paired_bound')):
            result[method] = np.array([0, result[source][1], 0])
    return result


def evaluate_outer(seed):
    features, outcomes, catalog, mode, repeats, anchored = CONTEXT
    methods = METHODS + ANCHORED if anchored else METHODS
    folds = (task_folds(features, seed) if mode == 'task_blocked'
             else exp.stratified_folds(features.group, seed))
    full = np.empty((len(methods), len(features.dataset), len(exp.SETTINGS)))
    choices = {name: [] for name in methods}
    for k, (fit, holdout) in enumerate(folds):
        x_train, y_train = features.take(fit), outcomes.take(fit)
        x_query, y_query = features.take(holdout), outcomes.take(holdout)
        inner = evaluate_catalog(x_train, y_train, catalog, seed * 11 + 3 * k, repeats)
        policies = choose(inner, catalog, anchored)
        actual = exp.reward_cube(y_query, y_train.normalizer())
        preds = {num: exp.actions_for_query(x_query, x_train, y_train, catalog[num])
                 for num in set(np.concatenate(list(policies.values())))}
        for ix, (name, selected) in enumerate(policies.items()):
            picks = np.column_stack([preds[num][:, j] for j, num in enumerate(selected)])
            full[ix, holdout] = exp.picked_values(actual, picks)
            choices[name].append(selected.tolist())
    # Keep row-linked gains to estimate uncertainty across questions on the training split.
    return {'seed': seed, 'metrics': {name: exp.metrics(full[i]) for i, name in enumerate(methods)},
            'selected_catalog_indices': choices, 'paired_gain': (full - full[:1]).round(9).tolist()}


def summarize(rows, catalog, methods):
    seeds = len(rows)
    by_setting = []
    for index, name in enumerate(methods):
        rewards = np.array([[r['metrics'][name][s] for s in exp.SETTINGS] for r in rows])
        gain = np.array([r['paired_gain'][index] for r in rows]).mean(axis=0)
        selections = np.array([r['selected_catalog_indices'][name] for r in rows]).reshape(-1, len(exp.SETTINGS))
        dominant = {}
        for i, setting in enumerate(exp.SETTINGS):
            family_counts = Counter(catalog[j]['family'] for j in selections[:, i])
            dominant[setting] = family_counts.most_common(1)[0][0]
        by_setting.append({'policy': name, 'mean_outer_reward': exp.metrics(rewards),
                           'mean_gain_vs_fixed': exp.metrics(gain),
                           'seed_sd_composite': float(rewards.mean(axis=1).std(ddof=1)) if seeds > 1 else None,
                           'fixed_selection_fraction': dict(zip(exp.SETTINGS, (selections == 0).mean(axis=0).tolist())),
                           'dominant_family': dominant})
    return by_setting


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('stratified', 'task_blocked'))
    parser.add_argument('--repeats', type=int, default=24)
    parser.add_argument('--inner-repeats', type=int, default=2)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--stages', nargs='+', default=exp.STAGES, choices=exp.STAGES)
    parser.add_argument('--output', type=Path, default=exp.OUTPUT)
    parser.add_argument('--scratch', type=Path, required=True)
    parser.add_argument('--balanced-only', action='store_true', help='Also compare selectors that hold quality and cost fixed.')
    parser.add_argument('--label', default='', choices=('', 'extended'))
    args = parser.parse_args()
    catalog = catalog_for(args.stages)
    digest = hashlib.sha256(json.dumps(catalog, sort_keys=True).encode()).hexdigest()
    setup = {'mode': args.mode, 'inner_repeats': args.inner_repeats, 'catalog_sha256': digest,
             'manifest_sha256': hashlib.sha256(exp.MANIFEST.read_bytes()).hexdigest(),
             'stages': list(args.stages)}
    if args.balanced_only:
        setup['balanced_only'] = True
    seeds = [1570 + 13 * i for i in range(args.repeats)]
    scratch = args.scratch / args.mode
    metadata = scratch / 'configuration.json'
    if metadata.exists():
        assert json.loads(metadata.read_text()) == setup
    else:
        exp.dumps(metadata, setup)
    todo = [seed for seed in seeds if not (scratch / f'{seed}.json').exists()]
    use_views = bool(exp.VIEW_STAGES.intersection(args.stages))
    use_signal = bool(exp.SIGNAL_STAGES.intersection(args.stages))
    use_retrieval = bool(exp.RETRIEVAL_STAGES.intersection(args.stages))
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                             initargs=(catalog, use_views, use_signal, use_retrieval, args.mode,
                                       args.inner_repeats, args.balanced_only)) as executor:
        jobs = [executor.submit(evaluate_outer, seed) for seed in todo]
        for job in as_completed(jobs):
            result = job.result()
            exp.dumps(scratch / f'{result["seed"]}.json', result)
            print(f'{args.mode} seed {result["seed"]} complete at {datetime.now(timezone.utc).isoformat()}', flush=True)
    rows = [json.loads((scratch / f'{seed}.json').read_text()) for seed in seeds]
    summary = summarize(rows, catalog, METHODS + ANCHORED if args.balanced_only else METHODS)
    for row in rows:
        del row['paired_gain']
    payload = {**setup, 'repeats': args.repeats, 'catalog': catalog, 'summary': summary, 'per_seed': rows,
               'updated_utc': datetime.now(timezone.utc).isoformat(), 'validation_trials': 0}
    prefix = f'{args.label}_' if args.label else ''
    exp.dumps(args.output / f'analysis_stability_{prefix}{args.mode}.json', payload)
    for row in summary:
        print(row, flush=True)


if __name__ == '__main__':
    main()
