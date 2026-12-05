"""Compare the finalist routers with all tuning nested inside the 380 training questions."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path

import numpy as np

import sol_consensus as ensemble
import sol_dataset_selector as datasets
import sol_experiment as exp
from sol_stability import evaluate_catalog, task_folds
from sol_stability_groups import clustered_interval


FIXED = {'family': 'global'}
MARGINS = ({'rule': 'fixed', 'margin': 0}, *({'rule': 'median', 'margin': m} for m in (0, 0.012, 0.025)))
METHODS = ('fixed', 'structured', 'dataset_selector', 'consensus')
CONTEXT = None


def init(mode):
    global CONTEXT
    split = exp.load_split(with_views=True, with_signal=True)
    CONTEXT = split.train, split.train_y, mode


def choose_margin(features, outcomes, seed):
    total = np.zeros(len(MARGINS))
    for fit, holdout in exp.stratified_folds(features.group, seed, count=4):
        x_train, x_query = features.take(fit), features.take(holdout)
        y_train, y_query = outcomes.take(fit), outcomes.take(holdout)
        panel = ensemble.tune_panel(x_train, y_train, ensemble.FAMILIES)
        predicted = ensemble.panel_predictions(x_query, x_train, y_train, panel)
        observed = exp.reward_cube(y_query, y_train.normalizer())
        for i, margin in enumerate(MARGINS):
            picks = ensemble.panel_routes(*predicted, y_train, margin, panel)
            total[i] += exp.picked_values(observed, picks)[:, 1].sum()
    return MARGINS[int(total.argmax())]


def routes(features, outcomes, query, seed):
    fixed = exp.actions_for_query(query, features, outcomes, FIXED)
    chosen = {method: fixed.copy() for method in METHODS}
    structure = exp.candidates('retrieval')['retrieval_ablation']
    cv = evaluate_catalog(features, outcomes, structure, seed=seed, repeats=2)
    fit = structure[int(cv[:, :, 1].mean(axis=1).argmax())]
    chosen['structured'][:, 1] = exp.actions_for_query(query, features, outcomes, fit)[:, 1]
    cv = evaluate_catalog(features, outcomes, datasets.CATALOG, seed=seed, repeats=2)
    _, model_per_dataset, _ = datasets.selectors(cv[:, :, 1] - cv[0, :, 1], features.dataset)
    for name, index in model_per_dataset.items():
        mask = query.dataset == name
        if mask.any():
            picked = exp.actions_for_query(query.take(mask), features, outcomes, datasets.CATALOG[index])
            chosen['dataset_selector'][mask, 1] = picked[:, 1]
    gate = choose_margin(features, outcomes, seed + 47)
    if gate['rule'] != 'fixed':
        panel = ensemble.tune_panel(features, outcomes, ensemble.FAMILIES)
        predicted = ensemble.panel_predictions(query, features, outcomes, panel)
        chosen['consensus'][:, 1] = ensemble.panel_routes(*predicted, outcomes, gate, panel)[:, 1]
    return chosen


def evaluate_seed(seed):
    features, outcomes, mode = CONTEXT
    folds = (task_folds(features, seed) if mode == 'task_blocked'
             else exp.stratified_folds(features.group, seed))
    rewards = np.zeros((len(METHODS), len(features.group), len(exp.SETTINGS)))
    for fold, (fit, holdout) in enumerate(folds):
        train, query = features.take(fit), features.take(holdout)
        train_y, query_y = outcomes.take(fit), outcomes.take(holdout)
        chosen = routes(train, train_y, query, seed * 13 + fold)
        cube = exp.reward_cube(query_y, train_y.normalizer())
        for i, policy in enumerate(METHODS):
            rewards[i, holdout] = exp.picked_values(cube, chosen[policy])
    return {'seed': seed, 'metrics': {name: exp.metrics(r) for name, r in zip(METHODS, rewards)},
            'gains': (rewards - rewards[:1]).round(9).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('stratified', 'task_blocked'))
    parser.add_argument('--repeats', type=int, default=48)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--scratch', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=exp.OUTPUT)
    args = parser.parse_args()
    seeds = [702719 + i * 59 for i in range(args.repeats)]
    files = args.scratch / args.mode
    code_digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    prefix = code_digest[:12]
    missing = [seed for seed in seeds if not (files / f'{prefix}-{seed}.json').exists()]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init, initargs=(args.mode,)) as pool:
        futures = [pool.submit(evaluate_seed, seed) for seed in missing]
        for future in as_completed(futures):
            result = future.result()
            exp.dumps(files / f'{prefix}-{result["seed"]}.json', result)
            print(args.mode, result['seed'], 'complete', flush=True)
    features = exp.load_split().train
    rows = [json.loads((files / f'{prefix}-{seed}.json').read_text()) for seed in seeds]
    gains = np.mean([row.pop('gains') for row in rows], axis=0)
    result = {}
    for policy, delta in zip(METHODS, gains):
        scores = np.array([[row['metrics'][policy][s] for s in exp.SETTINGS] for row in rows])
        result[policy] = {'mean_outer': exp.metrics(scores), 'gain': exp.metrics(delta),
                          'task_cluster_interval_95': clustered_interval(delta, features)}
    payload = {'mode': args.mode, 'validation_trials': 0, 'repeats': args.repeats, 'summary': result, 'seeds': rows,
               'code_sha256': code_digest, 'manifest_sha256': hashlib.sha256(exp.MANIFEST.read_bytes()).hexdigest()}
    exp.dumps(args.output / f'analysis_finalists_{args.mode}.json', payload)
    for name, row in result.items():
        print(name, row['mean_outer'], row['gain']['composite'], flush=True)


if __name__ == '__main__':
    main()
