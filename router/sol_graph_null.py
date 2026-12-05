"""Training-only feature permutation test for the body graph's incremental value."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np

import sol_experiment as exp
from sol_stability import evaluate_catalog


CONTEXT = None
SETTING = 1


def init():
    global CONTEXT
    split = exp.load_split(with_views=True)
    CONTEXT = split.train, split.train_y


def fit_recipe(x, y, name, seed):
    grid = exp.candidates('views')[name]
    inner = evaluate_catalog(x, y, grid, seed=seed, repeats=1)
    return grid[int(inner[:, :, SETTING].mean(axis=1).argmax())]


def balanced_rewards(query, support, support_y, actual, args):
    picks = exp.actions_for_query(query, support, support_y, args)
    return exp.picked_values(actual, picks)[:, SETTING]


def fold_test(job):
    seed, fold_id, fit, holdout, draws = job
    features, outcomes = CONTEXT
    support, query = features.take(fit), features.take(holdout)
    y_train, y_query = outcomes.take(fit), outcomes.take(holdout)
    actual = exp.reward_cube(y_query, y_train.normalizer())
    grid = [fit_recipe(support, y_train, name, seed + 9 * fold_id)
            for name in ('body_graph', 'views_ablation')]
    intact, ablation = [balanced_rewards(query, support, y_train, actual, params) for params in grid]
    rng = np.random.default_rng(seed * 17 + 13 * fold_id)
    order = np.arange(len(support.dataset))
    rows_by_group = [np.flatnonzero(support.group == group) for group in np.unique(support.group)]
    deltas = []
    for _ in range(draws):
        for rows in rows_by_group:
            order[rows] = rng.permutation(rows)
        views = replace(support.views, body=support.views.body[order])
        permuted = replace(support, views=views)
        gains = balanced_rewards(query, permuted, y_train, actual, grid[0]) - ablation
        deltas.append(float(gains.sum()))
    return {'seed': seed, 'fold': fold_id, 'held_out': len(holdout), 'params': grid,
            'intact_gain_sum': float((intact - ablation).sum()), 'permuted_gain_sums': deltas}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--draws', type=int, default=1023)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--output', type=Path, default=exp.OUTPUT)
    args = parser.parse_args()
    split = exp.load_split()
    jobs = [(seed, fold, fit, holdout, args.draws) for seed in exp.CV_SEEDS
            for fold, (fit, holdout) in enumerate(exp.stratified_folds(split.train.group, seed))]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init) as executor:
        futures = [executor.submit(fold_test, job) for job in jobs]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(f'Seed {result["seed"]} fold {result["fold"]} complete', flush=True)
    results.sort(key=lambda row: (row['seed'], row['fold']))
    count = sum(row['held_out'] for row in results)
    observed = sum(row['intact_gain_sum'] for row in results) / count
    randomized = np.array([row['permuted_gain_sums'] for row in results]).sum(axis=0) / count
    for row in results:
        del row['permuted_gain_sums']
    payload = {'validation_trials': 0, 'setting': exp.SETTINGS[SETTING], 'draws': args.draws,
               'intact_gain_vs_ablation': observed, 'permuted_mean_gain_vs_ablation': float(randomized.mean()),
               'permuted_interval_95': np.quantile(randomized, (0.025, 0.975)).tolist(),
               'permutation_p_upper': float((1 + np.sum(randomized >= observed)) / (args.draws + 1)),
               'by_fold': results, 'permuted_gain': randomized.tolist()}
    exp.dumps(args.output / 'analysis_graph_null.json', payload)


if __name__ == '__main__':
    main()
