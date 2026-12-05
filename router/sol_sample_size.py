"""Training-only learning curves for the matched body-graph and feature ablation."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import sol_experiment as exp
from sol_stability import evaluate_catalog, task_folds


FRACTIONS = (0.25, 0.5, 0.75, 1.0)
POLICIES = ('fixed', 'body_graph', 'views_ablation')
CONTEXT = None


def init(task_blocked):
    global CONTEXT
    split = exp.load_split(with_views=True)
    CONTEXT = split.train, split.train_y, task_blocked


def reduced_support(support, features, fraction, rng_seed):
    rng = np.random.default_rng(rng_seed)
    keep = []
    for group in np.unique(features.group[support]):
        rows = rng.permutation(support[features.group[support] == group])
        count = max(2, int(round(len(rows) * fraction)))
        keep.extend(rows[:count])
    return np.array(sorted(keep))


def contrast_error(query, support, y_query, y_support, params):
    predicted = exp.predict(query, support, y_support, params)
    norm = y_support.normalizer()
    expected = y_query.normalized(norm)
    residual = expected - predicted
    # Re-express the errors in raw score and raw log USD even as support size changes.
    residual *= np.array([norm.p[1] - norm.p[0], norm.c[1] - norm.c[0]])
    contrast = residual - residual.mean(axis=1, keepdims=True)
    return (contrast ** 2).mean(axis=1)


def evaluate_seed(seed):
    features, outcomes, task_blocked = CONTEXT
    stats = {}
    grids = exp.candidates('views')
    for fraction in FRACTIONS:
        rewards = {name: np.zeros((len(features.dataset), len(exp.SETTINGS))) for name in POLICIES}
        errors = {name: np.zeros((len(features.dataset), 2)) for name in POLICIES}
        counts = []
        folds = (task_folds(features, seed) if task_blocked else exp.stratified_folds(features.group, seed))
        for fold, (support, query) in enumerate(folds):
            outer_norm = outcomes.take(support).normalizer()
            reduced = reduced_support(support, features, fraction, seed * 7 + fold)
            counts.append(len(reduced))
            x_train, x_query = features.take(reduced), features.take(query)
            y_train, y_query = outcomes.take(reduced), outcomes.take(query)
            actual = exp.reward_cube(y_query, outer_norm)
            for name in POLICIES:
                grid = ([{'family': 'global'}] if name == 'fixed'
                        else [{'family': 'global'}, *grids[name]])
                inner = evaluate_catalog(x_train, y_train, grid, seed * 11 + fold, repeats=1)
                choice = inner.mean(axis=1).argmax(axis=0)
                cache = {i: exp.actions_for_query(x_query, x_train, y_train, grid[i]) for i in set(choice)}
                picks = np.column_stack([cache[i][:, j] for j, i in enumerate(choice)])
                rewards[name][query] = exp.picked_values(actual, picks)
                errors[name][query] = contrast_error(x_query, x_train, y_query, y_train, grid[choice[1]])
        stats[str(fraction)] = {'average_support': float(np.mean(counts)),
                                'metrics': {name: exp.metrics(rewards[name]) for name in POLICIES},
                                'mean_contrast_mse': {name: errors[name].mean(axis=0).tolist() for name in POLICIES}}
    return {'seed': seed, 'sizes': stats}


def combine(rows):
    result = {}
    for fraction in FRACTIONS:
        measurements = [r['sizes'][str(fraction)] for r in rows]
        result[str(fraction)] = {'average_support': float(np.mean([m['average_support'] for m in measurements]))}
        for name in POLICIES:
            values = [m['metrics'][name] for m in measurements]
            error = np.mean([m['mean_contrast_mse'][name] for m in measurements], axis=0)
            result[str(fraction)][name] = {'metrics': exp.metrics(np.array([[v[s] for s in exp.SETTINGS] for v in values])),
                                           'contrast_mse': dict(zip(('score', 'log_cost'), error.tolist()))}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats', type=int, default=24)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--output', type=Path, default=exp.OUTPUT)
    parser.add_argument('--task-blocked', action='store_true')
    args = parser.parse_args()
    seeds = [25199 + 11 * i for i in range(args.repeats)]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init, initargs=(args.task_blocked,)) as executor:
        futures = [executor.submit(evaluate_seed, seed) for seed in seeds]
        for future in as_completed(futures):
            result = future.result()
            rows.append(result)
            print(f'Seed {result["seed"]} complete', flush=True)
    rows.sort(key=lambda row: row['seed'])
    filename = 'analysis_sample_size_task_blocked.json' if args.task_blocked else 'analysis_sample_size.json'
    exp.dumps(args.output / filename, {'validation_trials': 0, 'summary': combine(rows),
                                     'per_seed': rows, 'fractions': FRACTIONS,
                                     'mode': 'task_blocked' if args.task_blocked else 'stratified'})


if __name__ == '__main__':
    main()
