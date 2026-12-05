"""Leave high-similarity question clusters intact in training-only finalist CV."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import networkx as nx
import numpy as np

import sol_experiment as exp
from sol_finalists import METHODS, routes
from sol_stability_groups import clustered_interval


THRESHOLD = 0.75
CONTEXT = None


def components(features):
    affinity = features.views.body @ features.views.body.T
    group = features.group[:, None] == features.group
    linked = np.argwhere(np.triu((affinity >= THRESHOLD) & group, k=1))
    graph = nx.Graph()
    graph.add_nodes_from(range(len(features.group)))
    graph.add_edges_from(map(tuple, linked))
    return [np.array(sorted(nodes)) for nodes in nx.connected_components(graph)]


def cluster_folds(features, clusters, seed):
    rng = np.random.default_rng(seed)
    fold = np.empty(len(features.group), dtype=int)
    memberships = np.array([features.group[cluster[0]] for cluster in clusters])
    for group in np.unique(features.group):
        selected = rng.permutation(np.flatnonzero(memberships == group))
        order = sorted(selected, key=lambda i: -len(clusters[i]))
        counts = np.zeros(5, dtype=int)
        for index in order:
            target = int(rng.choice(np.flatnonzero(counts == counts.min())))
            fold[clusters[index]] = target
            counts[target] += len(clusters[index])
    for k in range(5):
        yield np.flatnonzero(fold != k), np.flatnonzero(fold == k)


def init():
    global CONTEXT
    split = exp.load_split(with_views=True, with_signal=True)
    CONTEXT = split.train, split.train_y, components(split.train)


def evaluate_seed(seed):
    features, outcomes, clusters = CONTEXT
    results = np.zeros((len(METHODS), len(features.group), len(exp.SETTINGS)))
    for k, (fit, holdout) in enumerate(cluster_folds(features, clusters, seed)):
        x_train, x_query = features.take(fit), features.take(holdout)
        y_train, y_query = outcomes.take(fit), outcomes.take(holdout)
        chosen = routes(x_train, y_train, x_query, seed * 13 + k)
        actual = exp.reward_cube(y_query, y_train.normalizer())
        for i, name in enumerate(METHODS):
            results[i, holdout] = exp.picked_values(actual, chosen[name])
    return {'seed': seed, 'metrics': {name: exp.metrics(r) for name, r in zip(METHODS, results)},
            'gain': (results - results[:1]).round(9).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats', type=int, default=24)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--scratch', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=exp.OUTPUT)
    args = parser.parse_args()
    seeds = [702719 + i * 59 for i in range(args.repeats)]
    pending = [seed for seed in seeds if not (args.scratch / f'{seed}.json').exists()]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init) as pool:
        for future in as_completed([pool.submit(evaluate_seed, seed) for seed in pending]):
            row = future.result()
            exp.dumps(args.scratch / f'{row["seed"]}.json', row)
            print(row['seed'], 'complete', flush=True)
    split = exp.load_split(with_views=True)
    clusters = components(split.train)
    rows = [json.loads((args.scratch / f'{seed}.json').read_text()) for seed in seeds]
    paired = np.array([row.pop('gain') for row in rows]).mean(axis=0)
    methods = {}
    for name, gains in zip(METHODS, paired):
        observations = np.array([[r['metrics'][name][s] for s in exp.SETTINGS] for r in rows])
        methods[name] = {'mean_outer': exp.metrics(observations), 'gain': exp.metrics(gains),
                         'task_cluster_interval_95': clustered_interval(gains, split.train)}
    result = {'validation_trials': 0, 'threshold': THRESHOLD, 'repeats': args.repeats,
              'clusters': len(clusters), 'in_non_trivial_clusters': sum(len(c) for c in clusters if len(c) > 1),
              'largest_cluster': max(map(len, clusters)), 'summary': methods, 'per_seed': rows}
    exp.dumps(args.output / 'analysis_cluster_generalization.json', result)
    print({name: outcome['mean_outer']['composite'] for name, outcome in methods.items()}, flush=True)


if __name__ == '__main__':
    main()
