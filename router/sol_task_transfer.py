"""Exhaustive training-only task holdout for a graph on the 15 task nodes."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np

import sol_experiment as exp
from sol_hierarchical import group_means


MODES = ('global', 'dataset', 'task', 'task_graph', 'dataset_centered_graph')


def unit_length(values):
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


def estimate(query, support, outcomes, descriptions, mode):
    y = outcomes.normalized(outcomes.normalizer())
    flat = y.reshape(len(y), -1)
    prior = flat.mean(0)
    if mode == 'global':
        return np.broadcast_to(prior.reshape(y.shape[1:]), (len(query.group), *y.shape[1:]))
    tasks, _, task_counts, task_y = group_means(flat, support.group)
    dataset, _, dataset_counts, dataset_y = group_means(flat, support.dataset)
    known = (dataset_counts[:, None] * dataset_y + 24 * prior) / (dataset_counts[:, None] + 24)
    dataset_map = dict(zip(dataset, known))
    fallback = np.stack([dataset_map.get(name, prior) for name in query.dataset])
    if mode == 'dataset':
        return fallback.reshape(-1, *y.shape[1:])
    if mode in ('task_graph', 'dataset_centered_graph'):
        # Group outcomes are residuals around their own dataset prior.
        task_dataset = [name.split('/', 1)[0] for name in tasks]
        residual = task_y - np.stack([dataset_map[ds] for ds in task_dataset])
        donor = np.stack([descriptions[group] for group in tasks])
        receiver = np.stack([descriptions[group] for group in query.group])
        if mode == 'dataset_centered_graph':
            task_dataset = np.array(task_dataset)
            for name in dataset:
                mask = task_dataset == name
                center = donor[mask].mean(0)
                donor[mask] -= center
                receiver[query.dataset == name] -= center
            donor, receiver = unit_length(donor), unit_length(receiver)
        similarity = receiver @ donor.T
        similarity[query.group[:, None] == tasks] = -np.inf
        weights = exp.neighbor_weights(similarity, k=4, temperature=0.14)
        fallback += 0.6 * (weights @ residual)
    own = query.group[:, None] == tasks
    count = own @ task_counts[:, None]
    expected = (own @ (task_y * task_counts[:, None]) + 20 * fallback) / (count + 20)
    return expected.reshape(-1, *y.shape[1:])


def splits(features):
    by_dataset = [np.unique(features.group[features.dataset == name]) for name in np.unique(features.dataset)]
    for held_out in product(*by_dataset):
        receivers = np.isin(features.group, held_out)
        yield np.flatnonzero(~receivers), np.flatnonzero(receivers)


def evaluate(features, outcomes, descriptions, folds):
    groups = np.unique(features.group)
    rewards = {mode: {name: [] for name in groups} for mode in MODES}
    for fit, holdout in folds:
        support, query = features.take(fit), features.take(holdout)
        support_y, query_y = outcomes.take(fit), outcomes.take(holdout)
        actual = exp.reward_cube(query_y, support_y.normalizer())
        for mode in MODES:
            predicted = estimate(query, support, support_y, descriptions, mode)
            actions = exp.choose_actions(predicted, support_y, {'margin': 0.025})
            reward = exp.picked_values(actual, actions)
            for name in np.unique(query.group):
                rewards[mode][name].append(reward[query.group == name])
    result = {}
    for mode, entries in rewards.items():
        values = {name: np.concatenate(rows) for name, rows in entries.items()}
        result[mode] = {'all': exp.metrics(np.concatenate(list(values.values()))),
                        'per_task': {name: exp.metrics(rows) for name, rows in values.items()}}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=exp.OUTPUT)
    args = parser.parse_args()
    split = exp.load_split()
    with np.load(exp.EMBEDDINGS) as embeddings:
        descriptions = dict(zip(embeddings['groups'], unit_length(embeddings['task'].astype(np.float64))))
    folds = [pair for seed in exp.CV_SEEDS for pair in exp.stratified_folds(split.train.group, seed)]
    blocked = list(splits(split.train))
    payload = {'validation_trials': 0, 'blocked_task_combinations': len(blocked),
               'stratified_folds': len(folds), 'held_out_tasks': evaluate(split.train, split.train_y, descriptions, blocked),
               'known_tasks': evaluate(split.train, split.train_y, descriptions, folds)}
    exp.dumps(args.output / 'analysis_task_transfer.json', payload)
    for regime in ('held_out_tasks', 'known_tasks'):
        print(regime, {name: row['all']['composite'] for name, row in payload[regime].items()})


if __name__ == '__main__':
    main()
