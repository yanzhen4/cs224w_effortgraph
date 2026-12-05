"""Summarize task-level paired gains from the extended nested training CV."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import sol_experiment as exp
from sol_stability import ANCHORED, METHODS


def clustered_interval(gains, features, draws=20000):
    rng = np.random.default_rng(7038)
    observations = np.zeros((draws, len(exp.SETTINGS)))
    counts = np.zeros(draws)
    for dataset in np.unique(features.dataset):
        tasks = np.unique(features.group[features.dataset == dataset])
        masks = [features.group == group for group in tasks]
        totals = np.stack([gains[mask].sum(axis=0) for mask in masks])
        sizes = np.array([mask.sum() for mask in masks])
        samples = rng.integers(len(tasks), size=(draws, len(tasks)))
        observations += totals[samples].sum(axis=1)
        counts += sizes[samples].sum(axis=1)
    observations /= counts[:, None]
    full = np.column_stack((observations, observations.mean(axis=1)))
    interval = np.quantile(full, (0.025, 0.975), axis=0).T
    return dict(zip((*exp.SETTINGS, 'composite'), interval.tolist()))


def gather(directory, features, seed_count):
    config = json.loads((directory / 'configuration.json').read_text())
    assert config['manifest_sha256'] == hashlib.sha256(exp.MANIFEST.read_bytes()).hexdigest()
    assert config['balanced_only']
    seeds = [1570 + 13 * i for i in range(seed_count)]
    total = np.zeros((len(METHODS + ANCHORED), len(features.group), len(exp.SETTINGS)))
    for seed in seeds:
        row = json.loads((directory / f'{seed}.json').read_text())
        assert row['seed'] == seed
        total += row['paired_gain']
    total /= len(seeds)
    result = {}
    for method, gains in zip(METHODS + ANCHORED, total):
        values = {group: exp.metrics(gains[features.group == group]) for group in np.unique(features.group)}
        by_dataset = {name: exp.metrics(gains[features.dataset == name]) for name in np.unique(features.dataset)}
        result[method] = {'all': exp.metrics(gains), 'task_cluster_interval_95': clustered_interval(gains, features),
                          'by_task': values, 'by_dataset': by_dataset}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scratch', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=96)
    parser.add_argument('--output', type=Path, default=exp.OUTPUT)
    args = parser.parse_args()
    features = exp.load_split().train
    results = {mode: gather(args.scratch / mode, features, args.repeats)
               for mode in ('stratified', 'task_blocked')}
    result = {'repeats': args.repeats, 'validation_trials': 0, 'results': results,
              'interval_resampling': 'task clusters within each dataset, 20000 draws'}
    exp.dumps(args.output / 'analysis_stability_groups.json', result)


if __name__ == '__main__':
    main()
