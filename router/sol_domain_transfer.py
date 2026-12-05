"""Training-only leave-one-dataset-out transfer with anchored quality and cost."""

import argparse
from pathlib import Path

import numpy as np

import sol_experiment as exp
from sol_stability import evaluate_catalog


FIXED = {'family': 'global'}
FAMILIES = {
    'graph': (('neighbors', 'knn'), ('calibration', 'oof_semantic'), ('views', 'body_graph'),
              ('retrieval', 'retrieval_reasoning')),
    'structure': (('structure', 'structured_split_no_semantic'), ('views', 'views_ablation'),
                  ('cost_focus', 'cost_structure_only')),
}


def catalog(family):
    choices = [FIXED]
    for stage, method in FAMILIES[family]:
        choices.extend(params for params in exp.candidates(stage)[method] if params != FIXED)
    return choices


def evaluate(split):
    result = {}
    all_rewards = {key: [] for key in ('fixed', *FAMILIES)}
    for dataset in np.unique(split.train.dataset):
        held_out = split.train.dataset == dataset
        x_train, x_query = split.train.take(~held_out), split.train.take(held_out)
        y_train, y_query = split.train_y.take(~held_out), split.train_y.take(held_out)
        actual = exp.reward_cube(y_query, y_train.normalizer())
        fixed_picks = exp.actions_for_query(x_query, x_train, y_train, FIXED)
        fixed_reward = exp.picked_values(actual, fixed_picks)
        data = {'count': int(held_out.sum()), 'fixed': exp.metrics(fixed_reward)}
        all_rewards['fixed'].append(fixed_reward)
        for name in FAMILIES:
            grid = catalog(name)
            inner = evaluate_catalog(x_train, y_train, grid, seed=6623, repeats=2)
            inner_diff = inner[:, :, 1] - inner[0, :, 1]
            bound = inner_diff.mean(1) - inner_diff.std(1, ddof=1) / np.sqrt(inner_diff.shape[1])
            index = int(bound.argmax())
            chosen = grid[index]
            local = exp.actions_for_query(x_query, x_train, y_train, chosen)
            picks = fixed_picks.copy()
            picks[:, 1] = local[:, 1]
            rewards = exp.picked_values(actual, picks)
            data[name] = {'params': chosen, 'train_inner_cv_balanced': float(inner[index, :, 1].mean()),
                          'train_inner_paired_bound': float(bound[index]), 'metrics': exp.metrics(rewards),
                          'changed_actions_vs_fixed': int(np.any(picks != fixed_picks, axis=1).sum())}
            all_rewards[name].append(rewards)
        result[dataset] = data
        print(dataset, {name: result[dataset][name] for name in ('fixed', *FAMILIES)}, flush=True)
    summary = {name: exp.metrics(np.concatenate(values)) for name, values in all_rewards.items()}
    return {'validation_trials': 0, 'per_dataset': result, 'summary': summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=exp.OUTPUT)
    args = parser.parse_args()
    split = exp.load_split(with_views=True, with_retrieval=True)
    exp.dumps(args.output / 'analysis_domain_transfer.json', evaluate(split))


if __name__ == '__main__':
    main()
