"""Training-only risk and coverage curves for the balanced switch threshold."""

import argparse
from pathlib import Path

import numpy as np

import sol_consensus as ensemble
import sol_experiment as exp
from sol_stability import task_folds


THRESHOLDS = (0.0, 0.008, 0.016, 0.025, 0.04, 0.06, 0.09)
STRUCTURE = {'family': 'retrieval', 'view': None, 'score_ridge': 6}


def candidate_margins(query, support, outcomes, fixed):
    values = exp.predict(query, support, outcomes, STRUCTURE)
    structure = values @ exp.COEFFICIENTS[1]
    panel = ensemble.tune_panel(support, outcomes, ensemble.FAMILIES)
    rewards, _ = ensemble.panel_predictions(query, support, outcomes, panel)
    margins = rewards[:, :, :, 1] - rewards[:, np.arange(len(query.group)), fixed, 1][:, :, None]
    consensus = np.median(margins, axis=0)
    structure -= structure[np.arange(len(query.group)), fixed][:, None]
    return {'structured': structure, 'consensus': consensus}


def evaluate(split, regime, repeats):
    curves = {name: {threshold: [] for threshold in THRESHOLDS} for name in ('structured', 'consensus')}
    for rep in range(repeats):
        seed = 12121 + rep * 37
        folds = (task_folds(split.train, seed) if regime == 'task_blocked'
                 else exp.stratified_folds(split.train.group, seed))
        for fit, holdout in folds:
            support, query = split.train.take(fit), split.train.take(holdout)
            outcome, truth = split.train_y.take(fit), split.train_y.take(holdout)
            fixed = exp.actions_for_query(query, support, outcome, {'family': 'global'})[:, 1]
            reward = exp.reward_cube(truth, outcome.normalizer())[:, :, 1]
            rows = np.arange(len(reward))
            for name, margin in candidate_margins(query, support, outcome, fixed).items():
                action = exp.data.best(margin, np.broadcast_to(outcome.cost.mean(axis=0), margin.shape))
                score = margin[rows, action]
                gain = reward[rows, action] - reward[rows, fixed]
                for threshold in THRESHOLDS:
                    used = score > threshold
                    curves[name][threshold].append(np.column_stack((used, used * gain, used * (gain > 0), used * score)))
        print(regime, rep + 1, 'of', repeats, flush=True)
    result = {}
    for name, thresholds in curves.items():
        result[name] = []
        for threshold, chunks in thresholds.items():
            means = np.concatenate(chunks).mean(axis=0)
            coverage, gain, win, expected = map(float, means)
            result[name].append({'threshold': threshold, 'coverage': coverage, 'mean_balanced_gain': gain,
                                 'fraction_of_switches_that_improve': win / coverage if coverage else None,
                                 'predicted_gain_per_switch': expected / coverage if coverage else None,
                                 'observed_gain_per_switch': gain / coverage if coverage else None})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats', type=int, default=12)
    parser.add_argument('--output', type=Path, default=exp.OUTPUT)
    args = parser.parse_args()
    split = exp.load_split(with_views=True, with_signal=True)
    result = {mode: evaluate(split, mode, args.repeats) for mode in ('stratified', 'task_blocked')}
    exp.dumps(args.output / 'analysis_risk_coverage.json', {'validation_trials': 0, 'repeats': args.repeats,
                                                           'curves': result})


if __name__ == '__main__':
    main()
