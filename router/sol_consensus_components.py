"""Training-only matched removal of semantic and confidence views in the ensemble."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import numpy as np

import sol_consensus as ensemble
import sol_experiment as exp
from sol_stability import task_folds
from sol_stability_groups import clustered_interval


CONTEXT = None
MARGIN = 0.025
MODES = ('fixed', 'full', 'without_confidence', 'without_similarity', 'without_both')
FAMILIES = {
    'full': ensemble.FAMILIES,
    'without_confidence': (*ensemble.FAMILIES[:3], ensemble.ABLATION[3]),
    'without_similarity': (*ensemble.ABLATION[:3], ensemble.FAMILIES[3]),
    'without_both': ensemble.ABLATION,
}


def initialize(regime):
    global CONTEXT
    split = exp.load_split(with_views=True, with_signal=True)
    CONTEXT = split.train, split.train_y, regime


def evaluate_seed(seed):
    x, y, regime = CONTEXT
    folds = task_folds(x, seed) if regime == 'task_blocked' else exp.stratified_folds(x.group, seed)
    results = np.empty((len(MODES), len(x.group), len(exp.SETTINGS)))
    for fit, holdout in folds:
        support, query = x.take(fit), x.take(holdout)
        outcomes, truth = y.take(fit), y.take(holdout)
        fixed = exp.actions_for_query(query, support, outcomes, {'family': 'global'})
        actual = exp.reward_cube(truth, outcomes.normalizer())
        results[0, holdout] = exp.picked_values(actual, fixed)
        for i, name in enumerate(MODES[1:], start=1):
            panel = ensemble.tune_panel(support, outcomes, FAMILIES[name])
            rewards = ensemble.panel_predictions(query, support, outcomes, panel)
            routes = ensemble.panel_routes(*rewards, outcomes, {'rule': 'median', 'margin': MARGIN}, panel)
            picks = fixed.copy()
            picks[:, 1] = routes[:, 1]
            results[i, holdout] = exp.picked_values(actual, picks)
    return {'seed': seed, 'metrics': {name: exp.metrics(r) for name, r in zip(MODES, results)},
            'paired': (results - results[:1]).round(9).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('stratified', 'task_blocked'))
    parser.add_argument('--repeats', type=int, default=24)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--scratch', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=exp.OUTPUT)
    args = parser.parse_args()
    seeds = [56119 + 23 * i for i in range(args.repeats)]
    folder = args.scratch / args.mode
    todo = [s for s in seeds if not (folder / f'{s}.json').exists()]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=(args.mode,)) as pool:
        jobs = [pool.submit(evaluate_seed, seed) for seed in todo]
        for job in as_completed(jobs):
            row = job.result()
            exp.dumps(folder / f'{row["seed"]}.json', row)
            print(args.mode, row['seed'], 'complete', flush=True)
    rows = [json.loads((folder / f'{seed}.json').read_text()) for seed in seeds]
    features = exp.load_split().train
    paired = np.array([r.pop('paired') for r in rows]).mean(axis=0)
    summary = {}
    for i, mode in enumerate(MODES):
        values = np.array([[r['metrics'][mode][s] for s in exp.SETTINGS] for r in rows])
        diff = paired[i] - paired[1]
        summary[mode] = {'reward': exp.metrics(values), 'gain_vs_fixed': exp.metrics(paired[i]),
                         'difference_vs_full': exp.metrics(diff), 'task_interval_vs_full': clustered_interval(diff, features)}
    exp.dumps(args.output / f'analysis_consensus_components_{args.mode}.json',
              {'validation_trials': 0, 'margin': MARGIN, 'repeats': args.repeats, 'mode': args.mode,
               'expert_families': FAMILIES, 'summary': summary, 'per_seed': rows})
    print({name: row['reward']['composite'] for name, row in summary.items()}, flush=True)


if __name__ == '__main__':
    main()
