"""Nested CV for a conservative consensus of frozen graph-router recipes."""

import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path

import numpy as np

import sol_experiment as exp
from sol_stability import evaluate_catalog


FAMILIES = (('structure', 'structured_split_no_semantic'), ('views', 'body_graph'),
            ('hierarchical', 'hierarchical_lexical'), ('signal', 'confidence_linear'))
ABLATION = (('structure', 'structured_split_no_semantic'), ('views', 'views_ablation'),
            ('hierarchical', 'hierarchical_prior'), ('signal', 'confidence_ablation'))
RULES = ('median', 'mean_agreement', 'single_cv')
FIXED = {'family': 'global'}


def tune_panel(support, support_y, families):
    chosen, means = [], []
    for stage, name in families:
        grid = exp.candidates(stage)[name]
        grid = [params for params in grid if params != FIXED]
        cv = evaluate_catalog(support, support_y, grid, seed=2503, repeats=1).mean(axis=1)
        choice = cv.argmax(axis=0)
        chosen.append([grid[i] for i in choice])
        means.append(cv[choice, np.arange(len(exp.SETTINGS))])
    baseline = evaluate_catalog(support, support_y, [FIXED], seed=2503, repeats=1).mean(axis=1)
    choice = np.vstack((baseline, means)).argmax(axis=0) - 1
    return {'experts': chosen, 'best_single': choice.tolist(), 'expert_cv': np.array(means).tolist()}


def panel_predictions(query, support, support_y, panel):
    cache = {}
    rewards = []
    costs = []
    for policy in panel['experts']:
        by_setting = []
        for params in policy:
            key = tuple(sorted(params.items()))
            if key not in cache:
                cache[key] = exp.predict(query, support, support_y, params)
            by_setting.append(cache[key])
        rewards.append(np.stack([outputs @ exp.COEFFICIENTS[j] for j, outputs in enumerate(by_setting)], axis=-1))
        costs.append(np.stack([outputs[:, :, 1] for outputs in by_setting], axis=-1))
    return np.stack(rewards), np.stack(costs)


def panel_routes(rewards, costs, support_y, params, panel):
    base = exp.take_actions(support_y.normalized(support_y.normalizer()).mean(axis=0, keepdims=True))[0]
    if params['rule'] == 'fixed':
        return np.broadcast_to(base, (rewards.shape[1], len(base)))
    margin = rewards - rewards[:, :, base, np.arange(len(base))][:, :, None, :]
    if params['rule'] == 'median':
        combined = np.median(margin, axis=0)
    elif params['rule'] == 'mean_agreement':
        combined = np.where((margin > 0).sum(axis=0) >= 3, margin.mean(axis=0), -np.inf)
    elif params['rule'] == 'single_cv':
        combined = np.stack([margin[i, :, :, j] if i != -1 else np.zeros_like(margin[0, :, :, j])
                             for j, i in enumerate(panel['best_single'])], axis=-1)
    else:
        raise ValueError(params['rule'])
    combined[:, base, np.arange(len(base))] = 0
    expected_cost = costs.mean(axis=0)
    actions = np.stack([exp.data.best(combined[:, :, j], expected_cost[:, :, j])
                        for j in range(len(base))], axis=1)
    return np.where(exp.picked_values(combined, actions) > params['margin'], actions, base)


def replay(split, params):
    panel = params['panel']
    predicted = panel_predictions(split.valid, split.train, split.train_y, panel)
    return np.column_stack([panel_routes(*predicted, split.train_y, params['rules'][setting], panel)[:, j]
                            for j, setting in enumerate(exp.SETTINGS)])


def groups(rule_names):
    return {name: [dict(rule='fixed', margin=0)] + [dict(rule=name, margin=margin)
                                                  for margin in (0, 0.012, 0.025)] for name in rule_names}


def fit(args):
    split = exp.load_split(with_views=True, with_signal=True, view_file=args.views)
    families = ABLATION if args.ablation else FAMILIES
    stage = 'consensus_ablation' if args.ablation else 'consensus'
    all_groups = groups(('median',) if args.ablation else RULES)
    recipes = sorted({(row['rule'], row['margin']) for group in all_groups.values() for row in group})
    lookup = {row: k for k, row in enumerate(recipes)}
    r = np.empty((len(recipes), len(exp.CV_SEEDS), len(split.train_ids), len(exp.SETTINGS)))
    picks = np.empty(r.shape, dtype=int)
    for count, seed in enumerate(exp.CV_SEEDS):
        for fold, (fit, holdout) in enumerate(exp.stratified_folds(split.train.group, seed)):
            x_train, x_query = split.train.take(fit), split.train.take(holdout)
            y_train, y_query = split.train_y.take(fit), split.train_y.take(holdout)
            actual = exp.reward_cube(y_query, y_train.normalizer())
            panel = tune_panel(x_train, y_train, families)
            predicted = panel_predictions(x_query, x_train, y_train, panel)
            for k, (rule, margin) in enumerate(recipes):
                actions = panel_routes(*predicted, y_train, {'rule': rule, 'margin': margin}, panel)
                r[k, count, holdout] = exp.picked_values(actual, actions)
                picks[k, count, holdout] = actions
            print(f'Seed {seed} fold {fold}: experts tuned on the donor set', flush=True)
    scores = [exp.metrics(record.reshape(-1, len(exp.SETTINGS))) for record in r]
    panel = tune_panel(split.train, split.train_y, families)
    actual = exp.reward_cube(split.valid_y, split.train_y.normalizer())
    final, search = {}, {}
    for name, group in all_groups.items():
        search[name] = [{'params': row, 'cv': scores[lookup[(row['rule'], row['margin'])]]} for row in group]
        selection = [max(search[name], key=lambda row: row['cv'][setting]) for setting in exp.SETTINGS]
        params = {'family': 'consensus', 'rules': {s: row['params'] for s, row in zip(exp.SETTINGS, selection)},
                  'panel': panel}
        cv = {s: row['cv'][s] for s, row in zip(exp.SETTINGS, selection)}
        cv['composite'] = sum(cv.values()) / len(exp.SETTINGS)
        chosen = [lookup[(row['params']['rule'], row['params']['margin'])] for row in selection]
        oof_picks = np.stack([picks[j, :, :, s] for s, j in enumerate(chosen)], axis=-1)
        valid = replay(split, params)
        metrics = exp.metrics(exp.picked_values(actual, valid))
        final[name] = {'params': params, 'cv': cv, 'metrics': metrics, 'picks': valid.tolist(),
                       'oof_picks': oof_picks.tolist()}
        print(name, 'CV', cv, 'validation', metrics, flush=True)
    values = {'stage': stage, 'validation_trials': len(final), 'results': final, 'cv_search': search,
              'actions': exp.ACTION_NAMES, 'settings': exp.SETTINGS, 'train_ids': split.train_ids,
              'cv_seeds': exp.CV_SEEDS, 'validation_ids': split.valid_ids, 'expert_catalog': families,
              'manifest_sha256': hashlib.sha256(exp.MANIFEST.read_bytes()).hexdigest(),
              'created_utc': datetime.now(timezone.utc).isoformat()}
    exp.dumps(args.output / f'{stage}.json', values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=exp.OUTPUT)
    parser.add_argument('--views', type=Path, default=exp.VIEW_FILE)
    parser.add_argument('--ablation', action='store_true')
    fit(parser.parse_args())


if __name__ == '__main__':
    main()
