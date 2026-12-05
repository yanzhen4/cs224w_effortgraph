"""Decompose routing results and measure outcome autocorrelation on the training graph."""

import argparse
from pathlib import Path

import numpy as np

import sol_experiment as exp
from sol_audit import read_trials
from sol_views import load_questions


def training_variation(split):
    y = split.train_y
    reward = exp.reward_cube(y, y.normalizer())
    rows = len(reward)
    anchor = reward.mean(axis=0).argmax(axis=0)
    constant = np.broadcast_to(anchor, (rows, len(exp.SETTINGS)))
    gains = reward - reward[:, anchor, np.arange(len(anchor))][:, None]
    result = {'actions': exp.ACTION_NAMES, 'anchor_actions': anchor.tolist()}
    groups = {'all': np.ones(rows, bool)}
    groups.update({name: split.train.dataset == name for name in np.unique(split.train.dataset)})
    groups.update({name: split.train.group == name for name in np.unique(split.train.group)})
    result['groups'] = {name: {'n': int(mask.sum()),
                              'constant_policy': exp.metrics(exp.picked_values(reward, constant)[mask]),
                              'action_advantage': gains[mask].mean(axis=0).tolist(),
                              'reward_oracle_regret': exp.metrics(gains[mask].max(axis=1))}
                        for name, mask in groups.items()}
    return result


def observed_loss(split, params):
    sums = np.zeros((2, 2))
    baseline = np.zeros((2, 2))
    for seed in exp.CV_SEEDS:
        for donors, receivers in exp.stratified_folds(split.train.group, seed):
            support_y = split.train_y.take(donors)
            norm = support_y.normalizer()
            true = split.train_y.take(receivers).normalized(norm)
            uniform = support_y.normalized(norm).mean(axis=0)
            predicted = exp.predict(split.train.take(receivers), split.train.take(donors), support_y, params)
            for j, residual in enumerate((true - predicted, true - uniform)):
                centered = residual - residual.mean(axis=1, keepdims=True)
                errors = np.stack(((residual ** 2).sum(axis=(0, 1)),
                                   (centered ** 2).sum(axis=(0, 1))))
                if j == 0:
                    sums += errors
                else:
                    baseline += errors
    fraction_improved = 1 - sums / baseline
    return dict(zip(('quality', 'log_cost', 'quality_contrast', 'log_cost_contrast'),
                    fraction_improved.flatten().tolist()))


def residual_tensor(split):
    values = split.train_y.normalized(split.train_y.normalizer())
    relative = values - values.mean(axis=1, keepdims=True)
    residuals = np.concatenate((values, relative), axis=1)
    for group in np.unique(split.train.group):
        mask = split.train.group == group
        residuals[mask] -= residuals[mask].mean(axis=0)
    energy = (residuals ** 2).sum(axis=0, keepdims=True)
    return residuals / np.sqrt(np.maximum(energy, 1e-12))


def autocorrelation_permutation(split, similarity, draws):
    residuals = residual_tensor(split)
    edges = exp.neighbor_weights(similarity, 24, temperature=0.08)
    sym = 0.5 * (edges + edges.T)
    groups = [np.flatnonzero(split.train.group == group) for group in np.unique(split.train.group)]

    def aggregate(values):
        diffused = (sym @ values.reshape(len(values), -1)).reshape(values.shape)
        stat = (values * diffused).sum(axis=0)
        return np.concatenate((stat[:9].mean(0), stat[9:].mean(0)))

    observed = aggregate(residuals)
    rng = np.random.default_rng(8771)
    randomized = np.empty((draws, len(observed)))
    order = np.arange(len(similarity))
    for k in range(draws):
        for rows in groups:
            order[rows] = rng.permutation(rows)
        randomized[k] = aggregate(residuals[order])
    p = (1 + (randomized >= observed).sum(axis=0)) / (1 + draws)
    names = ('quality', 'log_cost', 'quality_contrast', 'log_cost_contrast')
    return {name: {'moran_i': float(stat), 'p_upper': float(prob)}
            for name, stat, prob in zip(names, observed, p)}


def training_diagnostics(split, trials, draws):
    matrices = {'original_minilm': exp.similarity(split.train, split.train),
                'body_minilm': split.train.views.body @ split.train.views.body.T,
                'lexical': split.train.views.lexical @ split.train.views.lexical.T,
                'text_structure': exp.style_kernel(split.train, split.train,
                                                   np.maximum(split.train.style.std(axis=0), 0.5))}
    autocorrelation = {}
    for name, affinity in matrices.items():
        np.fill_diagonal(affinity, -np.inf)
        autocorrelation[name] = autocorrelation_permutation(split, affinity, draws)
    selected = [('neighbors', 'knn'), ('diffusion', 'diffusion'),
                ('structure', 'structured_split_no_semantic'), ('calibration', 'oof_semantic'),
                ('views', 'body_graph'), ('views', 'views_ablation')]
    if 'signal' in trials:
        selected.append(('signal', 'confidence_graph'))
    loss = {}
    for stage, name in selected:
        spec = trials[stage]['results'][name]['params']
        loss[name] = observed_loss(split, spec if 'family' in spec else spec['balanced'])
    return {'within_task_permutation_draws': draws, 'residual_graph_autocorrelation': autocorrelation,
            'oof_fraction_mse_improvement_vs_constant': loss,
            'training_policy_headroom': training_variation(split)}


def breakdown(split, picks):
    truth = split.valid_y
    cube = exp.reward_cube(truth, split.train_y.normalizer())
    reward = exp.picked_values(cube, picks)
    score = truth.score[np.arange(len(picks))[:, None], picks]
    cost = truth.cost[np.arange(len(picks))[:, None], picks]
    dataset = split.valid.dataset
    subsets = {'all': np.ones(len(picks), dtype=bool)}
    subsets.update({name: dataset == name for name in np.unique(dataset)})
    result = {}
    for name, rows in subsets.items():
        result[name] = {'n': int(rows.sum()), 'reward': exp.metrics(reward[rows]), 'actions': {}}
        for i, s in enumerate(exp.SETTINGS):
            entries = {}
            for j, action in enumerate(exp.ACTION_NAMES):
                chosen = rows & (picks[:, i] == j)
                if chosen.any():
                    entries[action] = {'n': int(chosen.sum()), 'mean_score': float(score[chosen, i].mean()),
                                       'mean_cost_usd': float(cost[chosen, i].mean()),
                                       'mean_reward': float(reward[chosen, i].mean())}
            result[name]['actions'][s] = entries
    return result, reward


def paired_interval(diff, groups, draws=20000):
    rng = np.random.default_rng(32017)
    sampled_means = np.zeros((draws, diff.shape[1]))
    for group in np.unique(groups):
        rows = np.flatnonzero(groups == group)
        samples = rng.choice(rows, (draws, len(rows)), replace=True)
        sampled_means += diff[samples].sum(axis=1) / len(diff)
    distributions = np.column_stack((sampled_means, sampled_means.mean(axis=1)))
    interval = np.quantile(distributions, (0.025, 0.975), axis=0).T
    return {'difference': exp.metrics(diff), 'interval_95': dict(zip((*exp.SETTINGS, 'composite'),
                                                                     interval.tolist()))}


def text_overlap(split):
    def normalized(row):
        question, options = row
        return (' '.join(question.casefold().split()), tuple(' '.join(o.casefold().split()) for o in options))

    train = set(map(normalized, load_questions(split.train_ids)))
    valid = list(map(normalized, load_questions(split.valid_ids)))
    nearest = exp.similarity(split.valid, split.train).max(axis=1)
    return {'exact_question_and_options_matches': sum(row in train for row in valid),
            'minilm_cosine_above_095': int((nearest > 0.95).sum()),
            'nearest_cosine_quantiles': dict(zip(('p50', 'p90', 'p99', 'max'),
                                                  np.quantile(nearest, (0.5, 0.9, 0.99, 1)).tolist()))}


def slate_oracles(split):
    norm = split.train_y.normalizer()
    train = exp.reward_cube(split.train_y, norm).mean(axis=0)
    valid = exp.reward_cube(split.valid_y, norm)
    rank = np.argsort(-train, axis=0, kind='stable')
    result = {}
    for count in (1, 2, 3, 9):
        allowed = rank[:count]
        scores = np.column_stack([valid[:, allowed[:, j], j].max(axis=1) for j in range(len(exp.SETTINGS))])
        result[str(count)] = {'metrics': exp.metrics(scores),
                              'allowed': {name: [exp.ACTION_NAMES[i] for i in allowed[:, j]]
                                          for j, name in enumerate(exp.SETTINGS)}}
    return result


def score_cost_components(split, picks, default):
    norm = split.train_y.normalizer()
    actual = split.valid_y.normalized(norm)
    rows = np.arange(len(picks))[:, None]
    observed = actual[rows, picks]
    baseline = actual[rows, default]
    gap = observed - baseline
    result = {}
    for j, name in enumerate(exp.SETTINGS):
        component = gap[:, j] * exp.COEFFICIENTS[j]
        delta = component.sum(axis=1)
        result[name] = {'switches': int((picks[:, j] != default[:, j]).sum()),
                        'reward_improved': int((delta > 1e-12).sum()),
                        'reward_declined': int((delta < -1e-12).sum()),
                        'mean_score': float(split.valid_y.score[rows[:, 0], picks[:, j]].mean()),
                        'mean_baseline_score': float(split.valid_y.score[rows[:, 0], default[:, j]].mean()),
                        'mean_cost_usd': float(split.valid_y.cost[rows[:, 0], picks[:, j]].mean()),
                        'mean_baseline_cost_usd': float(split.valid_y.cost[rows[:, 0], default[:, j]].mean()),
                        'mean_quality_contribution': float(component[:, 0].mean()),
                        'mean_log_cost_contribution': float(component[:, 1].mean())}
    return result


def joint_bootstrap(split, trials, fixed, draws=20000):
    actual = exp.reward_cube(split.valid_y, split.train_y.normalizer())
    unique = {}
    for stage, meta in trials.items():
        for name, record in meta['results'].items():
            picks = np.array(record['picks'])
            key = picks.astype(np.uint8).tobytes()
            unique.setdefault(key, (stage + '/' + name, exp.picked_values(actual, picks).mean(axis=1)))
    names, columns = zip(*unique.values())
    values = np.column_stack(columns) - fixed.mean(axis=1, keepdims=True)
    estimate = values.mean(axis=0)
    rng = np.random.default_rng(7351)
    strata = [np.flatnonzero(split.valid.dataset == name) for name in np.unique(split.valid.dataset)]
    maximal = []
    for start in range(0, draws, 250):
        count = min(draws - start, 250)
        noise = np.zeros((count, len(names)))
        for rows in strata:
            idx = rng.choice(rows, size=(count, len(rows)), replace=True)
            noise += values[idx].sum(axis=1) / len(values)
        maximal.extend(np.abs(noise - estimate).max(axis=1))
    radius = float(np.quantile(maximal, 0.95))
    best = int(estimate.argmax())
    return {'distinct_policies': len(names), 'draws': draws, 'best': names[best],
            'best_composite_gain': float(estimate[best]), 'simultaneous_radius_95': radius,
            'best_joint_interval_95': [float(estimate[best] - radius), float(estimate[best] + radius)]}


def validation_diagnostics(split, trials):
    refs = exp.references(split)
    policies = {name: np.array(refs[name]['picks']) for name in ('fixed per setting (training selected)',
                                                                'gpt-5-mini low', 'reward oracle')}
    choices = [(stage, name, result) for stage, item in trials.items() for name, result in item['results'].items()]
    best_val = max(choices, key=lambda row: row[2]['metrics']['composite'])
    best_cv = max(choices, key=lambda row: row[2]['cv']['composite'])
    for stage, name, row in (best_val, best_cv):
        policies[stage + '/' + name] = np.array(row['picks'])
    for stage, name in [('structure', 'structured_split'), ('structure', 'structured_split_no_semantic'),
                        ('views', 'body_graph'), ('views', 'views_ablation'),
                        ('signal', 'confidence_graph'), ('signal', 'confidence_ablation'),
                        ('retrieval', 'retrieval_topic'), ('retrieval', 'retrieval_ablation'),
                        ('consensus', 'median'), ('consensus_ablation', 'median')]:
        if stage in trials:
            policies[stage + '/' + name] = np.array(trials[stage]['results'][name]['picks'])
    rows, values = {}, {}
    for name, picks in policies.items():
        rows[name], values[name] = breakdown(split, picks)
    fixed = values['fixed per setting (training selected)']
    deltas = {name: paired_interval(rewards - fixed, split.valid.dataset) for name, rewards in values.items()}
    pairs = [('views/body_graph', 'views/views_ablation'), ('structure/structured_split', 'structure/structured_split_no_semantic'),
             ('signal/confidence_graph', 'signal/confidence_ablation'), ('consensus/median', 'consensus_ablation/median'),
             ('retrieval/retrieval_topic', 'retrieval/retrieval_ablation')]
    graph = {a: paired_interval(values[a] - values[b], split.valid.dataset)
             for a, b in pairs if a in values and b in values}
    pair = 'consensus/median', 'retrieval/retrieval_ablation'
    simpler = paired_interval(values[pair[0]] - values[pair[1]], split.valid.dataset) if all(k in values for k in pair) else None
    return {'per_dataset_and_action': rows, 'paired_vs_fixed_per_setting': deltas, 'graph_ablation': graph,
            'consensus_vs_simple_structure': simpler,
            'best_validation': '/'.join(best_val[:2]), 'best_train_cv': '/'.join(best_cv[:2]),
            'bootstrap_strata': 'dataset', 'bootstrap_replicates': 20000, 'question_text_overlap': text_overlap(split),
            'oracle_within_train_ranked_slates': slate_oracles(split),
            'joint_bootstrap_vs_fixed_per_setting': joint_bootstrap(split, trials, fixed),
            'best_vs_fixed_reward_components': score_cost_components(split, policies['/'.join(best_val[:2])],
                                                                   policies['fixed per setting (training selected)'])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=('training', 'validation'))
    parser.add_argument('--permutations', type=int, default=1023)
    parser.add_argument('--output', type=Path, default=exp.OUTPUT)
    args = parser.parse_args()
    trials = read_trials(args.output)
    train = args.role == 'training'
    split = exp.load_split(with_views=train, with_signal=train and 'signal' in trials)
    result = (training_diagnostics(split, trials, args.permutations) if train
              else validation_diagnostics(split, trials))
    file = args.output / f'analysis_{args.role}.json'
    exp.dumps(file, result)
    print(file, flush=True)


if __name__ == '__main__':
    main()
