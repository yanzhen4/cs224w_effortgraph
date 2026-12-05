"""Track completed trials and independently audit their fixed-validation predictions."""

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import data
import sol_experiment as experiment


def read_trials(out):
    trials = {}
    for path in sorted(out.glob('*.json')):
        if path.stem.startswith(('prior_', 'verification', 'audit', 'analysis', 'progress')):
            continue
        payload = json.loads(path.read_text())
        if 'stage' in payload and 'results' in payload:
            trials[payload['stage']] = payload
    return trials


def progress(out, current):
    trials = read_trials(out)
    completed = []
    policies = []
    unique_picks = set()
    for stage, result in trials.items():
        completed.append({'stage': stage, 'artifact': f'{stage}.json',
                          'validation_trials': result['validation_trials'],
                          'train_cv_candidates': sum(map(len, result['cv_search'].values()))})
        policies.extend({'stage': stage, 'policy': name, 'metrics': row['metrics'],
                         'train_cv': row['cv']} for name, row in result['results'].items())
        for row in result['results'].values():
            unique_picks.add(np.array(row['picks'], dtype=np.uint8).tobytes())
    if (out / 'prior_gnn_checkpoints.json').exists():
        prior = json.loads((out / 'prior_gnn_checkpoints.json').read_text())
        completed.insert(0, {'stage': 'prior GNN replay', 'artifact': 'prior_gnn_checkpoints.json',
                             'historical_checkpoints_evaluated': prior['checkpoint_count']})
    for path in sorted(out.glob('analysis_*.json')):
        completed.append({'stage': path.stem, 'artifact': path.name, 'validation_trials': 0})
    payload = {'updated_utc': datetime.now(timezone.utc).isoformat(), 'current_branch': current,
               'target_composite': 0.30, 'completed_experiments': completed,
               'validation_trials': sum(r.get('validation_trials', 0) for r in completed),
               'unique_validation_prediction_matrices': len(unique_picks),
               'train_cv_candidates': sum(r.get('train_cv_candidates', 0) for r in completed),
               'best_validation': max(policies, key=lambda row: row['metrics']['composite'], default=None),
               'best_train_cv': max(policies, key=lambda row: row['train_cv']['composite'], default=None)}
    experiment.dumps(out / 'progress.json', payload)
    return payload


def replay(split, params):
    if params.get('family') == 'consensus':
        from sol_consensus import replay as replay_consensus
        return replay_consensus(split, params)
    if params.get('family') == 'dataset_selector':
        from sol_dataset_selector import replay as replay_dataset_selector
        return replay_dataset_selector(split, params)
    if 'family' in params:
        return experiment.validation_actions(split, params)
    return np.stack([experiment.validation_actions(split, params[s])[:, j]
                    for j, s in enumerate(experiment.SETTINGS)], axis=1)


def poison_unlabeled_outcomes(split):
    table = data.load()
    train_ids = set(split.train_ids)
    mask = np.array([sample_id not in train_ids for sample_id in table.ids])
    rng = np.random.default_rng(11235)
    score, cost = table.P.copy(), table.C.copy()
    score[mask] = rng.normal(5, 3, (mask.sum(), len(data.CONFIGS)))
    cost[mask] = np.exp(rng.normal(11, 2, score[mask].shape))
    with patch.object(data, 'load', return_value=replace(table, P=score, C=cost)):
        poisoned = experiment.load_split(with_views=split.train.views is not None,
                                         with_signal=split.train.signal is not None,
                                         with_retrieval=split.train.retrieval is not None)
    np.testing.assert_array_equal(poisoned.train_y.score, split.train_y.score)
    np.testing.assert_array_equal(poisoned.train_y.cost, split.train_y.cost)
    assert not np.array_equal(poisoned.valid_y.score, split.valid_y.score)
    return poisoned, int(mask.sum())


def check_fold_features(split):
    raw = np.stack((split.train_y.score, np.log(split.train_y.cost)), axis=-1)
    _, withheld = next(experiment.stratified_folds(split.train.group, seed=917, count=4))
    poisoned = raw.copy()
    poisoned[withheld] += np.array([11, 17])
    for geometry in ('semantic', 'style'):
        original = experiment.cross_fitted_neighborhoods(split.train, raw, geometry)
        altered = experiment.cross_fitted_neighborhoods(split.train, poisoned, geometry)
        np.testing.assert_array_equal(original[withheld], altered[withheld])
    rng = np.random.default_rng(236)
    x, y = rng.normal(size=(30, 6)), rng.normal(size=(30, 9))
    kernel = x @ x.T
    from sol_kernel_mix import ridge_with_loo
    predicted, _ = ridge_with_loo(kernel, kernel, y, ridge=2.6)
    for i in range(len(y)):
        support = np.arange(len(y)) != i
        _, actual = ridge_with_loo(kernel[np.ix_(support, support)], kernel[i:i + 1, support],
                                  y[support], ridge=2.6)
        np.testing.assert_allclose(predicted[i], actual[0], atol=1e-11, rtol=0)
    return {'oof_holdout_perturbation': 'passed for semantic and style neighborhood features',
            'analytic_loo_explicit_fits': len(y)}


def check_saved_predictions(out, metrics_only=False):
    trials = read_trials(out)
    composite_models = bool({'consensus', 'consensus_ablation', 'dataset_selector'}.intersection(trials))
    split = experiment.load_split(with_views=not metrics_only and bool(experiment.VIEW_STAGES.intersection(trials) or composite_models),
                                  with_signal=not metrics_only and bool(experiment.SIGNAL_STAGES.intersection(trials) or composite_models),
                                  with_retrieval=not metrics_only and bool(experiment.RETRIEVAL_STAGES.intersection(trials)))
    checks = {}
    if not metrics_only:
        poisoned, changed_rows = poison_unlabeled_outcomes(split)
        selected = np.array([83, 14, 50])
        query_only = replace(split, valid_ids=[split.valid_ids[i] for i in selected], valid=split.valid.take(selected),
                             valid_y=split.valid_y.take(selected))
        checks = {'changed_outcome_rows': changed_rows,
                  'fold_checks': check_fold_features(split),
                  'poisoning': 'all validation and excluded outcomes replaced',
                  'original_predictions_equal': True, 'poisoned_predictions_equal': True,
                  'query_subset_predictions_equal': True}
    manifest_hash = hashlib.sha256(experiment.MANIFEST.read_bytes()).hexdigest()
    audited = []
    for stage, result in trials.items():
        assert result['manifest_sha256'] == manifest_hash
        assert tuple(result['actions']) == experiment.ACTION_NAMES
        assert tuple(result['settings']) == experiment.SETTINGS
        assert result['validation_ids'] == split.valid_ids and result['train_ids'] == split.train_ids
        for name, row in result['results'].items():
            picks = np.array(row['picks'], dtype=int)
            assert picks.shape == (len(split.valid_ids), len(data.SETTINGS))
            assert np.all((0 <= picks) & (picks < len(data.CONFIGS)))
            engine = result.get('engine', 'numpy')
            if not metrics_only:
                if engine == 'cuda_pyg':
                    assert row['checks']['masked_training_targets'] and row['checks']['checkpoint_replayed']
                else:
                    np.testing.assert_array_equal(picks, replay(split, row['params']), err_msg=name)
                    np.testing.assert_array_equal(picks, replay(poisoned, row['params']), err_msg=name)
                    np.testing.assert_array_equal(picks[selected], replay(query_only, row['params']), err_msg=name)
            baseline_norm = data.Normalizer(split.train_y.score, split.train_y.cost)
            recovered = {}
            for j, (setting, (alpha, beta)) in enumerate(zip(experiment.SETTINGS, data.SETTINGS)):
                p = split.valid_y.score[np.arange(len(picks)), picks[:, j]]
                c = split.valid_y.cost[np.arange(len(picks)), picks[:, j]]
                recovered[setting] = float(baseline_norm.reward(p, c, alpha, beta).mean())
            recovered['composite'] = sum(recovered.values()) / len(data.SETTINGS)
            for setting in recovered:
                np.testing.assert_allclose(recovered[setting], row['metrics'][setting], rtol=0, atol=1e-12)
            audited.append({'stage': stage, 'policy': name, 'metrics': recovered, 'engine': engine})
    payload = {'audited_policies': audited, 'manifest_sha256': manifest_hash, **checks,
               'source_sha256': {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in
                                 [('questions', data.DEFAULT_SET), ('scores', data.RUNS / 'full/scores.jsonl'),
                                  ('embeddings', experiment.EMBEDDINGS)]}}
    experiment.dumps(out / ('audit_metrics.json' if metrics_only else 'audit.json'), payload)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('progress', 'verify'))
    parser.add_argument('--branch', default='verification')
    parser.add_argument('--output', type=Path, default=experiment.OUTPUT)
    parser.add_argument('--metrics-only', action='store_true', help='Recalculate reward directly from the saved actions.')
    options = parser.parse_args()
    if options.action == 'progress':
        result = progress(options.output, options.branch)
        print(json.dumps(result, indent=2))
    else:
        result = check_saved_predictions(options.output, options.metrics_only)
        cpu = sum(row['engine'] == 'numpy' for row in result['audited_policies'])
        gpu = len(result['audited_policies']) - cpu
        if options.metrics_only:
            print(f'Confirmed metrics for {cpu + gpu} saved policies.')
        else:
            print(f'Confirmed metrics for {cpu + gpu} policies. Replayed {cpu} locally with masked outcomes; '
                  f'{gpu} use the recorded CUDA masking and checkpoint replay.')


if __name__ == '__main__':
    main()
