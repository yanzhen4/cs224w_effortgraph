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
    for stage, result in trials.items():
        completed.append({'stage': stage, 'artifact': f'{stage}.json',
                          'validation_trials': result['validation_trials'],
                          'train_cv_candidates': sum(map(len, result['cv_search'].values()))})
        policies.extend({'stage': stage, 'policy': name, 'metrics': row['metrics'],
                         'train_cv': row['cv']} for name, row in result['results'].items())
    if (out / 'prior_gnn_checkpoints.json').exists():
        prior = json.loads((out / 'prior_gnn_checkpoints.json').read_text())
        completed.insert(0, {'stage': 'prior GNN replay', 'artifact': 'prior_gnn_checkpoints.json',
                             'historical_checkpoints_evaluated': prior['checkpoint_count']})
    payload = {'updated_utc': datetime.now(timezone.utc).isoformat(), 'current_branch': current,
               'target_composite': 0.30, 'completed_experiments': completed,
               'validation_trials': sum(r.get('validation_trials', 0) for r in completed),
               'train_cv_candidates': sum(r.get('train_cv_candidates', 0) for r in completed),
               'best_validation': max(policies, key=lambda row: row['metrics']['composite'], default=None),
               'best_train_cv': max(policies, key=lambda row: row['train_cv']['composite'], default=None)}
    experiment.dumps(out / 'progress.json', payload)
    return payload


def replay(split, params):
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
                                         with_signal=split.train.signal is not None)
    np.testing.assert_array_equal(poisoned.train_y.score, split.train_y.score)
    np.testing.assert_array_equal(poisoned.train_y.cost, split.train_y.cost)
    assert not np.array_equal(poisoned.valid_y.score, split.valid_y.score)
    return poisoned, int(mask.sum())


def check_saved_predictions(out):
    trials = read_trials(out)
    split = experiment.load_split(with_views='views' in trials, with_signal='signal' in trials)
    poisoned, changed_rows = poison_unlabeled_outcomes(split)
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
            np.testing.assert_array_equal(picks, replay(split, row['params']), err_msg=name)
            np.testing.assert_array_equal(picks, replay(poisoned, row['params']), err_msg=name)
            baseline_norm = data.Normalizer(split.train_y.score, split.train_y.cost)
            recovered = {}
            for j, (setting, (alpha, beta)) in enumerate(zip(experiment.SETTINGS, data.SETTINGS)):
                p = split.valid_y.score[np.arange(len(picks)), picks[:, j]]
                c = split.valid_y.cost[np.arange(len(picks)), picks[:, j]]
                recovered[setting] = float(baseline_norm.reward(p, c, alpha, beta).mean())
            recovered['composite'] = sum(recovered.values()) / len(data.SETTINGS)
            for setting in recovered:
                np.testing.assert_allclose(recovered[setting], row['metrics'][setting], rtol=0, atol=1e-12)
            audited.append({'stage': stage, 'policy': name, 'metrics': recovered})
    payload = {'audited_policies': audited, 'changed_outcome_rows': changed_rows,
               'manifest_sha256': manifest_hash, 'poisoning': 'all validation and excluded outcomes replaced',
               'original_predictions_equal': True, 'poisoned_predictions_equal': True}
    experiment.dumps(out / 'audit.json', payload)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('progress', 'verify'))
    parser.add_argument('--branch', default='verification')
    parser.add_argument('--output', type=Path, default=experiment.OUTPUT)
    options = parser.parse_args()
    if options.action == 'progress':
        result = progress(options.output, options.branch)
        print(json.dumps(result, indent=2))
    else:
        result = check_saved_predictions(options.output)
        print(f"Confirmed {len(result['audited_policies'])} policies against saved actions and masked outcomes.")


if __name__ == '__main__':
    main()
