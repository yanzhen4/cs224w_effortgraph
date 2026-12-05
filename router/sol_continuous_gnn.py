"""Fixed-width continuous-outcome ablation of the prior heterogeneous GNN on L4."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from torch import nn

import graph_capacity as graph
from graph_mlp_head import MLPGraphRouter
import sol_experiment as exp


WIDTH = 16
SEED = 0
EPOCHS = (20, 60, 120, 180)
MARGINS = (0.0, 0.015, 0.03)
MODES = ('outcome_edges', 'self_only')
INITIAL = ('fixed', 0, 0.0)
RUN = 'continuous_gnn'


class ContinuousGraphRouter(MLPGraphRouter):
    def __init__(self):
        super().__init__(WIDTH)
        self.decoder[-1] = nn.Linear(WIDTH, 2)
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)


class Context:
    def __init__(self, descriptions):
        metadata = json.loads((descriptions / 'descriptions.json').read_text())
        assert tuple(map(tuple, metadata['configs'])) == tuple(exp.data.CONFIGS)
        self.groups = {name: i for i, name in enumerate(metadata['groups'])}
        with np.load(descriptions / 'description_embeddings.npz') as cached:
            self.static = {key: torch.as_tensor(cached[key], device='cuda') for key in ('task', 'config')}

    def tensors(self, support, query=None):
        q, g = support.query, support.group
        if query is not None:
            q = np.concatenate((q, query.query))
            g = np.concatenate((g, query.group))
        features = {**self.static, 'query': torch.as_tensor(q, dtype=torch.float32, device='cuda')}
        return features, torch.tensor([self.groups[name] for name in g], device='cuda')


def relative(value):
    return value - value.mean(dim=1, keepdim=True)


def labels(outcomes):
    value = np.stack((outcomes.score, np.log(outcomes.cost)), axis=-1)
    return torch.as_tensor(value, dtype=torch.float32, device='cuda')


def make_batch(groups, support, targets, raw, mode):
    donors = raw[support]
    low, high = donors.amin(dim=(0, 1)), donors.amax(dim=(0, 1))
    normalized = (raw - low) / (high - low)
    history = normalized[support]
    same = groups[targets, None] == groups[support]
    count = same.sum(dim=1, keepdim=True)
    average = history.mean(dim=0)
    local = same.float() @ history.flatten(1)
    prior = ((local + 24 * average.flatten()) / (count + 24)).reshape(-1, 9, 2)
    edges = graph.graph_edges(groups, support, normalized)
    if mode == 'self_only':
        edges = {name: (edge[:, :0], value[:0]) for name, (edge, value) in edges.items()}
    elif mode == 'topology_only':
        for name in ('qc', 'cq'):
            edge, value = edges[name]
            edges[name] = edge, torch.zeros_like(value)
    return edges, prior, normalized


def estimate(model, features, edges, groups, targets, prior):
    raw = model(features, edges, groups, targets)
    return prior + 0.25 * relative(torch.tanh(raw))


def check_mask(model, features, groups, raw, mode):
    head = torch.arange(min(24, len(raw)), device='cuda')
    support = torch.arange(len(head), len(raw), device='cuda')
    original, prior, _ = make_batch(groups, support, head, raw, mode)
    poisoned = raw.clone()
    poisoned[head] = torch.tensor([390.0, -100.0], device='cuda')
    altered, changed_prior, _ = make_batch(groups, support, head, poisoned, mode)
    torch.testing.assert_close(prior, changed_prior, atol=0, rtol=0)
    for name in original:
        for before, after in zip(original[name], altered[name]):
            torch.testing.assert_close(before, after, atol=0, rtol=0)
    with torch.no_grad():
        before = estimate(model, features, original, groups, head, prior)
        after = estimate(model, features, altered, groups, head, changed_prior)
    torch.testing.assert_close(before, after, atol=1e-6, rtol=1e-5)


def inference(model, context, support, support_y, query, mode):
    features, groups = context.tensors(support, query)
    sources = torch.arange(len(support.group), device='cuda')
    targets = torch.arange(len(sources), len(groups), device='cuda')
    edges, prior, _ = make_batch(groups, sources, targets, labels(support_y), mode)
    model.eval()
    with torch.inference_mode():
        return estimate(model, features, edges, groups, targets, prior).cpu().numpy().astype(np.float64)


def train(context, x_train, y_train, x_query, mode, snapshots, save_dir=None, objective='outcomes', init_seed=SEED):
    torch.manual_seed(init_seed)
    generator = torch.Generator().manual_seed(init_seed)
    model = ContinuousGraphRouter().to('cuda')
    model.eval()
    features, groups = context.tensors(x_train)
    raw = labels(y_train)
    check_mask(model, features, groups, raw, mode)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
    predictions = {}
    losses = []
    loss_scale = torch.tensor([1.0, 4.0], device='cuda')
    coefficients = torch.as_tensor(exp.COEFFICIENTS.T, dtype=torch.float32, device='cuda')
    for epoch in range(1, max(snapshots) + 1):
        model.train()
        order = torch.randperm(len(groups), generator=generator).to('cuda')
        total = 0.0
        for begin in range(0, len(groups), 32):
            targets = order[begin:begin + 32]
            keep = torch.ones(len(groups), dtype=torch.bool, device='cuda')
            keep[targets] = False
            support = keep.nonzero().flatten()
            edges, prior, y = make_batch(groups, support, targets, raw, mode)
            predicted = estimate(model, features, edges, groups, targets, prior)
            if objective == 'expected_regret':
                prob = torch.softmax((predicted @ coefficients) / 0.08, dim=1)
                actual = y[targets] @ coefficients
                loss = (prob * (actual.max(dim=1, keepdim=True).values - actual)).sum(dim=1).mean()
            else:
                residual = relative(predicted - y[targets])
                loss = (residual.square() * loss_scale).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(targets)
        losses.append(total / len(groups))
        if epoch in snapshots:
            predictions[epoch] = inference(model, context, x_train, y_train, x_query, mode)
            if save_dir is not None:
                save_dir.mkdir(parents=True, exist_ok=True)
                path = save_dir / f'{mode}_{epoch:03}.pt'
                torch.save(model.state_dict(), path)
                single = inference(model, context, x_train, y_train, x_query.take(slice(0, 1)), mode)
                np.testing.assert_allclose(predictions[epoch][:1], single, atol=1e-5, rtol=1e-4)
    return predictions, losses


def cv_mode(split, context, mode, scratch, objective):
    candidates = [INITIAL] + [(mode, epoch, margin) for epoch in EPOCHS for margin in MARGINS]
    seed_rewards, seed_picks = [], []
    for seed in exp.CV_SEEDS:
        rewards = np.empty((len(candidates), len(split.train_ids), len(exp.SETTINGS)))
        picks = np.empty(rewards.shape, dtype=int)
        for fold, (support, query) in enumerate(exp.stratified_folds(split.train.group, seed)):
            cache = scratch / f'{mode}_{seed}_{fold}.npz'
            if cache.exists():
                with np.load(cache) as cached:
                    np.testing.assert_array_equal(cached['receivers'], query)
                    rewards[:, query] = cached['rewards']
                    picks[:, query] = cached['picks']
                print(f'{mode} CV seed {seed} fold {fold} | restored', flush=True)
                continue
            x_train, y_train = split.train.take(support), split.train_y.take(support)
            predicted, losses = train(context, x_train, y_train, split.train.take(query), mode, EPOCHS,
                                      objective=objective)
            actual = exp.reward_cube(split.train_y.take(query), y_train.normalizer())
            for j, (_, epoch, margin) in enumerate(candidates):
                if epoch:
                    actions = exp.choose_actions(predicted[epoch], y_train, {'margin': margin})
                else:
                    actions = exp.actions_for_query(split.train.take(query), x_train, y_train, {'family': 'global'})
                rewards[j, query] = exp.picked_values(actual, actions)
                picks[j, query] = actions
            temp = cache.with_suffix('.tmp.npz')
            np.savez_compressed(temp, receivers=query, rewards=rewards[:, query], picks=picks[:, query], losses=losses)
            temp.replace(cache)
            print(f'{mode} CV seed {seed} fold {fold} | losses {losses[0]:.5f} → {losses[-1]:.5f}', flush=True)
        seed_rewards.append(rewards)
        seed_picks.append(picks)
    scores = [exp.metrics(values) for values in np.concatenate(seed_rewards, axis=1)]
    selected = [int(np.argmax([score[setting] for score in scores])) for setting in exp.SETTINGS]
    seed_picks = np.array(seed_picks)
    picks = np.stack([seed_picks[:, row, :, j] for j, row in enumerate(selected)], axis=-1)
    search = [dict(params={'mode': method, 'epoch': epoch, 'margin': margin}, cv=score)
              for (method, epoch, margin), score in zip(candidates, scores)]
    return [search[j] for j in selected], picks, search


def validation_policy(split, context, params, saved):
    cache = {}
    picks = []
    for j, setting in enumerate(exp.SETTINGS):
        chosen = params[setting]
        epoch, mode = chosen['epoch'], chosen['mode']
        if epoch == 0:
            actions = exp.validation_actions(split, {'family': 'global'})
        else:
            key = mode, epoch
            if key not in cache:
                model = ContinuousGraphRouter().to('cuda')
                model.load_state_dict(torch.load(saved / f'{mode}_{epoch:03}.pt', weights_only=True, map_location='cuda'))
                cache[key] = inference(model, context, split.train, split.train_y, split.valid, mode)
            actions = exp.choose_actions(cache[key], split.train_y, chosen)
        picks.append(actions[:, j])
    return np.column_stack(picks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--descriptions', type=Path, default=exp.ROOT / 'runs/router/graph_mlp_full380_seed0')
    parser.add_argument('--output', type=Path, default=exp.OUTPUT)
    parser.add_argument('--replay', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--train-only', action='store_true')
    parser.add_argument('--objective', choices=('outcomes', 'expected_regret'), default='outcomes')
    args = parser.parse_args()
    if args.objective == 'expected_regret' and not args.train_only and not args.smoke:
        parser.error('The expected-regret comparison is run with --train-only.')
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError('Continuous GNN runs on CUDA')
    split = exp.load_split()
    context = Context(args.descriptions)
    if args.smoke:
        fit, holdout = next(exp.stratified_folds(split.train.group, exp.CV_SEEDS[0]))
        for mode in MODES:
            estimates, _ = train(context, split.train.take(fit), split.train_y.take(fit),
                                 split.train.take(holdout), mode, (1,), objective=args.objective)
            assert estimates[1].shape == (len(holdout), 9, 2)
            assert np.isfinite(estimates[1]).all()
            print(f'{mode}: one masked training epoch and held-out inference passed', flush=True)
        return
    artifact = args.output / f'{RUN}.json'
    if args.replay:
        result = json.loads(artifact.read_text())
        for name, row in result['results'].items():
            np.testing.assert_array_equal(row['picks'], validation_policy(split, context, row['params'], args.output))
            print(f'{name}: saved validation route replayed exactly', flush=True)
        return
    result = {'stage': RUN, 'settings': exp.SETTINGS, 'actions': exp.ACTION_NAMES, 'cv_seeds': exp.CV_SEEDS,
              'engine': 'cuda_pyg', 'width': WIDTH, 'seed': SEED, 'created_utc': datetime.now(timezone.utc).isoformat(),
              'manifest_sha256': hashlib.sha256(exp.MANIFEST.read_bytes()).hexdigest(), 'train_ids': split.train_ids,
              'validation_ids': split.valid_ids, 'validation_trials': 0 if args.train_only else len(MODES),
              'objective': args.objective, 'results': {}, 'cv_search': {}}
    cache_inputs = (Path(__file__), Path(graph.__file__), exp.MANIFEST,
                    args.descriptions / 'description_embeddings.npz', exp.EMBEDDINGS)
    digest = hashlib.sha256()
    digest.update(args.objective.encode())
    for path in cache_inputs:
        digest.update(path.read_bytes())
    result['engine_inputs_sha256'] = digest.hexdigest()
    scratch = exp.ROOT.parent / '.cache' / 'sol_3h_20261205' / 'gnn_cv' / digest.hexdigest()[:12]
    scratch.mkdir(parents=True, exist_ok=True)
    validation = None if args.train_only else exp.reward_cube(split.valid_y, split.train_y.normalizer())
    prefit = []
    for mode in MODES:
        selected, oof, search = cv_mode(split, context, mode, scratch, args.objective)
        prefit.append((mode, selected, oof, search))
    for mode, selected, oof, search in prefit:
        params = {s: row['params'] for s, row in zip(exp.SETTINGS, selected)}
        cv = {s: row['cv'][s] for s, row in zip(exp.SETTINGS, selected)}
        cv['composite'] = sum(cv.values()) / len(exp.SETTINGS)
        result['cv_search'][mode] = search
        if args.train_only:
            result['results'][mode] = {'params': params, 'cv': cv, 'oof_picks': oof.tolist(),
                                       'checks': {'masked_training_targets': True}}
            print(mode, args.objective, 'CV', cv, flush=True)
            continue
        epochs = sorted({row['epoch'] for row in params.values()} - {0})
        checks = {'masked_training_targets': True, 'checkpoint_replayed': True,
                  'single_query_invariant': True if epochs else None}
        if epochs:
            estimations, losses = train(context, split.train, split.train_y, split.valid, mode, epochs, args.output,
                                         objective=args.objective)
        else:
            estimations, losses = {}, []
        picks = validation_policy(split, context, params, args.output)
        for j, setting in enumerate(exp.SETTINGS):
            choice = params[setting]
            if choice['epoch']:
                initial = exp.choose_actions(estimations[choice['epoch']], split.train_y, choice)[:, j]
                np.testing.assert_array_equal(initial, picks[:, j])
        observed = exp.metrics(exp.picked_values(validation, picks))
        result['results'][mode] = {'params': params, 'cv': cv, 'metrics': observed, 'checks': checks,
                                   'picks': picks.tolist(), 'oof_picks': oof.tolist(), 'train_losses': losses}
        print(mode, 'CV', cv, 'validation', observed, flush=True)
    if args.train_only:
        artifact = args.output / f'analysis_gnn_{args.objective}_cv.json'
    exp.dumps(artifact, result)


if __name__ == '__main__':
    main()
