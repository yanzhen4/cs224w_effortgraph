"""Fixed-split continuous-outcome routers. Run with python router/sol_experiment.py."""

import argparse
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import data
from sol_embedding import FILE as RETRIEVAL_FILE, load_embeddings
from sol_features import Features, load_question_features
from sol_hierarchical import contextual_quality
from sol_kernel_mix import fit_mix
from sol_local_signal import OUTPUT as SIGNAL_FILE, load_signal
from sol_pairwise import contrast_logits, linear_contrast
from sol_policy_tree import fit as fit_policy_tree
from sol_views import VIEW_FILE, load_views


ROOT = data.ROOT
MANIFEST = ROOT / 'data/sampled_v4_balance/fixed_380_100/manifest.json'
EMBEDDINGS = ROOT / 'data/embeddings/all-MiniLM-L6-v2.npz'
OUTPUT = ROOT / 'runs/router/sol_3h_20261205'
SETTINGS = ('quality', 'balanced', 'cost')
COEFFICIENTS = np.array([(a, -b) for a, b in data.SETTINGS])
ACTION_NAMES = tuple(' '.join(config) for config in data.CONFIGS)
CV_SEEDS = (224, 225, 226)
STAGES = ('neighbors', 'diffusion', 'structure', 'calibration', 'views', 'signal', 'cost_focus', 'policy_tree',
          'hierarchical', 'kernel_mix', 'retrieval', 'paired_gate', 'dueling', 'spectral')
VIEW_STAGES = {'views', 'cost_focus', 'hierarchical', 'kernel_mix', 'spectral'}
SIGNAL_STAGES = {'signal'}
RETRIEVAL_STAGES = {'retrieval', 'paired_gate', 'spectral'}


@dataclass(frozen=True)
class Outcomes:
    score: np.ndarray
    cost: np.ndarray

    def take(self, rows):
        return Outcomes(self.score[rows], self.cost[rows])

    def normalizer(self):
        return data.Normalizer(self.score, self.cost)

    def normalized(self, norm):
        score = (self.score - norm.p[0]) / (norm.p[1] - norm.p[0])
        cost = (np.log(self.cost) - norm.c[0]) / (norm.c[1] - norm.c[0])
        return np.stack((score, cost), axis=-1)


@dataclass(frozen=True)
class Split:
    train_ids: list
    valid_ids: list
    train: Features
    valid: Features
    train_y: Outcomes
    valid_y: Outcomes


def load_split(with_views=False, with_signal=False, with_retrieval=False, view_file=VIEW_FILE):
    manifest = json.loads(MANIFEST.read_text())
    assert [tuple(c) for c in manifest['configs']] == data.CONFIGS
    assert tuple(manifest['settings']) == SETTINGS
    assert [tuple(manifest['settings'][s]) for s in SETTINGS] == data.SETTINGS
    train_ids, valid_ids = manifest['train_ids'], manifest['test_ids']
    assert len(train_ids) == len(set(train_ids)) == 380
    assert len(valid_ids) == len(set(valid_ids)) == 100
    assert not set(train_ids).intersection(valid_ids)
    table = data.load()
    assert len(set(table.ids)) == len(table.ids)
    with np.load(EMBEDDINGS) as cached:
        assert list(cached['ids']) == table.ids
        query = cached['query'].astype(np.float64)
    query /= np.linalg.norm(query, axis=1, keepdims=True)
    index = {sample_id: row for row, sample_id in enumerate(table.ids)}
    selected = np.array([index[q] for q in train_ids + valid_ids])
    subtype, style = load_question_features(train_ids + valid_ids)
    views = load_views(train_ids + valid_ids, view_file) if with_views else None
    signal = load_signal(train_ids + valid_ids) if with_signal else None
    retrieval = load_embeddings(train_ids + valid_ids) if with_retrieval else None
    features = Features(table.dataset[selected], table.group[selected], query[selected], subtype, style,
                        views, signal, retrieval)
    outcomes = Outcomes(table.P, table.C)
    train, valid = slice(0, len(train_ids)), slice(len(train_ids), None)
    return Split(train_ids, valid_ids, features.take(train), features.take(valid),
                 outcomes.take(selected[train]), outcomes.take(selected[valid]))


def dumps(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def stratified_folds(groups, seed, count=5):
    rng = np.random.default_rng(seed)
    fold = np.empty(len(groups), dtype=int)
    offset = 0
    for group in np.unique(groups):
        rows = rng.permutation(np.flatnonzero(groups == group))
        fold[rows] = (np.arange(len(rows)) + offset) % count
        offset = (offset + len(rows)) % count
    for k in range(count):
        yield np.flatnonzero(fold != k), np.flatnonzero(fold == k)


def normalize_rows(weights):
    return weights / weights.sum(axis=1, keepdims=True)


def uniform_weights(query, support):
    return np.full((len(query.group), len(support.group)), 1 / len(support.group))


def prior_weights(query, support, group_strength=12, dataset_strength=18):
    uniform = uniform_weights(query, support)
    dataset_match = query.dataset[:, None] == support.dataset
    count = dataset_match.sum(axis=1, keepdims=True)
    dataset = (dataset_match + dataset_strength * uniform) / (count + dataset_strength)
    group_match = query.group[:, None] == support.group
    count = group_match.sum(axis=1, keepdims=True)
    return (group_match + group_strength * dataset) / (count + group_strength)


def similarity(query, support, task_bonus=0):
    cosine = query.query @ support.query.T
    return cosine + task_bonus * (query.group[:, None] == support.group)


def neighbor_weights(sim, k, temperature):
    k = min(k, sim.shape[1])
    order = np.argsort(-sim, axis=1, kind='stable')[:, :k]
    near = np.take_along_axis(sim, order, axis=1)
    local = np.ones_like(near)
    if temperature:
        local = np.exp((near - near[:, :1]) / temperature)
    result = np.zeros_like(sim)
    np.put_along_axis(result, order, normalize_rows(local), axis=1)
    return result


def smooth(weights, values):
    return (weights @ values.reshape(len(values), -1)).reshape(-1, *values.shape[1:])


def predict(query, support, outcomes, params):
    """The prediction API receives support outcomes and query features only."""
    norm = outcomes.normalizer()
    values = outcomes.normalized(norm)
    family = params['family']
    if family == 'global':
        return smooth(uniform_weights(query, support), values)
    prior = prior_weights(query, support, params.get('group_strength', 12))
    if family == 'prior':
        return smooth(prior, values)
    if family == 'knn':
        return predict_knn(query, support, values, prior, params)
    if family == 'diffusion':
        return predict_diffusion(query, support, values, prior, params)
    if family == 'kernel':
        return predict_kernel(query, support, values, params)
    if family == 'structured':
        return predict_structured(query, support, values, params)
    if family == 'anchor':
        return predict_anchor(query, support, values, params)
    if family == 'stacked':
        return predict_stacked(query, support, outcomes, params)
    if family == 'views':
        return predict_views(query, support, values, params)
    if family == 'signal':
        return predict_signal(query, support, values, params)
    if family == 'cost_focus':
        return predict_cost_focus(query, support, values, params)
    if family == 'hierarchical':
        return predict_hierarchical(query, support, values, params)
    if family == 'kernel_mix':
        return predict_kernel_mix(query, support, outcomes, params)
    if family == 'retrieval':
        return predict_retrieval(query, support, values, params)
    if family == 'spectral':
        return predict_spectral(query, support, values, params)
    raise ValueError(f'Unknown policy family: {family}')


def predict_knn(query, support, values, prior, params):
    sim = similarity(query, support, params['task_bonus'])
    near = neighbor_weights(sim, params['k'], params['temperature'])
    mix = params['neighbor_fraction']
    return smooth(mix * near + (1 - mix) * prior, values)


def predict_diffusion(query, support, values, prior, params):
    train_sim = similarity(support, support, task_bonus=0.08)
    np.fill_diagonal(train_sim, -np.inf)
    train_edges = neighbor_weights(train_sim, params['k'], temperature=0.08)
    query_sim = similarity(query, support, task_bonus=0.08)
    query_edges = neighbor_weights(query_sim, params['k'], temperature=0.08)
    restart = params['restart']
    diffused = values
    for _ in range(params['steps']):
        diffused = restart * values + (1 - restart) * smooth(train_edges, diffused)
    return (0.6 * smooth(query_edges, diffused) + 0.4 * smooth(prior, values))


def query_kernel(query, support, gamma):
    kernel = (0.25 * (query.dataset[:, None] == support.dataset)
              + 0.5 * (query.group[:, None] == support.group))
    if gamma:
        kernel += np.exp(gamma * (similarity(query, support) - 1))
    return kernel


def kernel_regression(gram, edges, values, ridge):
    regularized = gram + ridge * np.eye(len(gram))
    center = values.mean(axis=0)
    residuals = (values - center).reshape(len(values), -1)
    coefficients = np.linalg.solve(regularized, residuals)
    return center + (edges @ coefficients).reshape(-1, *center.shape)


def predict_kernel(query, support, values, params):
    gamma, ridge = params['gamma'], params['ridge']
    gram = query_kernel(support, support, gamma)
    edges = query_kernel(query, support, gamma)
    return kernel_regression(gram, edges, values, ridge)


def style_kernel(query, support, scale):
    x, y = query.style / scale, support.style / scale
    square_distance = np.maximum((x * x).sum(axis=1)[:, None] + (y * y).sum(axis=1)
                                 - 2 * x @ y.T, 0)
    return np.exp(-square_distance / (2 * x.shape[1]))


def structured_kernel(query, support, scale, gamma):
    subtype = (query.subtype[:, None] == support.subtype) & (support.subtype != '')
    style = style_kernel(query, support, scale)
    same_dataset = query.dataset[:, None] == support.dataset
    result = query_kernel(query, support, gamma) + 0.4 * subtype + (0.3 + 0.7 * same_dataset) * style
    return result


def action_smoother(strength):
    models, efforts = np.indices((3, 3)).reshape(2, -1)
    model_gap = np.abs(models[:, None] - models)
    effort_gap = np.abs(efforts[:, None] - efforts)
    adjacency = ((model_gap == 0) & (effort_gap == 1)).astype(float)
    adjacency += 0.25 * ((model_gap == 1) & (effort_gap == 0))
    laplacian = np.diag(adjacency.sum(axis=1)) - adjacency
    return np.linalg.solve(np.eye(len(adjacency)) + strength * laplacian, np.eye(len(adjacency)))


def predict_structured(query, support, values, params):
    scale = np.maximum(support.style.std(axis=0), 0.5)
    gram = structured_kernel(support, support, scale, params['gamma'])
    edges = structured_kernel(query, support, scale, params['gamma'])
    if params['mode'] == 'shared':
        # A common linear smoother commutes with the reward's linear combination.
        return kernel_regression(gram, edges, values, params['score_ridge'])
    score = kernel_regression(gram, edges, values[:, :, 0], params['score_ridge'])
    if params['action_strength']:
        mean = values[:, :, 0].mean(axis=0)
        score = mean + (score - mean) @ action_smoother(params['action_strength'])
    cost_gram = structured_kernel(support, support, scale, gamma=0)
    cost_edges = structured_kernel(query, support, scale, gamma=0)
    cost = kernel_regression(cost_gram, cost_edges, values[:, :, 1], params['cost_ridge'])
    return np.stack((score, cost), axis=-1)


def predict_anchor(query, support, values, params):
    prior = prior_weights(query, support, group_strength=params['group_strength'])
    return smooth(prior, values)


def local_outcomes(query, support, raw, graph):
    if graph == 'semantic':
        affinity = similarity(query, support, task_bonus=0.08)
    elif graph == 'style':
        scale = np.maximum(support.style.std(axis=0), 0.5)
        affinity = (style_kernel(query, support, scale)
                    + 0.1 * (query.dataset[:, None] == support.dataset)
                    + 0.15 * (query.group[:, None] == support.group))
    else:
        raise ValueError(f'Unknown neighborhood geometry: {graph}')
    edges = neighbor_weights(affinity, 24, temperature=0.08)
    raw_local = smooth(edges, raw)
    center = raw_local.mean(axis=1, keepdims=True)
    return np.concatenate((raw_local - center, center), axis=1).reshape(len(raw_local), -1)


def cross_fitted_neighborhoods(support, raw, graph):
    descriptors = np.empty((len(raw), (len(ACTION_NAMES) + 1) * 2))
    for donors, receivers in stratified_folds(support.group, seed=917, count=4):
        descriptors[receivers] = local_outcomes(support.take(receivers), support.take(donors),
                                                raw[donors], graph)
    return descriptors


def predict_stacked(query, support, outcomes, params):
    norm = outcomes.normalizer()
    raw = np.stack((outcomes.score, np.log(outcomes.cost)), axis=-1)
    scale = np.maximum(support.style.std(axis=0), 0.5)
    gram = structured_kernel(support, support, scale, gamma=0)
    edges = structured_kernel(query, support, scale, gamma=0)
    graph = params['graph']
    if graph:
        train_local = cross_fitted_neighborhoods(support, raw, graph)
        query_local = local_outcomes(query, support, raw, graph)
        center = train_local.mean(axis=0)
        scale = np.maximum(train_local.std(axis=0), np.tile([0.05, 0.20], len(ACTION_NAMES) + 1))
        train_local, query_local = (train_local - center) / scale, (query_local - center) / scale
        gram += train_local @ train_local.T / train_local.shape[1]
        edges += query_local @ train_local.T / train_local.shape[1]
    score = kernel_regression(gram, edges, raw[:, :, 0], params['score_ridge'])
    cost = kernel_regression(gram, edges, raw[:, :, 1], params['cost_ridge'])
    return np.stack(((score - norm.p[0]) / (norm.p[1] - norm.p[0]),
                     (cost - norm.c[0]) / (norm.c[1] - norm.c[0])), axis=-1)


def option_kernel(query, support, scale):
    x = query.views.choice_stats / scale
    y = support.views.choice_stats / scale
    distance = ((x[:, None, :] - y) ** 2).mean(axis=2)
    multiple_choice = (query.dataset[:, None] != 'livebench') & (support.dataset != 'livebench')
    return np.exp(-0.5 * distance) * multiple_choice


def extra_view_kernel(query, support, geometry):
    if geometry == 'lexical':
        lexical = (query.views.lexical @ support.views.lexical.T).astype(np.float64)
        return 0.7 * lexical + 0.3 * lexical ** 2
    cosine = query.views.body @ support.views.body.T
    body = np.exp(3 * (cosine - 1))
    if geometry == 'body':
        return body
    if geometry == 'multiview':
        MC = (query.dataset[:, None] != 'livebench') & (support.dataset != 'livebench')
        choices = np.exp(3 * (query.views.choice @ support.views.choice.T - 1)) * MC
        return 0.55 * body + 0.2 * np.exp(3 * (similarity(query, support) - 1)) + 0.25 * choices
    raise ValueError(f'Unknown view geometry: {geometry}')


def predict_views(query, support, values, params):
    style_scale = np.maximum(support.style.std(axis=0), 0.5)
    option_scale = np.maximum(support.views.choice_stats.std(axis=0), 0.05)
    gram = (structured_kernel(support, support, style_scale, gamma=0)
            + 0.25 * option_kernel(support, support, option_scale))
    edges = (structured_kernel(query, support, style_scale, gamma=0)
             + 0.25 * option_kernel(query, support, option_scale))
    cost = kernel_regression(gram, edges, values[:, :, 1], ridge=0.8)
    geometry = params['graph']
    if geometry:
        gram += extra_view_kernel(support, support, geometry)
        edges += extra_view_kernel(query, support, geometry)
    score = kernel_regression(gram, edges, values[:, :, 0], params['score_ridge'])
    prior = values[:, :, 0].mean(axis=0)
    score = prior + (score - prior) @ action_smoother(0.5)
    return np.stack((score, cost), axis=-1)


def signal_kernel(query, support, scale, center, mode):
    x, y = (query.signal - center) / scale, (support.signal - center) / scale
    body_x, body_y = x[:, :3], y[:, :3]
    same_dataset = query.dataset[:, None] == support.dataset
    if mode == 'linear':
        body = body_x @ body_y.T / body_x.shape[1]
    else:
        body = np.exp(-0.5 * ((body_x[:, None] - body_y) ** 2).mean(axis=2))
    result = (0.25 + 0.25 * same_dataset) * body
    if mode != 'body':
        choice_x, choice_y = x[:, 3:], y[:, 3:]
        mc = (query.dataset[:, None] != 'livebench') & (support.dataset != 'livebench')
        if mode == 'linear':
            choice = choice_x @ choice_y.T / choice_x.shape[1]
        else:
            choice = np.exp(-0.5 * ((choice_x[:, None] - choice_y) ** 2).mean(axis=2))
        result += (0.4 + 0.4 * same_dataset) * mc * choice
    return result


def predict_signal(query, support, values, params):
    style_scale = np.maximum(support.style.std(axis=0), 0.5)
    gram = structured_kernel(support, support, style_scale, gamma=0)
    edges = structured_kernel(query, support, style_scale, gamma=0)
    mode = params['signal']
    if mode:
        choice = support.signal[support.dataset != 'livebench', 3:]
        centers = np.concatenate((support.signal[:, :3].mean(axis=0), choice.mean(axis=0)))
        stds = np.concatenate((support.signal[:, :3].std(axis=0), choice.std(axis=0)))
        scales = np.maximum(stds, 0.06)
        gram += signal_kernel(support, support, scales, centers, mode)
        edges += signal_kernel(query, support, scales, centers, mode)
    score = kernel_regression(gram, edges, values[:, :, 0], params['score_ridge'])
    cost = kernel_regression(gram, edges, values[:, :, 1], ridge=1.5)
    return np.stack((score, cost), axis=-1)


def predict_cost_focus(query, support, values, params):
    prior_weights_for_query = (prior_weights(query, support, group_strength=32)
                               if params['task_quality'] else uniform_weights(query, support))
    score = prior_weights_for_query @ values[:, :, 0]
    style_scale = np.maximum(support.style.std(axis=0), 0.5)
    gram = structured_kernel(support, support, style_scale, gamma=0)
    edges = structured_kernel(query, support, style_scale, gamma=0)
    costs = values[:, :, 1]
    mean = costs.mean(axis=1, keepdims=True)
    predicted_mean = kernel_regression(gram, edges, mean, ridge=1)
    contrast = costs - mean
    if params['text_graph']:
        gram += (0.55 * extra_view_kernel(support, support, 'lexical')
                 + 0.45 * extra_view_kernel(support, support, 'body'))
        edges += (0.55 * extra_view_kernel(query, support, 'lexical')
                  + 0.45 * extra_view_kernel(query, support, 'body'))
    predicted_contrast = kernel_regression(gram, edges, contrast, params['cost_ridge'])
    center = contrast.mean(axis=0)
    cost = predicted_mean + center + (predicted_contrast - center) @ action_smoother(0.35)
    return np.stack((score, cost), axis=-1)


def predict_hierarchical(query, support, values, params):
    score, deviation = contextual_quality(query, support, values[:, :, 0], params['strength'])
    if params['lexical']:
        similarity = query.views.lexical @ support.views.lexical.T
        similarity += 0.12 * (query.group[:, None] == support.group)
        score += 0.3 * smooth(neighbor_weights(similarity, 24, 0.1), deviation)
    scale = np.maximum(support.style.std(axis=0), 0.5)
    gram = structured_kernel(support, support, scale, gamma=0)
    edges = structured_kernel(query, support, scale, gamma=0)
    cost = kernel_regression(gram, edges, values[:, :, 1], ridge=1)
    return np.stack((score, cost), axis=-1)


def predict_kernel_mix(query, support, outcomes, params):
    scale = np.maximum(support.style.std(axis=0), 0.5)
    task_gram = query_kernel(support, support, gamma=0)
    task_edges = query_kernel(query, support, gamma=0)
    style_gram = structured_kernel(support, support, scale, gamma=0)
    style_edges = structured_kernel(query, support, scale, gamma=0)
    kernels = [(task_gram, task_edges), (style_gram, style_edges)]
    if params['semantic']:
        for geometry in ('body', 'lexical'):
            kernels.append((style_gram + extra_view_kernel(support, support, geometry),
                            style_edges + extra_view_kernel(query, support, geometry)))
    score, _ = fit_mix(kernels, outcomes.score, ridge=6, regularization=params['shrink'],
                       contrasts=params['contrast'])
    cost, _ = fit_mix(kernels, np.log(outcomes.cost), ridge=1, regularization=params['shrink'],
                      contrasts=params['contrast'])
    norm = outcomes.normalizer()
    return np.stack(((score - norm.p[0]) / (norm.p[1] - norm.p[0]),
                     (cost - norm.c[0]) / (norm.c[1] - norm.c[0])), axis=-1)


def retrieval_kernel(query, support, view):
    x, y = query.retrieval[:, view], support.retrieval[:, view]
    return np.exp(3 * (x @ y.T - 1)).astype(np.float64)


def predict_retrieval(query, support, values, params):
    scale = np.maximum(support.style.std(axis=0), 0.5)
    gram = structured_kernel(support, support, scale, gamma=0)
    edges = structured_kernel(query, support, scale, gamma=0)
    cost = kernel_regression(gram, edges, values[:, :, 1], ridge=1)
    view = params['view']
    if view is not None:
        gram += retrieval_kernel(support, support, view)
        edges += retrieval_kernel(query, support, view)
    score = kernel_regression(gram, edges, values[:, :, 0], params['score_ridge'])
    center = values[:, :, 0].mean(axis=0)
    score = center + (score - center) @ action_smoother(0.5)
    return np.stack((score, cost), axis=-1)


def spectral_features(query, support, geometry, dimensions):
    if geometry == 'minilm':
        train, target = support.views.body, query.views.body
    else:
        train, target = support.retrieval[:, 1], query.retrieval[:, 1]
    adjacency = train @ train.T
    np.fill_diagonal(adjacency, -np.inf)
    adjacency = neighbor_weights(adjacency, 24, temperature=0.08)
    adjacency = (adjacency + adjacency.T) / 2
    degree = np.sqrt(adjacency.sum(axis=1))
    eigenvalues, eigenvectors = np.linalg.eigh(adjacency / degree[:, None] / degree)
    basis = eigenvectors[:, -(dimensions + 1):-1] / degree[:, None]
    normalized_values = np.maximum(eigenvalues[-(dimensions + 1):-1], 0.2)
    query_edges = neighbor_weights(target @ train.T, 24, temperature=0.08)
    embedded = (query_edges @ basis) / normalized_values
    center = basis.mean(axis=0)
    variance = np.maximum(basis.std(axis=0), 1e-6)
    return (basis - center) / variance, (embedded - center) / variance


def predict_spectral(query, support, values, params):
    scale = np.maximum(support.style.std(axis=0), 0.5)
    gram = structured_kernel(support, support, scale, gamma=0)
    edges = structured_kernel(query, support, scale, gamma=0)
    cost = kernel_regression(gram, edges, values[:, :, 1], ridge=1)
    if params['graph']:
        train, target = spectral_features(query, support, params['graph'], params['components'])
        gram += 0.5 * train @ train.T / train.shape[1]
        edges += 0.5 * target @ train.T / train.shape[1]
    score = kernel_regression(gram, edges, values[:, :, 0], ridge=params['ridge'])
    return np.stack((score, cost), axis=-1)


def take_actions(predicted_outcomes):
    rewards = predicted_outcomes @ COEFFICIENTS.T
    return np.stack([data.best(rewards[:, :, j], predicted_outcomes[:, :, 1])
                     for j in range(len(SETTINGS))], axis=1)


def choose_actions(predicted, support_y, params):
    choices = take_actions(predicted)
    margin = params.get('margin')
    if margin is None:
        return choices
    training_mean = support_y.normalized(support_y.normalizer()).mean(axis=0, keepdims=True)
    baseline = take_actions(training_mean)[0]
    rewards = predicted @ COEFFICIENTS.T
    advantages = picked_values(rewards, choices) - rewards[:, baseline, np.arange(len(SETTINGS))]
    return np.where(advantages > margin, choices, baseline)


def policy_tree_actions(query, support, support_y, params):
    def static_features(features):
        category = features.dataset[:, None] == np.unique(support.dataset)
        return np.column_stack((category, features.style[:, [0, 2, 4, 5, 6, 10]]))

    x_train, x_query = static_features(support), static_features(query)
    if params['graph']:
        raw = np.stack((support_y.score, np.log(support_y.cost)), axis=-1)
        graph = params['graph']
        x_train = np.column_stack((x_train, cross_fitted_neighborhoods(support, raw, graph)))
        x_query = np.column_stack((x_query, local_outcomes(query, support, raw, graph)))
    r = reward_cube(support_y, support_y.normalizer())
    trees = [fit_policy_tree(x_train, r[:, :, i], 24 * r[:, :, i].mean(axis=0), params['depth'],
                             params['min_leaf'], penalty=0.006)
             for i in range(len(SETTINGS))]
    return np.stack([tree.predict(x_query) for tree in trees], axis=1)


def paired_gate_actions(query, support, support_y, params):
    weights = prior_weights(query, support, group_strength=25)
    geometry = params['graph']
    if geometry is not None:
        if geometry == 'minilm':
            affinity = similarity(query, support, task_bonus=0.07)
        else:
            affinity = query.retrieval[:, 1] @ support.retrieval[:, 1].T
            affinity += 0.07 * (query.group[:, None] == support.group)
        weights = 0.55 * neighbor_weights(affinity, 32, temperature=0.08) + 0.45 * weights
    normative = support_y.normalized(support_y.normalizer())
    r = normative @ COEFFICIENTS.T
    base = take_actions(normative.mean(axis=0, keepdims=True))[0]
    difference = r - r[:, base, np.arange(len(base))][:, None, :]
    estimate = smooth(weights, difference)
    squared_weights = weights ** 2
    mass = squared_weights.sum(axis=1)[:, None, None]
    variance = smooth(squared_weights, difference ** 2)
    variance -= 2 * estimate * smooth(squared_weights, difference)
    variance += mass * estimate ** 2
    adjusted = estimate - params['penalty'] * np.sqrt(np.maximum(variance, 0) / (1 - mass))
    cost = smooth(weights, normative[:, :, 1])
    return np.stack([data.best(adjusted[:, :, j], cost) for j in range(len(SETTINGS))], axis=1)


def dueling_actions(query, support, support_y, params):
    def descriptors(features):
        dataset = features.dataset[:, None] == np.unique(support.dataset)
        task = features.group[:, None] == np.unique(support.group)
        scale = np.maximum(support.style.std(axis=0), 0.5)
        style = (features.style - support.style.mean(axis=0)) / scale
        return np.column_stack((dataset, 0.8 * task, 0.45 * style))

    x, x_query = descriptors(support), descriptors(query)
    if params['graph']:
        raw = np.stack((support_y.score, np.log(support_y.cost)), axis=-1)
        x_local = cross_fitted_neighborhoods(support, raw, 'semantic')
        q_local = local_outcomes(query, support, raw, 'semantic')
        center = x_local.mean(axis=0)
        scale = np.maximum(x_local.std(axis=0), np.tile([0.08, 0.25], len(ACTION_NAMES) + 1))
        x = np.column_stack((x, 0.35 * (x_local - center) / scale))
        x_query = np.column_stack((x_query, 0.35 * (q_local - center) / scale))
    y = support_y.normalized(support_y.normalizer())
    baseline = take_actions(y.mean(axis=0, keepdims=True))[0]
    difference = y[:, :, 0, None] - y[:, baseline, 0][:, None, :]
    if params['mode'] == 'logit':
        win_loss = np.stack((np.maximum(difference, 0), np.maximum(-difference, 0)), axis=-1)
        fit = contrast_logits(x, x_query, win_loss.reshape(len(x), -1), params['ridge'])
        fit = fit.reshape(len(x_query), *win_loss.shape[1:])
        fit /= np.maximum(fit.sum(axis=-1, keepdims=True), 1)
        predicted_quality = fit[:, :, :, 0] - fit[:, :, :, 1]
    else:
        fit = linear_contrast(x, x_query, difference.reshape(len(x), -1), params['ridge'])
        predicted_quality = fit.reshape(len(x_query), *difference.shape[1:])
    cost_scale = np.maximum(support.style.std(axis=0), 0.5)
    gram = structured_kernel(support, support, cost_scale, gamma=0)
    links = structured_kernel(query, support, cost_scale, gamma=0)
    costs = kernel_regression(gram, links, y[:, :, 1], ridge=1)
    cost_difference = costs[:, :, None] - costs[:, baseline][:, None, :]
    expected = predicted_quality * COEFFICIENTS[:, 0] + cost_difference * COEFFICIENTS[:, 1]
    expected[:, baseline, np.arange(len(SETTINGS))] = 0
    picks = np.stack([data.best(expected[:, :, j], costs) for j in range(len(SETTINGS))], axis=1)
    return np.where(picked_values(expected, picks) > params['margin'], picks, baseline)


def actions_for_query(query, support, support_y, params):
    if params['family'] == 'policy_tree':
        return policy_tree_actions(query, support, support_y, params)
    if params['family'] == 'paired_gate':
        return paired_gate_actions(query, support, support_y, params)
    if params['family'] == 'dueling':
        return dueling_actions(query, support, support_y, params)
    return choose_actions(predict(query, support, support_y, params), support_y, params)


def reward_cube(outcomes, norm):
    return np.stack([norm.reward(outcomes.score, outcomes.cost, a, b)
                     for a, b in data.SETTINGS], axis=-1)


def picked_values(values, picks):
    return values[np.arange(len(picks))[:, None], picks, np.arange(len(SETTINGS))]


def metrics(picked_rewards):
    mean = picked_rewards.mean(axis=0)
    return {**dict(zip(SETTINGS, mean.tolist())), 'composite': float(mean.mean())}


def references(split):
    norm = split.train_y.normalizer()
    cube = reward_cube(split.valid_y, norm)
    rows = len(split.valid_ids)
    train_r = reward_cube(split.train_y, norm)
    train_fixed = np.broadcast_to(train_r.mean(0).argmax(0), (rows, len(SETTINGS)))
    score_oracle = data.best(split.valid_y.score, split.valid_y.cost)
    oracle = np.stack([data.best(cube[:, :, j], split.valid_y.cost)
                       for j in range(len(SETTINGS))], axis=1)
    policies = {name: np.full((rows, len(SETTINGS)), j) for j, name in enumerate(ACTION_NAMES)}
    policies['fixed per setting (training selected)'] = train_fixed
    policies['fixed per setting (validation upper reference)'] = np.broadcast_to(
        cube.mean(0).argmax(0), (rows, len(SETTINGS)))
    policies['score oracle'] = np.broadcast_to(score_oracle[:, None], (rows, len(SETTINGS)))
    policies['reward oracle'] = oracle
    return {name: {'metrics': metrics(picked_values(cube, picks)), 'picks': picks.tolist()}
            for name, picks in policies.items()}


def candidates(stage):
    if stage == 'neighbors':
        return {'global': [{'family': 'global'}],
                'task_prior': [{'family': 'prior', 'group_strength': j} for j in (2, 12, 40)],
                'knn': [dict(family='knn', k=k, temperature=t, task_bonus=b, neighbor_fraction=f)
                        for k in (8, 24, 60) for t in (0, 0.08)
                        for b in (0, 0.14) for f in (0.4, 1)]}
    if stage == 'diffusion':
        return {
            'diffusion': [dict(family='diffusion', k=k, restart=restart, steps=4)
                          for k in (12, 32) for restart in (0.2, 0.5, 0.8)],
            'kernel': [dict(family='kernel', gamma=gamma, ridge=ridge)
                       for gamma in (0.75, 3, 9) for ridge in (0.3, 1.5, 6)],
            'kernel_task_only': [dict(family='kernel', gamma=0, ridge=ridge)
                                 for ridge in (0.3, 1.5, 6)],
        }
    if stage == 'structure':
        margins = (0, 0.012, 0.03)
        return {
            'task_gate': [dict(family='anchor', task=True, group_strength=g, margin=m)
                          for g in (4, 20) for m in margins],
            'structured_direct': [dict(family='structured', mode='shared', gamma=3,
                                       score_ridge=r, margin=m)
                                  for r in (1.5, 6, 18) for m in margins],
            'structured_split': structure_candidates(3, margins),
            'structured_split_no_semantic': structure_candidates(0, margins),
        }
    if stage == 'calibration':
        return {name: [dict(family='stacked', graph=graph, score_ridge=score, cost_ridge=cost, margin=margin)
                       for score in (8, 32) for cost in (0.8, 4) for margin in (0.015, 0.03)]
                for name, graph in [('oof_semantic', 'semantic'), ('oof_style', 'style'),
                                    ('oof_ablation', None)]}
    if stage == 'views':
        return {name: [dict(family='views', graph=graph, score_ridge=score, margin=margin)
                       for score in (6, 24) for margin in (0.015, 0.03)]
                for name, graph in [('body_graph', 'body'), ('multi_view_graph', 'multiview'),
                                    ('lexical_graph', 'lexical'), ('views_ablation', None)]}
    if stage == 'signal':
        return {name: [dict(family='signal', signal=mode, score_ridge=score, margin=margin)
                       for score in (6, 24) for margin in (0.015, 0.03)]
                for name, mode in [('confidence_graph', 'rbf'), ('confidence_linear', 'linear'),
                                   ('surprisal_graph', 'body'), ('confidence_ablation', None)]}
    if stage == 'cost_focus':
        return {name: [{'family': 'global'}] + [dict(family='cost_focus', text_graph=graph, task_quality=task,
                                                      cost_ridge=ridge, margin=margin)
                                                for task in (False, True) for ridge in (0.5, 3)
                                                for margin in (0, 0.015)]
                for name, graph in [('cost_edges', True), ('cost_structure_only', False)]}
    if stage == 'policy_tree':
        return {name: [{'family': 'global'}] + [dict(family='policy_tree', graph=graph, depth=depth, min_leaf=leaf)
                                                for depth in (1, 2) for leaf in (36, 64)]
                for name, graph in [('reward_tree_semantic', 'semantic'), ('reward_tree_style', 'style'),
                                    ('reward_tree_ablation', None)]}
    if stage == 'hierarchical':
        return {name: [{'family': 'global'}] + [dict(family='hierarchical', strength=strength,
                                                      lexical=lexical, margin=margin)
                                                for strength in (0.5, 1.5) for margin in (0.0, 0.015)]
                for name, lexical in [('hierarchical_prior', False), ('hierarchical_lexical', True)]}
    if stage == 'kernel_mix':
        return {name: [{'family': 'global'}] + [dict(family='kernel_mix', semantic=semantic, contrast=contrast,
                                                      shrink=shrink, margin=margin)
                                                for shrink in (0.002, 0.015) for margin in (0.01, 0.03)]
                for name, semantic, contrast in [('loo_mix_contrast', True, True), ('loo_mix_absolute', True, False),
                                                 ('loo_mix_ablation', False, True)]}
    if stage == 'retrieval':
        return {name: [{'family': 'global'}] + [dict(family='retrieval', view=view, score_ridge=score, margin=margin)
                                                for score in (6, 24) for margin in (0.015, 0.03)]
                for name, view in [('retrieval_topic', 0), ('retrieval_reasoning', 1), ('retrieval_ablation', None)]}
    if stage == 'paired_gate':
        return {name: [{'family': 'global'}] + [dict(family='paired_gate', graph=mode, penalty=penalty)
                                                for penalty in (0.65, 1.25, 1.75)]
                for name, mode in [('paired_minilm', 'minilm'), ('paired_retrieval', 'retrieval'),
                                   ('paired_task_prior', None)]}
    if stage == 'dueling':
        return {name: [{'family': 'global'}] + [dict(family='dueling', graph=has_graph, mode=mode,
                                                      ridge=ridge, margin=margin)
                                                for ridge in (5, 18) for margin in (0.015, 0.03)]
                for name, has_graph, mode in [('pair_logit_graph', True, 'logit'), ('pair_ridge_graph', True, 'ridge'),
                                               ('pair_logit_ablation', False, 'logit')]}
    if stage == 'spectral':
        return {name: [{'family': 'global'}] + [dict(family='spectral', graph=graph, components=dimensions,
                                                      ridge=ridge, margin=0.03)
                                                for dimensions in ((8, 16) if graph else (0,)) for ridge in (6, 24)]
                for name, graph in [('spectral_minilm', 'minilm'), ('spectral_retrieval', 'retrieval'),
                                    ('spectral_ablation', None)]}
    raise ValueError(f'Unknown stage: {stage}')


def structure_candidates(gamma, margins):
    return [dict(family='structured', mode='split', gamma=gamma, score_ridge=score,
                 cost_ridge=cost, action_strength=action, margin=margin)
            for score in (6, 18) for cost in (0.5, 3) for action in (0, 1)
            for margin in margins]


def cross_validate(split, params, seeds):
    repeated = []
    picks_by_seed = []
    for seed in seeds:
        rewards = np.empty((len(split.train_ids), len(SETTINGS)))
        all_picks = np.empty_like(rewards, dtype=int)
        for support_rows, query_rows in stratified_folds(split.train.group, seed):
            support = split.train.take(support_rows)
            query = split.train.take(query_rows)
            support_y = split.train_y.take(support_rows)
            picks = actions_for_query(query, support, support_y, params)
            rewards[query_rows] = picked_values(
                reward_cube(split.train_y.take(query_rows), support_y.normalizer()), picks)
            all_picks[query_rows] = picks
        repeated.append(rewards)
        picks_by_seed.append(all_picks)
    return metrics(np.concatenate(repeated)), picks_by_seed


def run_stage(split, stage, out, seeds, train_only=False):
    results = {}
    search = {}
    cube = None if train_only else reward_cube(split.valid_y, split.train_y.normalizer())
    for name, configs in candidates(stage).items():
        rows = []
        for params in configs:
            cv, oof_picks = cross_validate(split, params, seeds)
            rows.append({'params': params, 'cv': cv, 'oof_picks': oof_picks})
        search[name] = [{'params': row['params'], 'cv': row['cv']} for row in rows]
        if stage not in ('neighbors', 'diffusion'):
            chosen = [max(rows, key=lambda row: row['cv'][setting]) for setting in SETTINGS]
            params = {setting: row['params'] for setting, row in zip(SETTINGS, chosen)}
            cv = {setting: row['cv'][setting] for setting, row in zip(SETTINGS, chosen)}
            cv['composite'] = sum(cv.values()) / len(SETTINGS)
            oof = [np.stack([row['oof_picks'][i][:, j] for j, row in enumerate(chosen)], axis=1)
                   for i in range(len(seeds))]
        else:
            chosen = max(rows, key=lambda row: row['cv']['composite'])
            params, cv, oof = chosen['params'], chosen['cv'], chosen['oof_picks']
        row = {'params': params, 'cv': cv, 'oof_picks': [p.tolist() for p in oof]}
        if not train_only:
            if 'family' in params:
                picks = validation_actions(split, params)
            else:
                picks = np.stack([validation_actions(split, params[setting])[:, j]
                                  for j, setting in enumerate(SETTINGS)], axis=1)
            row.update(metrics=metrics(picked_values(cube, picks)), picks=picks.tolist())
        results[name] = row
        print(name, params, 'CV', cv, 'validation', row.get('metrics'), flush=True)
    payload = {'stage': stage, 'created_utc': datetime.now(timezone.utc).isoformat(),
               'manifest_sha256': hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
               'settings': SETTINGS, 'actions': ACTION_NAMES, 'cv_seeds': seeds,
               'train_ids': split.train_ids, 'validation_ids': split.valid_ids,
               'validation_trials': 0 if train_only else len(results), 'results': results, 'cv_search': search}
    if stage in VIEW_STAGES:
        payload['query_views_sha256'] = hashlib.sha256(VIEW_FILE.read_bytes()).hexdigest()
    if stage in SIGNAL_STAGES:
        payload['query_signal_sha256'] = hashlib.sha256(SIGNAL_FILE.read_bytes()).hexdigest()
    if stage in RETRIEVAL_STAGES:
        payload['qwen_embeddings_sha256'] = hashlib.sha256(RETRIEVAL_FILE.read_bytes()).hexdigest()
    filename = f'analysis_{stage}_cv.json' if train_only else f'{stage}.json'
    dumps(out / filename, payload)


def validation_actions(split, params):
    return actions_for_query(split.valid, split.train, split.train_y, params)


def verify(split):
    norm = split.train_y.normalizer()
    expected = json.loads(MANIFEST.read_text())['normalizer']
    np.testing.assert_allclose((*norm.p, *norm.c), list(expected.values()), rtol=0, atol=1e-12)
    cube = reward_cube(split.valid_y, norm)
    np.testing.assert_allclose(split.valid_y.normalized(norm) @ COEFFICIENTS.T, cube, rtol=0, atol=1e-12)
    previous = json.loads((data.RUNS / 'router/l4_fixed_380_100_seed0/summary.json').read_text())
    parity = {}
    for method, records in previous.items():
        picks = []
        for setting in SETTINGS:
            record = records[setting]
            by_id = dict(zip(record['sample_ids'], record['picks']))
            picks.append([by_id[q] for q in split.valid_ids])
        rewards = metrics(picked_values(cube, np.array(picks).T))
        np.testing.assert_allclose([rewards[s] for s in SETTINGS],
                                   [records[s]['reward'] for s in SETTINGS], rtol=0, atol=1e-12)
        parity[method] = rewards
    reference = references(split)
    np.testing.assert_allclose(reference['gpt-5-mini low']['metrics']['composite'],
                               0.21820699, rtol=0, atol=5e-9)
    for seed in CV_SEEDS:
        seen = []
        for support, query in stratified_folds(split.train.group, seed):
            assert not np.intersect1d(support, query).size
            seen.extend(query)
        assert sorted(seen) == list(range(380))
    return {'normalizer': expected, 'historical_metric_parity': parity,
            'references': reference, 'cv_support_masks': 'passed'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('verify', *STAGES))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--train-only', action='store_true')
    args = parser.parse_args()
    split = load_split(with_views=args.stage in VIEW_STAGES, with_signal=args.stage in SIGNAL_STAGES,
                       with_retrieval=args.stage in RETRIEVAL_STAGES)
    if args.stage == 'verify':
        result = verify(split)
        dumps(args.output / 'verification.json', result)
        print(json.dumps({k: v['metrics'] for k, v in result['references'].items()}, indent=2))
    else:
        run_stage(split, args.stage, args.output, CV_SEEDS, train_only=args.train_only)


if __name__ == '__main__':
    main()
