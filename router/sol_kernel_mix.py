"""Learn mixtures of fixed kernels from exact leave-one-out predictions."""

import numpy as np


def ridge_with_loo(gram, query, targets, ridge):
    """Kernel ridge with an unpenalized intercept and PRESS leave-one-out residuals."""
    inverse = np.linalg.solve(gram + ridge * np.eye(len(gram)), np.eye(len(gram)))
    u = inverse.sum(axis=1)
    denominator = u.sum()
    intercept = (u @ targets) / denominator
    dual = inverse @ (targets - intercept)
    diagonal = inverse.diagonal() - u ** 2 / denominator
    return targets - dual / diagonal[:, None], intercept + query @ dual


def project_simplex(vector):
    ordered = np.sort(vector)[::-1]
    margins = (np.cumsum(ordered) - 1) / np.arange(1, len(ordered) + 1)
    threshold = margins[np.flatnonzero(ordered > margins)[-1]]
    return np.maximum(vector - threshold, 0)


def mixture_weights(errors, regularization):
    rows = len(errors)
    count = errors.shape[1]
    prior = np.full(count, 1 / count)
    hessian = errors.T @ errors / rows + regularization * np.eye(count)
    step = 1 / np.linalg.eigvalsh(hessian)[-1]
    weights = prior
    for _ in range(100):
        weights = project_simplex(weights - step * (hessian @ weights - regularization * prior))
    return weights


def fit_mix(kernels, targets, ridge, regularization, contrasts):
    estimates = [ridge_with_loo(train, query, targets, ridge) for train, query in kernels]
    responses = targets - targets.mean(axis=1, keepdims=True) if contrasts else targets
    scale = np.maximum(responses.std(axis=0), 0.02)
    errors = []
    for held_out, _ in estimates:
        residual = held_out - targets
        if contrasts:
            residual -= residual.mean(axis=1, keepdims=True)
        errors.append((residual / scale).ravel())
    weights = mixture_weights(np.column_stack(errors), regularization)
    predicted = np.sum(np.stack([pred for _, pred in estimates], axis=2) * weights, axis=2)
    return predicted, weights
