"""Regularized soft-label logistic fits for positive and negative action contrasts."""

import numpy as np


def add_intercept(features):
    return np.column_stack((np.ones(len(features)), features))


def logistic(value):
    return 1 / (1 + np.exp(-np.clip(value, -35, 35)))


def contrast_logits(train_features, query_features, targets, ridge):
    x = add_intercept(train_features)
    query = add_intercept(query_features)
    fractions = (targets.sum(axis=0) + 0.5) / (len(targets) + 1)
    prior = np.zeros((x.shape[1], targets.shape[1]))
    prior[0] = np.log(fractions / (1 - fractions))
    regularizer = np.eye(x.shape[1]) * ridge
    regularizer[0, 0] = 0.1 * ridge
    coefficients = prior.copy()
    for _ in range(12):
        probability = logistic(x @ coefficients)
        curvature = probability * (1 - probability)
        weighted = x.T[None, :, :] * curvature.T[:, None, :]
        hessian = weighted @ x + regularizer
        gradient = x.T @ (probability - targets) + regularizer @ (coefficients - prior)
        step = np.linalg.solve(hessian, gradient.T[:, :, None]).squeeze(axis=-1).T
        coefficients -= np.clip(step, -2, 2)
    return logistic(query @ coefficients)


def linear_contrast(train_features, query_features, targets, ridge):
    x = add_intercept(train_features)
    penalty = np.eye(x.shape[1]) * ridge
    penalty[0, 0] = 0
    coefficients = np.linalg.solve(x.T @ x + penalty, x.T @ targets)
    return add_intercept(query_features) @ coefficients
