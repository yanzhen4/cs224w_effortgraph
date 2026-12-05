"""Shrink task-level action contrasts using their training-only covariance."""

import numpy as np


def group_means(values, labels):
    unique, index = np.unique(labels, return_inverse=True)
    count = np.bincount(index)
    total = np.zeros((len(unique), values.shape[1]))
    np.add.at(total, index, values)
    return unique, index, count, total / count[:, None]


def contextual_quality(query, support, quality, strength):
    # Action-independent question difficulty cancels when ranking the routes.
    relative = quality - quality.mean(axis=1, keepdims=True)
    groups, group_idx, group_n, means = group_means(relative, support.group)
    datasets, ds_idx, ds_n, dataset_avg = group_means(relative, support.dataset)
    # Every task group is contained in a dataset.
    group_ds = np.array([ds_idx[np.flatnonzero(group_idx == j)[0]] for j in range(len(groups))])
    centered = relative - means[group_idx]
    within_cov = centered.T @ centered / (len(quality) - len(groups))
    # This diagonal prior regularizes the common-offset null direction and rare contrasts.
    within_cov += 0.015 * np.eye(quality.shape[1])
    eigenvalues, basis = np.linalg.eigh(within_cov)
    whitener = (basis / np.sqrt(eigenvalues)) @ basis.T
    restore = (basis * np.sqrt(eigenvalues)) @ basis.T
    task_effect = (means - dataset_avg[group_ds]) @ whitener
    noise = np.mean(1 / group_n - 1 / ds_n[group_ds])
    task_cov = task_effect.T @ task_effect / len(groups) - noise * np.eye(quality.shape[1])
    variance, axes = np.linalg.eigh(task_cov)
    variance = strength * np.maximum(variance, 0)
    shrink = variance / (variance + 1 / group_n[:, None])
    task_posterior = (task_effect @ axes * shrink) @ axes.T @ restore
    global_mean = relative.mean(axis=0)
    dataset_posterior = (ds_n[:, None] * dataset_avg + 22 * global_mean) / (ds_n[:, None] + 22)
    dataset_map = dict(zip(datasets, dataset_posterior))
    task_map = dict(zip(groups, task_posterior))
    query_score = np.stack([dataset_map.get(dataset, global_mean) + task_map.get(group, 0)
                            for dataset, group in zip(query.dataset, query.group)])
    query_score += quality.mean()
    return query_score, relative - means[group_idx]
