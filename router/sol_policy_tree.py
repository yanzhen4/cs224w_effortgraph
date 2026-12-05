"""Shallow, regularized trees that optimize fully observed routing reward."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Leaf:
    action: int

    def predict(self, features):
        return np.full(len(features), self.action, dtype=int)


@dataclass(frozen=True)
class Node:
    column: int
    threshold: float
    left: Leaf | Node
    right: Leaf | Node

    def predict(self, features):
        left = features[:, self.column] <= self.threshold
        actions = np.empty(len(features), dtype=int)
        actions[left] = self.left.predict(features[left])
        actions[~left] = self.right.predict(features[~left])
        return actions


def best_split(features, rewards, prior, min_leaf, penalty):
    total = rewards.sum(axis=0)
    base = (prior + total).max()
    choice = None
    best_gain = penalty * len(rewards)
    thresholds = np.quantile(features, (0.2, 0.35, 0.5, 0.65, 0.8), axis=0)
    for column, cuts in enumerate(thresholds.T):
        cuts = np.unique(cuts)
        left = features[:, column] <= cuts[:, None]
        size = left.sum(axis=1)
        usable = (size >= min_leaf) & (size <= len(rewards) - min_leaf)
        if not usable.any():
            continue
        lsum = left @ rewards
        rsum = total - lsum
        value = (prior + lsum).max(axis=1) + (prior + rsum).max(axis=1) - base - prior.max()
        value[~usable] = -np.inf
        best = int(value.argmax())
        if value[best] > best_gain:
            best_gain = value[best]
            choice = column, float(cuts[best]), left[best]
    return choice


def fit(features, rewards, prior, depth, min_leaf, penalty):
    action = int((rewards.sum(axis=0) + prior).argmax())
    if depth == 0 or len(rewards) < 2 * min_leaf:
        return Leaf(action)
    split = best_split(features, rewards, prior, min_leaf, penalty)
    if split is None:
        return Leaf(action)
    column, threshold, left = split
    return Node(column, threshold,
                fit(features[left], rewards[left], prior, depth - 1, min_leaf, penalty),
                fit(features[~left], rewards[~left], prior, depth - 1, min_leaf, penalty))
