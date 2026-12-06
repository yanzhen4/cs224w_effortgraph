"""Nine-action routing table and train-only reward normalization."""

import sys as _sys
from pathlib import Path as _Path
if __package__ in (None, ""):
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

from dataclasses import dataclass
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
MODELS=('gpt-5-nano','gpt-5-mini','gpt-5')
EFFORTS=('low','medium','high')
CONFIGS=[(m,e) for m in MODELS for e in EFFORTS]
SETTINGS=[(1.,0.),(.5,.5),(.2,.8)]
@dataclass
class Table:
    ids: list          # sample_id per question, in data-set order
    dataset: np.ndarray
    group: np.ndarray  # task group, e.g. 'mmlu_pro/law'
    fold: np.ndarray
    P: np.ndarray      # (questions, configs) benchmark score
    C: np.ndarray      # (questions, configs) cost in USD


class Normalizer:
    """Min-max of p and of log c over the training questions' responses."""

    def __init__(self, P, C):
        self.p = P.min(), P.max()
        self.c = np.log(C).min(), np.log(C).max()

    def reward(self, P, C, alpha, beta):
        p = (P - self.p[0]) / (self.p[1] - self.p[0])
        c = (np.log(C) - self.c[0]) / (self.c[1] - self.c[0])
        return alpha * p - beta * c


def best(R, C):
    """Per row, the highest-reward configuration; ties go to the cheaper response, then the earlier configuration."""
    k = np.arange(R.shape[1])
    return np.array([np.lexsort((k, c, -r))[0] for r, c in zip(R, C)])


def oracle_actions(P, C, normalizer):
    """Hindsight upper bound: maximize measured reward per question/objective."""
    return np.column_stack([best(normalizer.reward(P, C, *weights), C)
                            for weights in SETTINGS])
