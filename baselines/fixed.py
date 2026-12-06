"""Nine constant routing policies, one for each model/effort configuration."""
import numpy as np
from common.data import CONFIGS


def fixed_actions(question_count):
    """Return [questions, objectives] actions; each policy always selects one node."""
    return {f'{model} {effort}': np.full((question_count, 3), i, dtype=int)
            for i, (model, effort) in enumerate(CONFIGS)}
