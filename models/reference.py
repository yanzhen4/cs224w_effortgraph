"""Dense reference for the final model and its direct-self control.

Initialization order and state-dict keys match the saved experiments.
"""

import sys as _sys
from pathlib import Path as _Path
if __package__ in (None, ""):
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import torch
from torch import nn
from torch.nn import functional as F


class SimplifiedRouter(nn.Module):
    def __init__(self, variant, mode):
        super().__init__()
        assert (variant, mode) in [('both', 'graph'), ('linear_head', 'self')]
        self.variant, self.mode = variant, mode
        self.query = nn.Linear(768, 32)
        self.identity = nn.Linear(15, 32)
        v = torch.arange(9)
        self.register_buffer('action_features', torch.cat([
            F.one_hot(v, 9), F.one_hot(v // 3, 3), F.one_hot(v % 3, 3)], dim=1).float())
        same_model = (v[:, None] // 3 == v[None, :] // 3) & (v[:, None] != v[None, :])
        self.register_buffer('adj', same_model.float() / 2)
        self.head = nn.Linear(64 if mode == 'graph' else 32, 2)

    def support_context(self, x, y):
        return None

    def forward(self, x, context=None):
        h = F.silu(self.query(x)[:, None, :] + self.identity(self.action_features))
        if self.mode == 'self':
            return self.head(h)
        return self.head(torch.cat([h, self.adj @ h], dim=-1))
