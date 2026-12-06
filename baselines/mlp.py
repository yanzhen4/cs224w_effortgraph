"""Frozen MLP baseline architecture."""

import sys as _sys
from pathlib import Path as _Path
if __package__ in (None, ""):
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import torch
from torch import nn
from common import data as data
HIDDEN=32
MODEL_INDEX=torch.tensor([list(data.MODELS).index(m) for m,_ in data.CONFIGS])
EFFORT_INDEX=torch.tensor([data.EFFORTS.index(e) for _,e in data.CONFIGS])
class MLPRouter(nn.Module):
    def __init__(self, d_text, hidden=HIDDEN):
        super().__init__()
        self.query = nn.Sequential(nn.Linear(d_text, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.task = nn.Sequential(nn.Linear(d_text, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.model = nn.Embedding(len(data.MODELS), hidden)
        self.effort = nn.Embedding(len(data.EFFORTS), hidden)
        self.head = nn.Sequential(nn.Linear(4 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, xq, xt):
        """(batch, d) query and task embeddings -> (batch, configs) scores."""
        b, k = xq.shape[0], len(data.CONFIGS)
        hq, ht = self.query(xq), self.task(xt)
        hm, he = self.model(MODEL_INDEX.to(xq.device)), self.effort(EFFORT_INDEX.to(xq.device))
        z = torch.cat([hq[:, None].expand(b, k, -1), ht[:, None].expand(b, k, -1),
                       hm[None].expand(b, k, -1), he[None].expand(b, k, -1)], dim=-1)
        return self.head(z).squeeze(-1)
