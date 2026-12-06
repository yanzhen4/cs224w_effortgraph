"""Trainable MiniLM encoder plus the MLP routing head for Two-Stage."""

import sys as _sys
from pathlib import Path as _Path
if __package__ in (None, ""):
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from transformers import AutoModel
from common import embed as embed
from baselines import mlp as mlp
class FullRouter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(embed.MODEL, revision=embed.REVISION, local_files_only=True,
                                                add_pooling_layer=False, attn_implementation='sdpa')
        self.router = mlp.MLPRouter(384)

    def encode(self, batch):
        states = self.encoder(**batch).last_hidden_state
        mask = batch['attention_mask'].unsqueeze(-1).to(states.dtype)
        return F.normalize((states * mask).sum(1) / mask.sum(1).clamp(min=1e-9), p=2, dim=1)

    def forward(self, queries, tasks, task_index):
        return self.router(self.encode(queries), self.encode(tasks)[task_index])
