"""Trainable MiniLM encoder plus the MLP routing head for Two-Stage."""
import torch
import torch.nn.functional as F
from transformers import AutoModel
import embed,mlp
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
