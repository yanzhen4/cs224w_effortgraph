"""Current EffortGraph with PyG mean aggregation and checkpoint-compatible weights."""

import sys as _sys
from pathlib import Path as _Path
if __package__ in (None, ""):
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import MessagePassing
from models.reference import SimplifiedRouter


class SameModelMean(MessagePassing):
    """Average the other two effort nodes belonging to the same model.

    h has shape [batch, 9, 32]. edge_index is [source, destination].
    The batch axis remains independent because node_dim=1.
    """
    def __init__(self):
        super().__init__(aggr='mean', flow='source_to_target', node_dim=1)

    def forward(self, h, edge_index):
        return self.propagate(edge_index, x=h, size=(9, 9))

    def message(self, x_j):
        return x_j


class PyGEffortGraph(SimplifiedRouter):
    """Keep the Qwen experiment's parameter initialization; replace only aggregation."""
    def __init__(self, input_dim=2048):
        super().__init__('both', 'graph')
        # Same initialization order as strong_encoder613.make_model.
        self.query = nn.Linear(input_dim, 32)
        target, source = self.adj.nonzero(as_tuple=True)
        self.register_buffer('edge_index', torch.stack([source, target]), persistent=False)
        self.message_passing = SameModelMean()

    def forward(self, x, context=None):
        h = F.silu(self.query(x)[:, None, :] + self.identity(self.action_features))
        neighbors = self.message_passing(h, self.edge_index)
        return self.head(torch.cat([h, neighbors], dim=-1))
