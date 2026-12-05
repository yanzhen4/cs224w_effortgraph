"""Controlled head ablation: reuse the GAT sweep and replace dot-product scoring with an MLP."""
import hashlib
import json
from pathlib import Path
import sys

import graph_capacity as experiment
import torch
from torch import nn
import torch.nn.functional as F

DotGraphRouter = experiment.GraphRouter


class MLPGraphRouter(DotGraphRouter):
    def __init__(self, width):
        super().__init__(width)
        # Construct the shared GNN identically before replacing only its decoder.
        self.decoder = nn.Sequential(nn.Linear(3 * width, width), nn.ReLU(), nn.Linear(width, 1))
        del self.bias
        for module in self.decoder.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, features, graph, group_ids, targets):
        x = {k: self.project[k](v) for k, v in features.items()}
        for layer, roots in zip(self.layers, self.self_layers):
            updated = {k: roots[k](v) for k, v in x.items()}
            for relation, (source, destination) in experiment.RELATIONS.items():
                edges, attributes = graph[relation]
                updated[destination] = updated[destination] + layer[relation](
                    (x[source], x[destination]), edges, attributes)
            x = {k: F.relu(v) for k, v in updated.items()}
        q, t, c = x['query'][targets], x['task'][group_ids[targets]], x['config']
        pairs = torch.cat((q[:, None].expand(-1, len(c), -1), t[:, None].expand(-1, len(c), -1),
                           c[None].expand(len(q), -1, -1)), dim=-1)
        return self.decoder(pairs).squeeze(-1)


def main():
    if not any(a == '--widths' or a.startswith('--widths=') for a in sys.argv):
        sys.argv.extend(['--widths', '64'])
    if not any(a == '--output' or a.startswith('--output=') for a in sys.argv):
        sys.argv.extend(['--output', 'graph_mlp_head_seed0'])
    output = next((a.split('=', 1)[1] for a in sys.argv if a.startswith('--output=')), None)
    if output is None:
        output = sys.argv[sys.argv.index('--output') + 1]
    out = experiment.data.RUNS / 'router' / output
    out.mkdir(parents=True, exist_ok=True)
    meta = {'head': 'concat(query, task, config) -> Linear(3d,d) -> ReLU -> Linear(d,1)',
            'shared_gnn_initialization': 'identical to the dot-product model at the same seed',
            'wrapper_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'base_sha256': hashlib.sha256(Path(experiment.__file__).read_bytes()).hexdigest(),
            'changes': 'scoring head only; same graph, features, split, optimizer, epochs and seed'}
    meta_path = out / 'head_variant.json'
    if meta_path.exists():
        assert json.loads(meta_path.read_text()) == meta
    else:
        experiment.write_json(meta_path, meta)
    experiment.GraphRouter = MLPGraphRouter
    experiment.main()


if __name__ == '__main__':
    main()
