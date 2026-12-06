"""RouteLLM adaptation: quality preferences, fixed strong/weak endpoints.

Architecture follows lm-sys/RouteLLM's matrix_factorization/model.py.
Uses local frozen Qwen question embeddings and benchmark-derived preferences.
"""

import sys as _sys
from pathlib import Path as _Path
if __package__ in (None, ""):
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from common.data import CONFIGS, SETTINGS, Normalizer, ROOT
from common.dataset import load_expanded


class MFRouter(nn.Module):
    def __init__(self, text_dim, dim=128):
        super().__init__()
        self.models = nn.Embedding(9, dim)
        self.project = nn.Linear(text_dim, dim, bias=False)
        self.classifier = nn.Linear(dim, 1, bias=False)

    def forward(self, x):
        m = F.normalize(self.models.weight, dim=1)
        return self.classifier(self.project(x)[:, None, :] * m[None, :, :]).squeeze(-1)


def preferences(p):
    a, b = np.triu_indices(9, 1)
    # Equal benchmark scores contribute a neutral soft preference.
    labels = (np.sign(p[:, a] - p[:, b]) + 1) / 2
    return a, b, torch.tensor(labels, dtype=torch.float32)


def select_threshold(prob, rewards):
    """Exact validation sweep; ties prefer fewer strong-model calls."""
    unique = np.unique(prob)
    thresholds = np.r_[-np.inf, (unique[:-1] + unique[1:]) / 2, np.inf]
    picks = np.where(prob[None, :] >= thresholds[:, None], 8, 0)
    means = rewards[np.arange(len(prob))[None, :], picks].mean(1)
    best = np.flatnonzero(means >= means.max() - 1e-12)[-1]
    return float(thresholds[best]), float(means[best])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, default=ROOT/'runs/router/routellm_mf')
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = dict(seed=1, latent_dim=128, lr=.001, weight_decay=.01,
                  max_epochs=100, patience=15, batch_size=32,
                  validation_fraction=.2, validation_strata='dataset',
                  encoder='Qwen3-Embedding-0.6B, question-only 1024 dimensions',
                  weak=CONFIGS[0], strong=CONFIGS[8],
                  supervision='all 36 quality comparisons per question; ties target 0.5',
                  selection='validation pairwise BCE for epoch; validation reward for thresholds',
                  source='https://github.com/lm-sys/RouteLLM/blob/main/routellm/routers/matrix_factorization/model.py')
    (args.output/'config.json').write_text(json.dumps(config, indent=2)+'\n')
    torch.set_num_threads(2)
    torch.manual_seed(config['seed'])
    rng = np.random.default_rng(config['seed'])
    table = load_expanded()
    manifest = json.loads((ROOT/'data/expanded613_split2_v1/manifest.json').read_text())
    assert table.ids == manifest['train_ids'] + manifest['test_ids']
    n = len(manifest['train_ids'])
    val = []
    for dataset in sorted(set(table.dataset[:n])):
        idx = np.flatnonzero(table.dataset[:n] == dataset)
        val.extend(rng.permutation(idx)[:round(.2*len(idx))].tolist())
    val = np.array(sorted(val))
    train = np.setdiff1d(np.arange(n), val)
    assert not set(train) & set(val) and max(val) < n
    z = np.load(ROOT/'runs/router/strong_encoder613_qwen_v1/embeddings.npz')
    assert list(z['ids']) == table.ids
    x = torch.tensor(z['x'][:, :1024], dtype=torch.float32)
    a, b, target = preferences(table.P[:n])
    net = MFRouter(x.shape[1], config['latent_dim'])
    opt = torch.optim.AdamW(net.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    best_loss = float('inf')
    history = []
    for epoch in range(config['max_epochs']):
        net.train()
        for pos in np.array_split(rng.permutation(train), int(np.ceil(len(train)/config['batch_size']))):
            scores = net(x[pos])
            loss = F.binary_cross_entropy_with_logits(scores[:, a]-scores[:, b], target[pos])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            s = net(x[val])
            vloss = F.binary_cross_entropy_with_logits(s[:, a]-s[:, b], target[val]).item()
        history.append(vloss)
        if vloss < best_loss:
            best_loss, best_epoch, state = vloss, epoch, copy.deepcopy(net.state_dict())
        if epoch-best_epoch >= config['patience']:
            break
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        s = net(x[val])
        vp = torch.sigmoid(s[:, 8]-s[:, 0]).numpy()
    # Calibration sees validation labels only. The published metric's normalizer
    # remains fitted on the full 613-question training pool, as for other methods.
    calibration_norm = Normalizer(table.P[train], table.C[train])
    thresholds, validation_rewards = [], []
    for alpha, beta in SETTINGS:
        t, r = select_threshold(vp, calibration_norm.reward(table.P[val], table.C[val], alpha, beta))
        thresholds.append(t)
        validation_rewards.append(r)
    def serial_threshold(t):
        return t if np.isfinite(t) else ('always_strong' if t < 0 else 'always_weak')
    locked = dict(fit_ids=[table.ids[i] for i in train], validation_ids=[table.ids[i] for i in val],
                  best_epoch=best_epoch+1, thresholds=list(map(serial_threshold, thresholds)),
                  validation_rewards=validation_rewards, validation_bce=history)
    (args.output/'selection.json').write_text(json.dumps(locked, indent=2)+'\n')
    torch.save(dict(state_dict=state, config=config, selection=locked), args.output/'model.pt')
    # Test evaluation starts only after all choices and the checkpoint are saved.
    with torch.no_grad():
        s = net(x[n:])
        tp = torch.sigmoid(s[:, 8]-s[:, 0]).numpy()
    picks = np.stack([np.where(tp >= t, 8, 0) for t in thresholds], axis=1)
    norm = Normalizer(table.P[:n], table.C[:n])
    metrics = [float(norm.reward(table.P[n:], table.C[n:], *ab)[np.arange(len(tp)), picks[:, j]].mean())
               for j, ab in enumerate(SETTINGS)]
    result = dict(method='RouteLLM', metrics=metrics+[float(np.mean(metrics))],
                  test_ids=table.ids[n:], picks=picks.tolist(), strong_probability=tp.tolist(),
                  strong_counts=(picks == 8).sum(0).tolist(), fit_count=len(train), validation_count=len(val))
    (args.output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('test_ids','picks','strong_probability')}, indent=2))


if __name__ == '__main__':
    main()
