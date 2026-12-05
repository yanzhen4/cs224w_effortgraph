"""Shared deterministic training and evaluation, independent of historical experiments."""
import json,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
ACTIONS=[(m,e) for m in ('gpt-5-nano','gpt-5-mini','gpt-5') for e in ('low','medium','high')]
COEFF=np.array([[1.,0.],[.5,-.5],[.2,-.8]])
EPOCHS=(12,48,144)
DirectSelf=None
LOSS_FUNCTION=lambda prediction,target:(prediction-target).square().mean()
def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def inner_folds(groups):
    # The original project's task-stratified rotating-offset rule.
    rng = np.random.default_rng(224)
    groups = np.asarray(groups)
    labels = np.empty(len(groups), dtype=int)
    offset = 0
    for g in np.unique(groups):
        ix = rng.permutation(np.flatnonzero(groups == g))
        labels[ix] = (np.arange(len(ix)) + offset) % 3
        offset = (offset + len(ix)) % 3
    for k in range(3):
        yield np.flatnonzero(labels != k), np.flatnonzero(labels == k)


def bounds(y):
    lo = y.amin(dim=(0, 1))
    span = y.amax(dim=(0, 1)) - lo
    assert torch.all(span > 0)
    return lo, span


def route(prediction):
    r = prediction.astype(np.float64) @ COEFF.T
    cost = np.broadcast_to(prediction[:, :, 1, None], r.shape)
    return np.lexsort((np.broadcast_to(np.arange(9)[None, :, None], r.shape), cost, -r), axis=1)[:, 0, :]


def predict(net, sx, sy, qx):
    low, span = bounds(sy)
    with torch.inference_mode():
        ctx = net.support_context(sx, ((sy - low) / span).float())
        return net(qx, ctx).numpy().copy()


def batch_inputs(net, x, y, targets):
    keep = torch.ones(len(x), dtype=torch.bool)
    keep[targets] = False
    support = keep.nonzero().flatten()
    sy = y[support]
    low, span = bounds(sy)
    ctx = net.support_context(x[support], ((sy - low) / span).float())
    return net(x[targets], ctx), ((y[targets] - low) / span).float()


def check_mask(net, x, y):
    with torch.inference_mode():
        t = torch.arange(0, min(32, len(y)//2))
        before, _ = batch_inputs(net, x, y, t)
        poison = y.clone()
        poison[t] = torch.tensor([41., -95.], dtype=y.dtype)
        after, changed_labels = batch_inputs(net, x, poison, t)
        torch.testing.assert_close(before, after, rtol=0, atol=0)
        assert float(changed_labels.abs().max()) > 10


def fit(seed, x, y, qx, epochs):
    started_fit = time.perf_counter()
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    net = DirectSelf()
    start = {k: v.detach().clone() for k, v in net.named_parameters()}
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01)
    predictions, losses = {}, []
    for ep in range(1, max(epochs)+1):
        total = 0.
        for target in torch.randperm(len(x), generator=rng).split(32):
            z, gold = batch_inputs(net, x, y, target)
            loss = LOSS_FUNCTION(z,gold)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(target)
        losses.append(total / len(x))
        if ep in epochs:
            predictions[ep] = predict(net, x, y, qx)
    changes = {k: float((v.detach()-start[k]).norm()) for k,v in net.named_parameters()}
    assert min(changes.values()) > 0 and np.isfinite(losses).all()
    return net, predictions, dict(losses=losses, parameter_changes=changes, fit_seconds=time.perf_counter()-started_fit)


def save(path, value):
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary)
    temporary.replace(path)

write_json=write
