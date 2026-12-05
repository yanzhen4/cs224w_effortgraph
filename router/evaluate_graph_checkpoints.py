"""Evaluate saved 100-epoch checkpoints on the fixed 100-question validation set."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path

import graph_capacity as experiment
from graph_mlp_head import MLPGraphRouter
import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='graph_mlp_full380_seed0')
    args = ap.parse_args()
    torch.set_num_threads(1)
    device = torch.device('cuda')
    root = experiment.data.RUNS / 'router' / args.run
    config = json.loads((root / 'config.json').read_text())
    table = experiment.data.load()
    index = {q: i for i, q in enumerate(table.ids)}
    train = np.array([index[q] for q in config['train_ids']])
    valid = np.array([index[q] for q in config['validation_ids']])
    assert len(train) == 380 and len(valid) == 100 and not set(train) & set(valid)
    order = np.concatenate((train, valid))
    cached = np.load(experiment.ROOT / 'data/embeddings/all-MiniLM-L6-v2.npz')
    assert list(cached['ids']) == table.ids
    descriptions = json.loads((root / 'descriptions.json').read_text())
    embeddings = np.load(root / 'description_embeddings.npz')
    features = {'query': torch.from_numpy(cached['query'][order]).to(device),
                'task': torch.from_numpy(embeddings['task']).to(device),
                'config': torch.from_numpy(embeddings['config']).to(device)}
    groups = torch.tensor([descriptions['groups'].index(table.group[i]) for i in order], device=device)
    norm = experiment.data.Normalizer(table.P[train], table.C[train])
    history = torch.tensor(np.stack(((table.P[train] - norm.p[0]) / (norm.p[1] - norm.p[0]),
                          (np.log(table.C[train]) - norm.c[0]) / (norm.c[1] - norm.c[0])), axis=-1),
                          dtype=torch.float32, device=device)
    graph = experiment.graph_edges(groups, torch.arange(len(train), device=device), history)
    targets = torch.arange(len(train), len(order), device=device)
    snapshots = sorted(root.glob('width_*/*/checkpoint_epoch_*.pt'))
    output = {'snapshot_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'run': args.run, 'train_questions': len(train), 'validation_questions': len(valid),
              'evaluation_role': config['evaluation_role'], 'checkpoint_count': len(snapshots),
              'records': [], 'best_per_setting': {}, 'composite_curves': {}, 'fixed': {}}
    for path in snapshots:
        width = int(path.parent.parent.name.split('_')[1])
        setting = path.parent.name
        epoch = int(path.stem.split('_')[-1])
        # Our own checkpoints include NumPy scalar normalization metadata.
        checkpoint = torch.load(path, weights_only=False, map_location=device)
        assert checkpoint['config']['train_ids'] == config['train_ids']
        assert checkpoint['config']['evaluation_ids'] == config['validation_ids']
        model = MLPGraphRouter(width).to(device).eval()
        model.load_state_dict(checkpoint['state_dict'])
        with torch.no_grad():
            picks = model(features, graph, groups, targets).argmax(1).cpu().numpy()
        a, b = experiment.SETTINGS[setting]
        p, c = table.P[valid, picks], table.C[valid, picks]
        gold = experiment.data.best(norm.reward(table.P[valid], table.C[valid], a, b), table.C[valid])
        record = {'width': width, 'setting': setting, 'epoch': epoch, 'score': float(p.mean()),
                  'cost': float(c.mean()), 'reward': float(norm.reward(p, c, a, b).mean()),
                  'label_accuracy': float((picks == gold).mean()), 'picks': picks.tolist(),
                  'checkpoint_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        final_path = path.parent / 'result.json'
        if epoch == config['epochs'] and final_path.exists():
            final = json.loads(final_path.read_text())
            assert picks.tolist() == final['picks'], f'Final prediction mismatch: {path}'
        output['records'].append(record)
        del model, checkpoint
    for width in config['widths']:
        by_setting = {s: {r['epoch']: r for r in output['records'] if r['width'] == width and r['setting'] == s}
                      for s in experiment.SETTINGS}
        output['best_per_setting'][str(width)] = {
            s: max(v.values(), key=lambda r: (r['reward'], -r['epoch'])) for s, v in by_setting.items() if v}
        shared = set.intersection(*(set(v) for v in by_setting.values()))
        output['composite_curves'][str(width)] = [{'epoch': e,
            'composite': sum(v[e]['reward'] for v in by_setting.values()) / 3} for e in sorted(shared)]
    for k, (model, effort) in enumerate(experiment.data.CONFIGS):
        values = {s: float(norm.reward(table.P[valid, k], table.C[valid, k], a, b).mean())
                  for s, (a, b) in experiment.SETTINGS.items()}
        output['fixed'][model + ' ' + effort] = {**values, 'composite': sum(values.values()) / 3}
    experiment.write_json(root / 'checkpoint_evaluation.json', output)
    print(json.dumps({'checkpoint_count': len(snapshots),
        'best_per_setting': {w: {s: {'epoch': r['epoch'], 'reward': r['reward']} for s, r in v.items()}
                             for w, v in output['best_per_setting'].items()},
        'best_common_epoch': {w: max(v, key=lambda r: r['composite']) for w, v in output['composite_curves'].items() if v}}, indent=2))


if __name__ == '__main__':
    main()
