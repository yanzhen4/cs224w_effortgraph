"""GraphRouter-inspired width sweep with training-only graphs and validation selection."""
import argparse
import collections
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('HF_HOME', str(ROOT.parent / '.cache/huggingface'))
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import torch_geometric
from torch_geometric.nn import GATConv
from transformers import AutoTokenizer
import data
import embed
from finetune_full import FullRouter
from run_l4_fixed import write_json, save

SETTINGS = {'quality': (1., 0.), 'balanced': (.5, .5), 'cost': (.2, .8)}
RELATIONS = {'tq': ('task', 'query'), 'qt': ('query', 'task'),
             'qc': ('query', 'config'), 'cq': ('config', 'query')}


class GraphRouter(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.project = nn.ModuleDict({k: nn.Linear(384, width) for k in ('query', 'task', 'config')})
        self.layers = nn.ModuleList([nn.ModuleDict({k: GATConv((width, width), width,
            heads=1, add_self_loops=False, edge_dim=2 if k in ('qc', 'cq') else 1)
            for k in RELATIONS}) for _ in range(2)])
        self.self_layers = nn.ModuleList([nn.ModuleDict({k: nn.Linear(width, width)
            for k in self.project}) for _ in range(2)])
        self.decoder = nn.Sequential(nn.Linear(2 * width, width), nn.ReLU(), nn.Linear(width, width))
        self.bias = nn.Parameter(torch.zeros(()))
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, features, graph, group_ids, targets):
        x = {k: self.project[k](v) for k, v in features.items()}
        for layer, roots in zip(self.layers, self.self_layers):
            updated = {k: roots[k](v) for k, v in x.items()}
            for relation, (source, destination) in RELATIONS.items():
                edges, attributes = graph[relation]
                updated[destination] = updated[destination] + layer[relation](
                    (x[source], x[destination]), edges, attributes)
            x = {k: F.relu(v) for k, v in updated.items()}
        query_task = self.decoder(torch.cat((x['query'][targets], x['task'][group_ids[targets]]), dim=1))
        return query_task @ x['config'].T / x['config'].shape[1] + self.bias


def graph_edges(group_ids, support, history):
    """Only support queries send messages to tasks/configs; all queries receive task context."""
    device = group_ids.device
    query = torch.arange(len(group_ids), device=device)
    tq = torch.stack((group_ids, query))
    qt = torch.stack((support, group_ids[support]))
    qc = torch.stack((support.repeat_interleave(9), torch.arange(9, device=device).repeat(len(support))))
    attrs = history[support].reshape(-1, 2)
    return {'tq': (tq, torch.ones(len(query), 1, device=device)),
            'qt': (qt, torch.ones(len(support), 1, device=device)),
            'qc': (qc, attrs), 'cq': (qc.flip(0), attrs)}


def allocation(sizes, n):
    desired = {k: n * v / sum(sizes.values()) for k, v in sizes.items()}
    counts = {k: math.floor(v) for k, v in desired.items()}
    for k in sorted(sizes, key=lambda k: (-(desired[k] - counts[k]), str(k)))[:n - sum(counts.values())]:
        counts[k] += 1
    return counts


def make_validation(table, outer_train):
    by_group = collections.defaultdict(list)
    for i in outer_train:
        by_group[table.group[i]].append(i)
    counts = allocation({g: len(v) for g, v in by_group.items()}, 76)
    valid = set()
    for group, ids in sorted(by_group.items()):
        valid.update(random.Random(f'224/graph/validation/{group}').sample(sorted(ids), counts[group]))
    return np.array([i for i in outer_train if i not in valid]), np.array([i for i in outer_train if i in valid])


def description_features(table, device, out):
    cached = np.load(ROOT / 'data/embeddings/all-MiniLM-L6-v2.npz')
    assert list(cached['ids']) == table.ids
    groups = sorted(set(table.group))
    descriptions = {
        'coding': 'Write or complete programs that satisfy a specification and pass executable test cases.',
        'data_analysis': 'Analyze structured data, infer column types, join tables, and transform table formats.',
        'instruction_following': 'Follow explicit instructions and constraints when rewriting, summarizing, or continuing text.',
        'math': 'Solve mathematical problems using arithmetic, algebra, geometry, and logical reasoning.',
        'reasoning': 'Solve deductive, spatial, and constraint-based reasoning problems.',
        'Biology': 'Answer scientific questions about biological systems, organisms, cells, and biological processes.',
        'Chemistry': 'Answer scientific questions about chemical structures, reactions, and physical chemistry.',
        'Clinical Medicine': 'Answer academic clinical medicine questions using biomedical knowledge.',
        'Mathematics': 'Solve advanced mathematics questions using definitions, theorems, and calculations.',
        'Physics': 'Solve physics questions using physical principles and mathematical calculations.',
        'health': 'Answer academic health and medicine multiple-choice questions.',
        'history': 'Answer historical knowledge and interpretation multiple-choice questions.',
        'law': 'Answer legal knowledge and reasoning multiple-choice questions.',
        'physics': 'Solve physics multiple-choice questions using physical principles and calculations.'}
    task_text = [embed.task_text(g) + '. ' + descriptions[g.split('/', 1)[1]] for g in groups]
    config_text = []
    for model, effort in data.CONFIGS:
        price = data.MODELS[model]['price']
        config_text.append(f'Model: {model}, version 2025-08-07. Reasoning effort: {effort}. '
                           f'Input price: {price[0]} USD per million tokens; cached input: {price[1]}; output: {price[2]}. '
                           f'This configuration uses the {effort} reasoning-effort setting.')
    write_json(out / 'descriptions.json', {'groups': groups, 'task_descriptions': task_text,
                                          'configs': data.CONFIGS, 'config_descriptions': config_text,
                                          'source': 'hand-written task descriptions and existing baseline model metadata'})
    tokenizer = AutoTokenizer.from_pretrained(embed.MODEL, local_files_only=True)
    encoder = FullRouter().encoder.to(device).eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        tokens = tokenizer(task_text + config_text, padding=True, truncation=True, max_length=256, return_tensors='pt').to(device)
        states = encoder(**tokens).last_hidden_state
        mask = tokens['attention_mask'].unsqueeze(-1).to(states.dtype)
        embeddings = F.normalize((states * mask).sum(1) / mask.sum(1), dim=1)
    result = {'query': torch.from_numpy(cached['query']).to(device),
              'task': embeddings[:len(groups)].detach(), 'config': embeddings[len(groups):].detach()}
    np.savez(out / 'description_embeddings.npz', task=result['task'].cpu().numpy(), config=result['config'].cpu().numpy())
    del encoder
    return result, torch.tensor([groups.index(g) for g in table.group], device=device)


def run_job(width, setting, train, evaluation, table, all_features, all_groups, args, folder):
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = all_groups.device
    model = GraphRouter(width).to(device)
    a, b = SETTINGS[setting]
    norm = data.Normalizer(table.P[train], table.C[train])
    reward = norm.reward(table.P[train], table.C[train], a, b)
    labels = torch.tensor(data.best(reward, table.C[train]), device=device)
    history_features = torch.tensor(np.stack(((table.P[train] - norm.p[0]) / (norm.p[1] - norm.p[0]),
                    (np.log(table.C[train]) - norm.c[0]) / (norm.c[1] - norm.c[0])), axis=-1), dtype=torch.float32, device=device)
    groups = all_groups[train]
    features = {**all_features, 'query': all_features['query'][train]}
    train_ids, eval_ids = [table.ids[i] for i in train], [table.ids[i] for i in evaluation]
    config = {'width': width, 'layers': 2, 'heads': 1, 'setting': setting, 'seed': args.seed,
              'epochs': args.epochs, 'batch': 32, 'lr': .001, 'optimizer': 'Adam',
              'schedule': 'linear decay to zero', 'parameters': sum(p.numel() for p in model.parameters()),
              'train_ids': train_ids, 'evaluation_ids': eval_ids, 'normalizer': {'score': list(norm.p), 'log_cost': list(norm.c)}}
    if (folder / 'config.json').exists():
        assert json.loads((folder / 'config.json').read_text()) == config
    else:
        write_json(folder / 'config.json', config)
    if (folder / 'result.json').exists():
        return json.loads((folder / 'result.json').read_text())
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: max(0., 1. - epoch / args.epochs))
    generator = torch.Generator().manual_seed(args.seed)
    resume = folder / 'resume.pt'
    records, start = [], 0
    if resume.exists():
        ckpt = torch.load(resume, weights_only=True, map_location=device)
        model.load_state_dict(ckpt['model']); optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler']); generator.set_state(ckpt['generator'].cpu())
        records, start = ckpt['history'], ckpt['epoch']
    # Verify that held-out response attributes cannot affect predictions.
    model.eval()
    targets = torch.arange(min(32, len(train)), device=device)
    support = torch.arange(len(targets), len(train), device=device)
    graph = graph_edges(groups, support, history_features)
    poisoned = history_features.clone(); poisoned[targets] = 1e4
    poisoned_graph = graph_edges(groups, support, poisoned)
    for relation in graph:
        for original_tensor, changed_tensor in zip(graph[relation], poisoned_graph[relation]):
            assert torch.equal(original_tensor, changed_tensor)
    with torch.no_grad():
        original = model(features, graph, groups, targets)
        changed = model(features, poisoned_graph, groups, targets)
    # CUDA scatter reductions can differ in their last floating-point bits.
    torch.testing.assert_close(original, changed, rtol=1e-4, atol=1e-6)
    assert not torch.isin(graph['qc'][0][0], targets).any()
    assert not torch.isin(graph['qt'][0][0], targets).any()
    print(f'START {folder.name} width={width} {setting}: {config["parameters"]:,} parameters; {len(train)} train / {len(evaluation)} eval', flush=True)
    for epoch in range(start, args.epochs):
        model.train()
        torch.cuda.synchronize()
        began = time.perf_counter()
        perm = torch.randperm(len(train), generator=generator).to(device)
        losses, correct = 0., 0
        for offset in range(0, len(train), 32):
            targets = perm[offset:offset + 32]
            keep = torch.ones(len(train), dtype=torch.bool, device=device); keep[targets] = False
            support = keep.nonzero().flatten()
            graph = graph_edges(groups, support, history_features)
            logits = model(features, graph, groups, targets)
            loss = F.binary_cross_entropy_with_logits(logits, F.one_hot(labels[targets], 9).float())
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            losses += float(loss.detach()) * len(targets)
            correct += int((logits.argmax(1) == labels[targets]).sum())
        scheduler.step()
        torch.cuda.synchronize()
        records.append({'epoch': epoch + 1, 'seconds': time.perf_counter() - began,
                        'loss': losses / len(train), 'online_label_accuracy': correct / len(train)})
        if (epoch + 1) % 100 == 0 or epoch + 1 == args.epochs:
            save(folder / f'checkpoint_epoch_{epoch+1:04d}.pt', {'state_dict': model.state_dict(), 'config': config})
            save(resume, {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                          'scheduler': scheduler.state_dict(), 'generator': generator.get_state(),
                          'history': records, 'epoch': epoch + 1})
        if epoch == start or (epoch + 1) % 25 == 0 or epoch + 1 == args.epochs:
            write_json(folder / 'history.json', records)
            print(f'width={width} {setting} epoch={epoch+1}/{args.epochs} loss={records[-1]["loss"]:.4f} seconds={records[-1]["seconds"]:.3f}', flush=True)
    combined = np.concatenate((train, evaluation))
    eval_features = {**all_features, 'query': all_features['query'][combined]}
    eval_groups = all_groups[combined]
    graph = graph_edges(eval_groups, torch.arange(len(train), device=device), history_features)
    targets = torch.arange(len(train), len(combined), device=device)
    model.eval()
    with torch.no_grad():
        logits = model(eval_features, graph, eval_groups, targets)
        picks = logits.argmax(1).cpu().numpy()
        # Inference for a query must be independent of other evaluation queries.
        single = np.concatenate((train, evaluation[:1]))
        g_single = all_groups[single]
        single_logits = model({**all_features, 'query': all_features['query'][single]},
            graph_edges(g_single, torch.arange(len(train), device=device), history_features),
            g_single, torch.tensor([len(train)], device=device))
        torch.testing.assert_close(logits[:1], single_logits, rtol=1e-4, atol=1e-5)
    p, c = table.P[evaluation, picks], table.C[evaluation, picks]
    fixed_rewards = norm.reward(table.P[evaluation], table.C[evaluation], a, b).mean(0)
    result = {'width': width, 'setting': setting, 'parameters': config['parameters'], 'sample_ids': eval_ids,
              'picks': picks.tolist(), 'pick_counts': np.bincount(picks, minlength=9).tolist(),
              'score': float(p.mean()), 'cost': float(c.mean()), 'reward': float(norm.reward(p, c, a, b).mean()),
              'fixed_rewards': fixed_rewards.tolist(), 'training_seconds': sum(r['seconds'] for r in records),
              'checks': {'masked_attributes_invariant': True, 'evaluation_batch_invariant': True}}
    write_json(folder / 'result.json', result)
    print(f'COMPLETE width={width} {setting}: reward={result["reward"]:.6f}', flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--widths', nargs='+', type=int, default=[16, 32, 64, 128])
    ap.add_argument('--epochs', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--output', default='graph_capacity_seed0')
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    assert torch.cuda.is_available()
    torch.set_num_threads(2)
    out = data.RUNS / 'router' / args.output
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / 'runner.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    table = data.load()
    manifest_path = ROOT / 'data/sampled_v4_balance/fixed_380_100/manifest.json'
    manifest = json.loads(manifest_path.read_text())
    idx = {q: i for i, q in enumerate(table.ids)}
    train = np.array([idx[q] for q in manifest['train_ids']])
    test = np.array([idx[q] for q in manifest['test_ids']])
    inner, valid = make_validation(table, train)
    assert len(inner) == 304 and len(valid) == 76 and not set(inner) & set(valid)
    assert not set(train) & set(test)
    config = {**vars(args), 'torch': torch.__version__, 'pyg': torch_geometric.__version__,
              'gpu': torch.cuda.get_device_name(), 'text_encoder': embed.MODEL, 'text_encoder_frozen': True,
              'architecture': 'GraphRouter-inspired heterogeneous 2-layer GAT with 9 configuration nodes',
              'selection': 'mean validation reward across three settings, final epoch; tie favors smaller width',
              'inner_train_ids': [table.ids[i] for i in inner], 'validation_ids': [table.ids[i] for i in valid],
              'outer_train_ids': manifest['train_ids'], 'test_ids': manifest['test_ids'],
              'split_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
              'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if (out / 'config.json').exists():
        assert json.loads((out / 'config.json').read_text()) == config
    else:
        write_json(out / 'config.json', config)
    features, group_ids = description_features(table, torch.device('cuda'), out)
    status = {'state': 'running', 'pid': os.getpid(), 'started': time.time(), 'completed': []}
    summary = {'validation': {}}
    try:
        for width in args.widths:
            values = {}
            for setting in SETTINGS:
                status['current'] = f'validation/width_{width}/{setting}'; write_json(out / 'status.json', status)
                values[setting] = run_job(width, setting, inner, valid, table, features, group_ids, args,
                                         out / 'validation' / f'width_{width}' / setting)
                status['completed'].append(status['current'])
            summary['validation'][str(width)] = {'results': values,
                         'composite': sum(v['reward'] for v in values.values()) / 3,
                         'parameters': values['quality']['parameters']}
            write_json(out / 'summary.json', summary)
        selected = max(args.widths, key=lambda w: (summary['validation'][str(w)]['composite'], -w))
        summary['selected_width'] = selected
        write_json(out / 'summary.json', summary)
        if not args.smoke:
            summary['test'] = {}
            for setting in SETTINGS:
                status['current'] = f'refit/width_{selected}/{setting}'; write_json(out / 'status.json', status)
                summary['test'][setting] = run_job(selected, setting, train, test, table, features, group_ids, args,
                                                  out / 'refit' / f'width_{selected}' / setting)
                status['completed'].append(status['current'])
            summary['test_composite'] = sum(v['reward'] for v in summary['test'].values()) / 3
        status['state'] = 'complete'
        write_json(out / 'summary.json', summary)
    except Exception as exc:
        status['state'] = 'failed'; status['error'] = repr(exc)
        raise
    finally:
        status['updated'] = time.time(); write_json(out / 'status.json', status)


if __name__ == '__main__':
    main()
