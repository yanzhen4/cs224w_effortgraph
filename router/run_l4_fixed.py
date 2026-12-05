"""Frozen / Two-Stage / Joint on the shared 380/100 split, with resumable CUDA training."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT.parent / '.cache'
os.environ.setdefault('HF_HOME', str(CACHE / 'huggingface'))
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoTokenizer
import data
import embed
import mlp
from finetune_full import FullRouter

SPLIT = ROOT / 'data/sampled_v4_balance/fixed_380_100'


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def save(path, value):
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', default='l4_fixed_380_100_seed0')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--frozen-epochs', type=int, default=1000)
    ap.add_argument('--settings', nargs='+', choices=list(mlp.SETTING_NAMES.values()), default=list(mlp.SETTING_NAMES.values()))
    args = ap.parse_args()
    assert torch.cuda.is_available(), 'CUDA GPU required'
    torch.set_num_threads(2)
    device = torch.device('cuda')
    out = data.RUNS / 'router' / args.output
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / 'runner.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = json.loads((SPLIT / 'manifest.json').read_text())
    table = data.load()
    index = {q: i for i, q in enumerate(table.ids)}
    train = np.array([index[q] for q in manifest['train_ids']])
    test = np.array([index[q] for q in manifest['test_ids']])
    assert len(train) == 380 and len(test) == 100 and not set(train) & set(test)
    rows = [json.loads(line) for line in data.DEFAULT_SET.read_text().splitlines()]
    groups = sorted(set(table.group))
    group_ids = [groups.index(g) for g in table.group]
    tokenizer = AutoTokenizer.from_pretrained(embed.MODEL, local_files_only=True)
    query_tokens = tokenizer([embed.query_text(q) for q in rows], truncation=True, max_length=256)
    task_tokens = tokenizer([embed.task_text(g) for g in groups], truncation=True, max_length=256)
    xq, xt = [x.to(device) for x in mlp.features(table)]

    def batch(indices):
        tasks = sorted({group_ids[i] for i in indices})
        q = tokenizer.pad([{k: v[i] for k, v in query_tokens.items()} for i in indices], return_tensors='pt').to(device)
        t = tokenizer.pad([{k: v[i] for k, v in task_tokens.items()} for i in tasks], return_tensors='pt').to(device)
        ti = torch.tensor([tasks.index(group_ids[i]) for i in indices], device=device)
        return q, t, ti

    run_config = {**vars(args), 'device': torch.cuda.get_device_name(), 'split': str(SPLIT.relative_to(ROOT)),
                  'split_sha256': hashlib.sha256((SPLIT / 'manifest.json').read_bytes()).hexdigest(),
                  'torch': torch.__version__, 'transformers': transformers.__version__, 'numpy': np.__version__,
                  'effective_batch': 32, 'microbatch': 8, 'max_length': 256, 'precision': 'float32',
                  'full_optimizer': 'AdamW', 'encoder_lr': 2e-5, 'head_lr': 1e-4, 'weight_decay': .01,
                  'frozen_optimizer': 'Adam', 'frozen_lr': .001,
                  'selection': 'final epoch, no test-based checkpoint selection',
                  'code_sha256': {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in
                                  ('router/run_l4_fixed.py', 'router/mlp.py', 'router/finetune_full.py')}}
    if (out / 'config.json').exists():
        assert json.loads((out / 'config.json').read_text()) == run_config, 'Resume configuration changed'
    else:
        write_json(out / 'config.json', run_config)
    status = {'state': 'running', 'pid': os.getpid(), 'completed': [], 'started': time.time()}
    write_json(out / 'status.json', status)
    summary = {}
    try:
        for setting in args.settings:
            labels = torch.tensor([manifest['train_gold_labels'][setting][table.ids[i]] for i in train], device=device)
            a, b = manifest['settings'][setting]
            for method in ('frozen', 'two_stage', 'joint'):
                folder = out / method / setting
                folder.mkdir(parents=True, exist_ok=True)
                status['current'] = f'{method}/{setting}'
                write_json(out / 'status.json', status)
                result_path = folder / 'result.json'
                if result_path.exists():
                    summary.setdefault(method, {})[setting] = json.loads(result_path.read_text())
                    status['completed'].append(status['current'])
                    continue
                torch.manual_seed(args.seed)
                torch.cuda.manual_seed_all(args.seed)
                generator = torch.Generator().manual_seed(args.seed)
                model = (mlp.MLPRouter(384) if method == 'frozen' else FullRouter()).to(device)
                if method == 'two_stage':
                    pretrained = torch.load(out / 'frozen' / setting / 'checkpoint.pt', map_location=device, weights_only=True)
                    assert pretrained['train_ids'] == manifest['train_ids']
                    model.router.load_state_dict(pretrained['state_dict'])
                if method != 'frozen':
                    model.eval()
                    with torch.no_grad():
                        live = model.encode(batch(train[:8].tolist())[0])
                        error = float((live - xq[train[:8]]).abs().max())
                    assert error < 1e-4, f'Embedding mismatch: {error}'
                optimizer = (torch.optim.Adam(model.parameters(), lr=.001) if method == 'frozen' else
                             torch.optim.AdamW([{'params': model.encoder.parameters(), 'lr': 2e-5},
                                                {'params': model.router.parameters(), 'lr': 1e-4}], weight_decay=.01))
                epochs = args.frozen_epochs if method == 'frozen' else args.epochs
                history, start_epoch = [], 0
                resume = folder / 'resume.pt'
                if resume.exists():
                    checkpoint = torch.load(resume, map_location=device, weights_only=True)
                    model.load_state_dict(checkpoint['model'])
                    optimizer.load_state_dict(checkpoint['optimizer'])
                    generator.set_state(checkpoint['generator'].cpu())
                    torch.set_rng_state(checkpoint['cpu_rng'].cpu())
                    torch.cuda.set_rng_state(checkpoint['cuda_rng'].cpu())
                    history, start_epoch = checkpoint['history'], checkpoint['epoch']
                print(f'{method}/{setting}: {sum(p.numel() for p in model.parameters()):,} parameters, starting epoch {start_epoch}', flush=True)
                for epoch in range(start_epoch, epochs):
                    model.train()
                    torch.cuda.synchronize()
                    began = time.perf_counter()
                    perm = torch.randperm(len(train), generator=generator).numpy()
                    loss_total, correct = 0., 0
                    for offset in range(0, len(train), 32):
                        positions = perm[offset:offset + 32]
                        optimizer.zero_grad(set_to_none=True)
                        microbatch = 32 if method == 'frozen' else 8
                        for j in range(0, len(positions), microbatch):
                            pos = positions[j:j + microbatch]
                            ii = train[pos]
                            logits = model(xq[ii], xt[ii]) if method == 'frozen' else model(*batch(ii.tolist()))
                            target = labels[pos]
                            loss = F.binary_cross_entropy_with_logits(logits, F.one_hot(target, 9).float())
                            (loss * len(pos) / len(positions)).backward()
                            loss_total += float(loss.detach()) * len(pos)
                            correct += int((logits.argmax(1) == target).sum())
                        if method != 'frozen':
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                        optimizer.step()
                    torch.cuda.synchronize()
                    history.append({'epoch': epoch + 1, 'seconds': time.perf_counter() - began,
                                    'train_loss': loss_total / len(train), 'train_label_accuracy_online': correct / len(train)})
                    save_every = 100 if method == 'frozen' else 10
                    if (epoch + 1) % save_every == 0 or epoch + 1 == epochs:
                        weights = {'state_dict': model.state_dict(), 'epoch': epoch + 1, 'train_ids': manifest['train_ids']}
                        save(folder / ('checkpoint.pt' if method == 'frozen' else f'checkpoint_epoch_{epoch+1:03d}.pt'), weights)
                        save(resume, {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'epoch': epoch + 1,
                                      'generator': generator.get_state(), 'cpu_rng': torch.get_rng_state(),
                                      'cuda_rng': torch.cuda.get_rng_state(), 'history': history})
                    write_json(folder / 'history.json', history)
                    if epoch == start_epoch or (epoch + 1) % 10 == 0:
                        print(f'{method}/{setting} epoch {epoch+1}/{epochs}: loss={history[-1]["train_loss"]:.4f}, {history[-1]["seconds"]:.2f}s', flush=True)
                model.eval()
                picks = []
                with torch.no_grad():
                    for offset in range(0, len(test), 8):
                        ii = test[offset:offset + 8]
                        logits = model(xq[ii], xt[ii]) if method == 'frozen' else model(*batch(ii.tolist()))
                        picks.extend(logits.argmax(1).tolist())
                p, c = table.P[test, picks], table.C[test, picks]
                norm = data.Normalizer(table.P[train], table.C[train])
                result = {'method': method, 'setting': setting, 'seed': args.seed, 'epochs': epochs,
                          'train_questions': 380, 'test_questions': 100, 'sample_ids': manifest['test_ids'], 'picks': picks,
                          'score': float(p.mean()), 'cost': float(c.mean()), 'reward': float(norm.reward(p, c, a, b).mean()),
                          'training_seconds': sum(h['seconds'] for h in history),
                          'pick_counts': np.bincount(picks, minlength=9).tolist()}
                write_json(result_path, result)
                summary.setdefault(method, {})[setting] = result
                status['completed'].append(status['current'])
                write_json(out / 'status.json', status)
                write_json(out / 'summary.json', summary)
                print(f'COMPLETE {method}/{setting}: reward={result["reward"]:.4f}', flush=True)
                del model, optimizer
                torch.cuda.empty_cache()
        status['state'] = 'complete'
        write_json(out / 'summary.json', summary)
        lines = ['# L4：固定 380 / 100 实验', '', 'seed=0；Frozen 1,000 epochs；Two-Stage / Joint 50 epochs；使用最终 checkpoint。', '',
                 '| Router | Quality-first | Balanced | Cost-first |', '|---|---:|---:|---:|']
        if len(args.settings) == 3:
            for method in ('frozen', 'two_stage', 'joint'):
                lines.append('| ' + method + ' | ' + ' | '.join(f'{summary[method][s]["reward"]:.4f}' for s in args.settings) + ' |')
            (out / 'README.md').write_text('\n'.join(lines) + '\n')
    except Exception as exc:
        status['state'] = 'failed'
        status['error'] = repr(exc)
        raise
    finally:
        status['updated'] = time.time()
        write_json(out / 'status.json', status)


if __name__ == '__main__':
    main()
