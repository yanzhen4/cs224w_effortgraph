"""Replay published checkpoints or retrain all learned methods, then score the main table."""

import sys as _sys
from pathlib import Path as _Path
if __package__ in (None, ""):
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import ssl
import shutil
import certifi
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('HF_HOME', str(ROOT.parent / '.cache/huggingface'))
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from common import data as data
from common import embed as embed
from baselines.fixed import fixed_actions
from baselines.mlp import MLPRouter
from baselines.mlp_encoder import FullRouter
from common.dataset import load_expanded, expanded_rows
from models.effortgraph import PyGEffortGraph
from common.training import route

SETTINGS = ('quality', 'balanced', 'cost')


def fetch_checkpoints(folder, config):
    folder.mkdir(parents=True, exist_ok=True)
    for name, digest in config['assets'].items():
        archive = folder / name
        if not archive.exists():
            print('Downloading', name, flush=True)
            temporary = archive.with_suffix('.part')
            context = ssl.create_default_context(cafile=certifi.where())
            with urllib.request.urlopen(config['release_url'] + name, context=context, timeout=120) as response:
                with temporary.open('wb') as destination:
                    shutil.copyfileobj(response, destination)
            temporary.replace(archive)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Invalid download: {archive}; remove this file and rerun')
        destination = folder / ('effortgraph' if name.startswith('effortgraph') else 'mlp')
        with zipfile.ZipFile(archive) as z:
            for member in z.namelist():
                target = (destination / member).resolve()
                if not target.is_relative_to(destination.resolve()):
                    raise ValueError('Invalid archive path')
            z.extractall(destination)
        manifest = json.loads((destination / 'manifest.json').read_text())
        for name, metadata in manifest.items():
            assert hashlib.sha256((destination / name).read_bytes()).hexdigest() == metadata['sha256']
    return folder / 'effortgraph/effortgraph.pt', folder / 'mlp'


def infer(graph_path, mlp_dir, device, trained=False):
    """All actions are computed from model forward passes, never stored predictions."""
    manifest = json.loads((ROOT / 'data/expanded613_split2_v1/manifest.json').read_text())
    ids = manifest['train_ids'] + manifest['test_ids']
    qwen = np.load(ROOT / 'runs/router/strong_encoder613_qwen_v1/embeddings.npz')
    mini = np.load(ROOT / 'data/expanded613_split2_v1/embeddings.npz')
    assert list(qwen['ids']) == list(mini['ids']) == ids
    graph = PyGEffortGraph().eval()
    graph.load_state_dict(torch.load(graph_path, map_location='cpu', weights_only=True))
    with torch.inference_mode():
        predictions = graph(torch.tensor(qwen['x'][613:])).numpy()
    actions = {'EffortGraph': route(predictions)}
    xq = torch.tensor(mini['x'][613:, :384])
    xt = torch.tensor(mini['x'][613:, 384:])
    frozen_actions, two_stage_actions = [], []
    rows = expanded_rows()[613:]
    assert [r['sample_id'] for r in rows] == manifest['test_ids']
    tokenizer = AutoTokenizer.from_pretrained(embed.MODEL, revision=embed.REVISION, local_files_only=True)
    questions = [embed.query_text(r) for r in rows]
    tasks = [embed.task_text(r['task_group']) for r in rows]
    for setting in SETTINGS:
        folder = mlp_dir / ('fold_2' if trained else '') / setting
        head = MLPRouter(384).eval()
        state = torch.load(folder / 'frozen.pt', map_location='cpu', weights_only=True)
        assert state['train_ids'] == manifest['train_ids']
        head.load_state_dict(state['state_dict'])
        with torch.inference_mode():
            frozen_actions.append(head(xq, xt).argmax(1).numpy())
        model = FullRouter().eval().to(device)
        checkpoint = folder / ('checkpoint.pt' if trained else 'two_stage.pt')
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        assert state['train_ids'] == manifest['train_ids']
        model.load_state_dict(state['state_dict'])
        selected = []
        with torch.inference_mode():
            for start in range(0, len(rows), 8):
                q = tokenizer(questions[start:start+8], padding=True, truncation=True,
                              max_length=256, return_tensors='pt').to(device)
                t = tokenizer(tasks[start:start+8], padding=True, truncation=True,
                              max_length=256, return_tensors='pt').to(device)
                n = q['input_ids'].shape[0]
                selected.extend(model(q, t, torch.arange(n, device=device)).argmax(1).cpu().tolist())
        two_stage_actions.append(selected)
        del model, state
        print('Evaluated MLP objective:', setting, flush=True)
    actions['MLP Frozen'] = np.array(frozen_actions).T
    actions['MLP Two-Stage'] = np.array(two_stage_actions).T
    return actions, predictions


def score(actions):
    table = load_expanded()
    manifest = json.loads((ROOT / 'data/expanded613_split2_v1/manifest.json').read_text())
    assert table.ids == manifest['train_ids'] + manifest['test_ids']
    assert len(set(table.ids)) == 709
    norm = data.Normalizer(table.P[:613], table.C[:613])
    ordered = fixed_actions(96)
    ordered.update({name: actions[name] for name in ('MLP Frozen', 'MLP Two-Stage', 'RouteLLM', 'EffortGraph')})
    ordered['Oracle'] = data.oracle_actions(table.P[613:], table.C[613:], norm)
    metrics = {}
    for name, picks in ordered.items():
        assert picks.shape == (96, 3) and np.all((picks >= 0) & (picks < 9))
        values = []
        for j, (alpha, beta) in enumerate(data.SETTINGS):
            rewards = norm.reward(table.P[613:], table.C[613:], alpha, beta)
            values.append(float(rewards[np.arange(96), picks[:, j]].mean()))
        metrics[name] = values + [float(np.mean(values))]
    return metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', choices=['checkpoints', 'train'], default='checkpoints')
    ap.add_argument('--device', choices=['cpu', 'cuda', 'mps', 'auto'], default='cpu')
    ap.add_argument('--output', type=Path, default=ROOT / 'runs/colab/main')
    ap.add_argument('--assets', type=Path, default=ROOT / 'checkpoints')
    args = ap.parse_args()
    args.output = args.output.resolve()
    args.assets = args.assets.resolve()
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    torch.set_num_threads(4)
    config = json.loads((ROOT / 'Colab/config.json').read_text())
    print('Preparing MiniLM tokenizer and model...', flush=True)
    snapshot_download(config['minilm_model'], revision=config['minilm_revision'],
                      allow_patterns=['*.json', '*.txt', 'model.safetensors'])
    os.environ['EFFORTGRAPH_MINILM_REVISION'] = config['minilm_revision']
    embed.REVISION = config['minilm_revision']
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == 'train':
        graph_dir, mlp_dir = args.output / 'effortgraph', args.output / 'mlp'
        if not (graph_dir / 'result.json').exists():
            subprocess.run([sys.executable, str(ROOT / 'main_experiments/train_effortgraph.py'),
                            '--output', str(graph_dir)], cwd=ROOT, check=True)
        subprocess.run([sys.executable, str(ROOT / 'baselines/train_mlp.py'),
                        '--device', device, '--output', str(mlp_dir)], cwd=ROOT, check=True)
        graph_path = graph_dir / 'checkpoint.pt'
    else:
        graph_path, mlp_dir = fetch_checkpoints(args.assets, config)
    # CPU inference provides a consistent default for checking the published table.
    actions, predictions = infer(graph_path, mlp_dir, 'cpu', trained=args.mode == 'train')
    # The small MF adaptation is retrained on CPU in both modes.
    mf_dir = args.output / 'routellm_mf'
    subprocess.run([sys.executable, str(ROOT / 'baselines/routellm.py'),
                    '--output', str(mf_dir)], cwd=ROOT, check=True)
    mf_result = json.loads((mf_dir / 'result.json').read_text())
    manifest = json.loads((ROOT / 'data/expanded613_split2_v1/manifest.json').read_text())
    assert mf_result['test_ids'] == manifest['test_ids']
    actions['RouteLLM'] = np.array(mf_result['picks'])
    metrics = score(actions)
    reference = json.loads((ROOT / 'Report/data/results.json').read_text())['main']
    difference = {name: (np.array(value) - reference[name]).tolist() for name, value in metrics.items()}
    maximum = max(abs(x) for row in difference.values() for x in row)
    result = dict(mode=args.mode, train_questions=613, test_questions=96, metrics=metrics,
                  difference_from_report=difference, max_absolute_difference=maximum,
                  actions={k:v.tolist() for k,v in actions.items()}, predictions=predictions.tolist(),
                  torch_version=torch.__version__, training_device=device, inference_device='cpu')
    (args.output / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    headers = ['Method', 'Quality', 'Balanced', 'Cost priority', 'Composite']
    with (args.output / 'main_table.csv').open('w', newline='') as f:
        writer = csv.writer(f); writer.writerow(headers)
        writer.writerows([[k, *v] for k,v in metrics.items()])
    lines = ['| ' + ' | '.join(headers) + ' |', '|---|---:|---:|---:|---:|']
    lines += ['| ' + name + ' | ' + ' | '.join(f'{100*x:.1f}%' for x in v) + ' |' for name,v in metrics.items()]
    lines += ['', 'Oracle selects the highest measured reward per test question and objective; it is a hindsight upper bound over the nine configurations.']
    (args.output / 'main_table.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)
    print(f'Largest absolute difference from report: {maximum:.8f}', flush=True)
    if args.mode == 'checkpoints' and maximum > 1e-7:
        raise RuntimeError('Checkpoint replay differs from the report. Computed results and differences were saved for inspection.')
    print('Saved results to', args.output, flush=True)


if __name__ == '__main__':
    main()
