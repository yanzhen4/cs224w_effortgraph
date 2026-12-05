"""Check prefix collisions and test a suffix-aware query graph inside training."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

import sol_experiment as exp
from sol_views import REVISION, encode, load_questions


FILE = exp.ROOT / 'runs/router/sol_3h_20261205/query_segments.npz'


def extract(ids, path):
    cache = exp.ROOT.parent / '.cache/huggingface'
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(4)
    model_id = 'sentence-transformers/all-MiniLM-L6-v2'
    config = {'revision': REVISION, 'cache_dir': str(cache / 'hub'), 'local_files_only': True}
    tokenizer = AutoTokenizer.from_pretrained(model_id, **config)
    model = AutoModel.from_pretrained(model_id, **config).eval()
    questions = [body for body, _ in load_questions(ids)]
    arrays = {name: encode(questions, model, tokenizer, 'cpu', torch, segment=name) for name in ('head', 'tail')}
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp.npz')
    np.savez_compressed(temp, ids=ids, **arrays)
    temp.replace(path)


def scores_from_similarity(similarity, query, support, fitted, ridge):
    scale = np.maximum(support.style.std(axis=0), 0.5)
    gram = exp.structured_kernel(support, support, scale, gamma=0)
    edges = exp.structured_kernel(query, support, scale, gamma=0)
    cost = exp.kernel_regression(gram, edges, fitted[:, :, 1], ridge=1)
    if similarity is not None:
        k_train, k_query = similarity
        gram += np.exp(3 * (k_train - 1))
        edges += np.exp(3 * (k_query - 1))
    quality = exp.kernel_regression(gram, edges, fitted[:, :, 0], ridge=ridge)
    return np.stack((quality, cost), axis=-1)


def cross_validate(split, matrices):
    x, y = split.train, split.train_y
    results = {}
    for name, matrix in matrices.items():
        for ridge in (6, 24):
            metrics = []
            for seed in exp.CV_SEEDS:
                for donors, receivers in exp.stratified_folds(x.group, seed):
                    query, support = x.take(receivers), x.take(donors)
                    support_y = y.take(donors)
                    norm = support_y.normalizer()
                    geometry = None if matrix is None else (matrix[np.ix_(donors, donors)], matrix[np.ix_(receivers, donors)])
                    estimate = scores_from_similarity(geometry, query, support, support_y.normalized(norm), ridge)
                    actions = exp.choose_actions(estimate, support_y, {'margin': 0.03})
                    rewards = exp.reward_cube(y.take(receivers), norm)
                    metrics.append(exp.picked_values(rewards, actions))
            results[f'{name}_{ridge}'] = exp.metrics(np.concatenate(metrics))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract', action='store_true')
    parser.add_argument('--output', type=Path, default=exp.OUTPUT)
    parser.add_argument('--features', type=Path, default=FILE)
    args = parser.parse_args()
    manifest = json.loads(exp.MANIFEST.read_text())
    ids = manifest['train_ids'] + manifest['test_ids']
    if args.extract:
        extract(ids, args.features)
    split = exp.load_split()
    with np.load(args.features) as content:
        assert list(content['ids']) == ids
        head, tail = content['head'], content['tail']
    n = len(split.train_ids)
    h, t = head[:n] @ head[:n].T, tail[:n] @ tail[:n].T
    results = cross_validate(split, {'head': h, 'tail': t, 'head_tail': (h + t) / 2, 'ablation': None})
    original = exp.similarity(split.valid, split.train)
    near = np.flatnonzero(original.max(1) > 0.95)
    collisions = []
    for row in near:
        match = original[row].argmax()
        collisions.append({'task': str(split.valid.group[row]), 'original_cosine': float(original[row, match]),
                           'head_cosine': float(head[n + row] @ head[match]),
                           'tail_cosine': float(tail[n + row] @ tail[match])})
    exp.dumps(args.output / 'analysis_segment_graph.json', {'validation_trials': 0, 'train_cv': results,
                                                           'text_embedding_collisions': collisions})
    print(results, flush=True)


if __name__ == '__main__':
    main()
