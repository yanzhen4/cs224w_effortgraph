"""Data expansion round 1: 1,000 new questions, two-end screening, nine-configuration completion, retests, gold labels.

Stages, in order (each one reads the previous stage's files and the scored runs):

  sample    1,000 new questions from data/combined_1800.jsonl, after removing the evaluated v2 questions (by ID and
            by content) and content duplicates inside the pool; fixes the 200-question reference test pool up front.
  select    after the screening run (gpt-5-nano low + gpt-5 high on all 1,000) is scored: the questions to complete to
            all nine configurations (the 200 test questions, the training candidates with a screening gap, ~200
            stratified controls from the other training candidates).
  retest    after the completion run is scored: per-question flags, the key configuration pair of each flag, and the
            retest jobs (each config of a key pair once more, for training candidates in the difference pool).
  finalize  after the retest run is scored: per-question flags with retest results and gold labels for the three
            reward settings, normalized on the training candidates.

    python data/expansion_1000/expand.py sample
    python data/expansion_1000/expand.py select
    python data/expansion_1000/expand.py retest
    python data/expansion_1000/expand.py finalize

Definitions (all on the benchmark score in [0, 1]):
  solved              score >= 0.5 (correct for multiple choice; at least half credit for partial-credit LiveBench tasks)
  improves            the source configuration is not solved and the target configuration is solved (wrong -> right)
  screen_gap          gpt-5-nano low wrong and gpt-5 high right in the screening run
  model_upgrade       some same-effort pair (smaller -> larger model) improves
  effort_upgrade      some same-model pair (lower -> higher effort) improves
  key pair            among the qualifying pairs, the one whose target is cheapest (by mean cost per question in
                      runs/full), then whose source is closest to the target (largest failing model / highest
                      failing effort)
  stable (retest)     the key pair's retest responses still improve

Controls were drawn when the completion run started, under the first version of the screening rule (a score gain of at
least 0.5, which differs from screen_gap only on partial-credit LiveBench tasks). The draw is kept so that every
completed result stays valid: drawn controls that meet screen_gap count as screen_gap, and the training candidates
that only the first rule selected (gpt-5-nano low at exactly 0.5, gpt-5 high 1.0) are kept as train_round1_gap.
"""
import collections
import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / 'baseline'))
from run import EFFORTS, MODELS  # noqa: E402

SEED = 224
N_NEW, N_TEST, N_CONTROL = 1000, 200, 200
DATASETS = ['livebench', 'supergpqa', 'mmlu_pro']
SIMILAR = 0.9          # char 8-gram Jaccard at or above which two question texts count as the same content
SOLVED = 0.5
ROUND1_DELTA = 0.5     # first version of the screening rule (score gain); only used to reproduce the control draw
SCREEN = [('gpt-5-nano', 'low'), ('gpt-5', 'high')]
COMPLETION_REASONS = ('test', 'train_screen_gap', 'train_control', 'train_round1_gap')
CONFIGS = [(m, e) for m in MODELS for e in EFFORTS]
SETTINGS = {'quality': [1, 0], 'balanced': [0.5, 0.5], 'cost': [0.2, 0.8]}
RUN, RETEST_RUN = 'expand1000', 'expand1000_retest'
POOL_FILE = ROOT / 'data/combined_1800.jsonl'
EVALUATED_FILE = ROOT / 'data/combined_v2_800.jsonl'
RUNS = ROOT / 'runs'


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def write_jsonl(path, rows):
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def allocate(sizes, count):
    """Largest-remainder apportionment of count over keys in proportion to sizes (ties by key)."""
    total = sum(sizes.values())
    targets = {k: count * n / total for k, n in sizes.items()}
    result = {k: math.floor(v) for k, v in targets.items()}
    for k in sorted(sizes, key=lambda k: (-(targets[k] - result[k]), str(k)))[:count - sum(result.values())]:
        result[k] += 1
    return result


# ---------------------------------------------------------------- sample

def question_text(row):
    rec = row['record']
    return rec['turns'][0] if row['dataset'] == 'livebench' else rec['question']


def family(row):
    """Content is compared within a family: the two multiple-choice benchmarks share questions; LiveBench does not."""
    return 'livebench' if row['dataset'] == 'livebench' else 'mc'


def shingles(text, k=8):
    text = re.sub(r'\s+', ' ', text.lower()).strip()
    return frozenset(text[i:i + k] for i in range(max(1, len(text) - k + 1)))


def most_similar(item, others):
    """(similarity, other) for the most similar same-family text among others with Jaccard >= SIMILAR, else None."""
    best = None
    a = item['_sh']
    for o in others:
        if o is item or o['_family'] != item['_family']:
            continue
        b = o['_sh']
        if min(len(a), len(b)) < SIMILAR * max(len(a), len(b)):
            continue  # Jaccard <= |small| / |large|
        jac = len(a & b) / len(a | b)
        if jac >= SIMILAR and (best is None or jac > best[0]):
            best = (jac, o)
    return best


def stratum(row):
    rec = row['record']
    if row['dataset'] == 'mmlu_pro':
        return rec['src']
    if row['dataset'] == 'supergpqa':
        return rec['difficulty']
    value = {'coding': (rec.get('original_json') or {}).get('difficulty'), 'math': rec.get('hardness'),
             'reasoning': rec.get('level')}.get(rec['category'])
    level = 'unknown' if value is None or value in ('', 'None') else str(value)
    return f"{rec['task']}/{level}"


def stratified_order(items, key):
    """Shuffle each stratum with its own seed, then take one item from each stratum in turn (as data/sampled_v2).

    LiveBench strata are task/difficulty: tasks are interleaved, each cycling through its own difficulty levels.
    """
    def cycle(groups, rng_key):
        queues = []
        for name in sorted(groups):
            members = sorted(groups[name], key=lambda r: r['sample_id'])
            random.Random(f'{rng_key}/{name}').shuffle(members)
            queues.append(collections.deque(members))
        order = []
        while any(queues):
            for q in queues:
                if q:
                    order.append(q.popleft())
        return order

    if items[0]['dataset'] != 'livebench':
        strata = collections.defaultdict(list)
        for r in items:
            strata[stratum(r)].append(r)
        return cycle(strata, key)
    tasks = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in items:
        task, level = stratum(r).split('/', 1)
        tasks[task][level].append(r)
    per_task = {t: cycle(levels, f'{key}/{t}') for t, levels in tasks.items()}
    queues = [collections.deque(per_task[t]) for t in sorted(per_task)]
    order = []
    while any(queues):
        for q in queues:
            if q:
                order.append(q.popleft())
    return order


def sample():
    evaluated = read_jsonl(EVALUATED_FILE)
    source = read_jsonl(POOL_FILE)
    evaluated_ids = {r['sample_id'] for r in evaluated}
    pool = [r for r in source if r['sample_id'] not in evaluated_ids]
    for r in evaluated + pool:
        r['_sh'], r['_family'] = shingles(question_text(r)), family(r)
    dropped = []
    # 1) Same content as an evaluated question (any ID).
    kept = []
    for r in sorted(pool, key=lambda r: r['sample_id']):
        hit = most_similar(r, evaluated)
        if hit:
            dropped.append({'sample_id': r['sample_id'], 'reason': 'same content as an evaluated v2 question',
                            'matches': hit[1]['sample_id'], 'similarity': round(hit[0], 4)})
        else:
            kept.append(r)
    # 2) Same content inside the pool: keep the first by sample_id.
    unique = []
    for r in kept:
        hit = most_similar(r, unique)
        if hit:
            dropped.append({'sample_id': r['sample_id'], 'reason': 'same content as another candidate',
                            'matches': hit[1]['sample_id'], 'similarity': round(hit[0], 4)})
        else:
            unique.append(r)

    groups = collections.defaultdict(list)
    for r in unique:
        groups[r['task_group']].append(r)
    dataset_quota = allocate({d: 1 for d in DATASETS}, N_NEW)
    group_quota = {}
    for d in DATASETS:
        sizes = {g: len(v) for g, v in groups.items() if g.startswith(d + '/')}
        assert sum(sizes.values()) >= dataset_quota[d], (d, sum(sizes.values()), dataset_quota[d])
        group_quota.update(allocate(sizes, dataset_quota[d]))
    test_quota = allocate(group_quota, N_TEST)

    rows, manifest_groups = [], {}
    (OUT / 'order').mkdir(parents=True, exist_ok=True)
    for g in sorted(groups):
        order = stratified_order(groups[g], f"{SEED}/expansion/{g}")
        n, t = group_quota[g], test_quota[g]
        assert len(order) >= n, (g, len(order), n)
        (OUT / 'order' / f"{g.replace('/', '__').replace(' ', '_').lower()}.json").write_text(
            json.dumps([r['sample_id'] for r in order]) + '\n')
        test_ranks = {math.floor((i + 0.5) * n / t) for i in range(t)}  # evenly spaced through the stratified order
        assert len(test_ranks) == t
        for rank, r in enumerate(order[:n]):
            record = {k: v for k, v in r['record'].items() if k != '_sampling'}
            rows.append({'sample_id': r['sample_id'], 'dataset': r['dataset'], 'source_id': r['source_id'],
                         'task_group': g, 'rank': rank, 'pool': 'test' if rank in test_ranks else 'train',
                         'stratum': stratum(r), 'record': record,
                         'origin': {'file': str(POOL_FILE.relative_to(ROOT)),
                                    'sampling': r['record'].get('_sampling')}})
        manifest_groups[g] = {
            'pool_after_dedup': len(order), 'selected': n, 'test': t, 'train': n - t,
            'strata_pool': dict(sorted(collections.Counter(stratum(r) for r in order).items())),
            'strata_selected': dict(sorted(collections.Counter(stratum(r) for r in order[:n]).items()))}
    assert len(rows) == N_NEW == len({r['sample_id'] for r in rows})
    assert sum(r['pool'] == 'test' for r in rows) == N_TEST
    write_jsonl(OUT / 'all.jsonl', rows)
    (OUT / 'test_ids.txt').write_text(''.join(r['sample_id'] + '\n' for r in rows if r['pool'] == 'test'))
    write_jsonl(OUT / 'screen_jobs.jsonl', [{'sample_id': r['sample_id'], 'model': m, 'effort': e}
                                            for r in rows for m, e in SCREEN])
    manifest = {
        'version': 'expansion_1000', 'seed': SEED, 'source': str(POOL_FILE.relative_to(ROOT)),
        'source_sha256': sha256(POOL_FILE), 'evaluated': str(EVALUATED_FILE.relative_to(ROOT)),
        'evaluated_sha256': sha256(EVALUATED_FILE),
        'policy': {
            'id_dedup': 'drop source questions whose sample_id is in the evaluated v2 set',
            'content_dedup': f'drop a candidate whose question text (MC: stem; LiveBench: prompt) has char 8-gram '
                             f'Jaccard >= {SIMILAR} with an evaluated question or with an earlier candidate (by '
                             f'sample_id); MMLU-Pro and SuperGPQA are compared with each other',
            'dataset_quota': 'equal across the three datasets',
            'group_quota': 'within a dataset, proportional to the deduplicated pool of each task group',
            'order': 'one seeded order per group cycling through strata (MMLU-Pro src, SuperGPQA difficulty, '
                     'LiveBench task then native difficulty); the selection is the first n of each order',
            'test_pool': f'{N_TEST} questions fixed before any model call: per group, proportional to its selection, '
                         f'evenly spaced ranks through the stratified order'},
        'counts': {'source': len(source), 'after_id_dedup': len(pool), 'after_content_dedup': len(unique),
                   'selected': len(rows), 'test': N_TEST, 'train': N_NEW - N_TEST,
                   'dataset_selected': dict(collections.Counter(r['dataset'] for r in rows)),
                   'dataset_test': dict(collections.Counter(r['dataset'] for r in rows if r['pool'] == 'test'))},
        'dropped': dropped, 'groups': manifest_groups,
        'files_sha256': {f: sha256(OUT / f) for f in ('all.jsonl', 'test_ids.txt', 'screen_jobs.jsonl')}}
    (OUT / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(manifest['counts'], indent=2))
    print(f"dropped {len(dropped)}: {dict(collections.Counter(d['reason'] for d in dropped))}")
    for g, info in manifest_groups.items():
        print(f"{g:34s} pool {info['pool_after_dedup']:4d} selected {info['selected']:3d} test {info['test']:2d}")


# ---------------------------------------------------------------- shared helpers for the later stages

def load_rows():
    return {r['sample_id']: r for r in read_jsonl(OUT / 'all.jsonl')}


def load_scores(run):
    """{(sample_id, model, effort): score row} from runs/<run>/scores.jsonl; every row must be scored."""
    scores = {}
    for s in read_jsonl(RUNS / run / 'scores.jsonl'):
        scores[s['sample_id'], s['model'], s['effort']] = s
    unscored = [k for k, s in scores.items() if s['score'] is None]
    if unscored:
        raise SystemExit(f'{len(unscored)} unscored responses in {run}, e.g. {unscored[:3]}; rerun score.py')
    return scores


def cost_order():
    """Configurations ordered by mean cost per question on the v2 800-question run (runs/full)."""
    totals = collections.defaultdict(list)
    for s in read_jsonl(RUNS / 'full' / 'scores.jsonl'):
        totals[s['model'], s['effort']].append(s['cost_usd'])
    mean = {k: sum(v) / len(v) for k, v in totals.items()}
    return sorted(CONFIGS, key=lambda k: mean[k]), mean


def name(config):
    return f'{config[0]}/{config[1]}'


def improves(source_score, target_score):
    """Wrong -> right: the source is not solved and the target is."""
    return source_score < SOLVED <= target_score


def key_pair(s, axis, rank):
    """The key pair (source, target, gain) of one upgrade axis for a question's nine scores s, or None."""
    pairs = []
    if axis == 'model':
        models = list(MODELS)
        for e in EFFORTS:
            for i, small in enumerate(models):
                for big in models[i + 1:]:
                    pairs.append(((small, e), (big, e), i))
    else:
        for m in MODELS:
            for i, low in enumerate(EFFORTS):
                for high in EFFORTS[i + 1:]:
                    pairs.append(((m, low), (m, high), i))
    qualifying = [(src, tgt, closeness) for src, tgt, closeness in pairs if improves(s[src], s[tgt])]
    if not qualifying:
        return None
    src, tgt, _ = min(qualifying, key=lambda p: (rank[p[1]], -p[2]))
    return src, tgt, s[tgt] - s[src]


# ---------------------------------------------------------------- select

def select():
    rows = load_rows()
    scores = load_scores(RUN)
    missing = [(i, name(c)) for i in rows for c in SCREEN if (i, *c) not in scores]
    if missing:
        raise SystemExit(f'{len(missing)} screening responses missing, e.g. {missing[:3]}')
    screen = {i: (scores[i, *SCREEN[0]]['score'], scores[i, *SCREEN[1]]['score']) for i in rows}
    test = sorted(i for i, r in rows.items() if r['pool'] == 'test')
    train = [i for i, r in rows.items() if r['pool'] == 'train']
    gap = sorted(i for i in train if improves(*screen[i]))

    def outcome(i):
        lo, hi = screen[i]
        return f"nano_low_{'solved' if lo >= SOLVED else 'failed'}/gpt5_high_{'solved' if hi >= SOLVED else 'failed'}"

    # The control draw as made when the completion run started (first rule: gain >= 0.5); see the module docstring.
    round1_gap = {i for i in train if screen[i][1] - screen[i][0] >= ROUND1_DELTA}
    rest = [i for i in train if i not in round1_gap]
    by_group = collections.defaultdict(list)
    for i in rest:
        by_group[rows[i]['task_group']].append(i)
    drawn = []
    for g, quota in sorted(allocate({g: len(v) for g, v in by_group.items()}, N_CONTROL).items()):
        cells = collections.defaultdict(list)
        for i in by_group[g]:
            cells[outcome(i)].append(i)
        for cell, k in sorted(allocate({c: len(v) for c, v in cells.items()}, quota).items()):
            drawn += random.Random(f'{SEED}/control/{g}/{cell}').sample(sorted(cells[cell]), k)
    control = sorted(set(drawn) - set(gap))
    extra = sorted(round1_gap - set(gap))
    complete = test + gap + control + extra
    assert len(set(complete)) == len(complete)
    (OUT / 'complete_ids.txt').write_text(''.join(i + '\n' for i in complete))
    summary = {
        'definition': {
            'solved': f'score >= {SOLVED}',
            'train_screen_gap': 'training candidates with gpt-5-nano low wrong and gpt-5 high right in the screening run',
            'train_control': f'{N_CONTROL} training candidates drawn when the completion run started from those '
                             f'without a screening score gain of at least {ROUND1_DELTA} (first version of the rule), '
                             f'allocated over task groups in proportion to their count, then over screening outcomes '
                             f'(nano low / gpt-5 high solved or failed); seeded draw. Drawn controls that meet the '
                             f'screen_gap rule are listed under train_screen_gap instead',
            'train_round1_gap': f'training candidates completed under the first rule (gain >= {ROUND1_DELTA}) that do '
                                f'not meet screen_gap (gpt-5-nano low exactly {SOLVED}); results kept'},
        'counts': {'test': len(test), 'train_screen_gap': len(gap), 'train_control': len(control),
                   'train_round1_gap': len(extra), 'control_drawn': len(drawn),
                   'complete': len(complete), 'screen_only': len(rows) - len(complete)},
        'screen_outcomes': {pool: dict(collections.Counter(outcome(i) for i in ids))
                            for pool, ids in [('test', test), ('train', train)]},
        'test': test, 'train_screen_gap': gap, 'train_control': control, 'train_round1_gap': extra,
        'scores_sha256': sha256(RUNS / RUN / 'scores.jsonl')}
    (OUT / 'completion.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary['counts'], indent=2))
    print(json.dumps(summary['screen_outcomes'], indent=2))


# ---------------------------------------------------------------- retest

def flags_for(rows, scores, completion, rank):
    """Per-question flags from the main run (screening for every question; upgrades only with nine configs)."""
    reason = {i: k for k in COMPLETION_REASONS for i in completion[k]}
    out = {}
    for i, r in rows.items():
        have = [c for c in CONFIGS if (i, *c) in scores]
        s = {c: scores[i, *c]['score'] for c in have}
        lo, hi = s[SCREEN[0]], s[SCREEN[1]]
        f = {'sample_id': i, 'dataset': r['dataset'], 'task_group': r['task_group'], 'pool': r['pool'],
             'completion': reason.get(i, 'screen_only'), 'configs_answered': len(have), 'full9': len(have) == 9,
             'screen': {'nano_low': lo, 'gpt5_high': hi}, 'nano_low_solved': lo >= SOLVED,
             'screen_gap': improves(lo, hi)}
        if not f['full9']:  # upgrades need all nine configurations
            f.update({'model_upgrade': None, 'effort_upgrade': None, 'difference_pool': False})
        else:
            f['scores'] = {name(c): s[c] for c in CONFIGS}
            f['best_score'] = max(s.values())
            f['solved_by_none'] = f['best_score'] < SOLVED
            for axis in ('model', 'effort'):
                kp = key_pair(s, axis, rank)
                f[f'{axis}_upgrade'] = kp is not None
                f[f'{axis}_pair'] = None if kp is None else {
                    'source': name(kp[0]), 'target': name(kp[1]), 'source_score': s[kp[0]],
                    'target_score': s[kp[1]], 'gain': kp[2]}
            f['difference_pool'] = r['pool'] == 'train' and (f['model_upgrade'] or f['effort_upgrade'])
        out[i] = f
    return out


def retest():
    rows = load_rows()
    scores = load_scores(RUN)
    completion = json.loads((OUT / 'completion.json').read_text())
    order, _ = cost_order()
    rank = {c: k for k, c in enumerate(order)}
    missing = [(i, name(c)) for k in COMPLETION_REASONS for i in completion[k]
               for c in CONFIGS if (i, *c) not in scores]
    if missing:
        raise SystemExit(f'{len(missing)} completion responses missing, e.g. {missing[:3]}')
    flags = flags_for(rows, scores, completion, rank)
    jobs = []
    for i, f in sorted(flags.items()):
        if not f.get('difference_pool'):
            continue
        configs = set()
        for axis in ('model', 'effort'):
            pair = f[f'{axis}_pair']
            if pair:
                configs |= {pair['source'], pair['target']}
        for c in sorted(configs, key=lambda c: rank[tuple(c.split('/'))]):
            model, effort = c.split('/')
            jobs.append({'sample_id': i, 'model': model, 'effort': effort})
    write_jsonl(OUT / 'retest_jobs.jsonl', jobs)
    pool = [f for f in flags.values() if f.get('difference_pool')]
    print(f"difference pool: {len(pool)} training questions; {len(jobs)} retest calls "
          f"({dict(collections.Counter(name((j['model'], j['effort'])) for j in jobs))})")


# ---------------------------------------------------------------- finalize

def gold(ids, scores, norm):
    labels = {s: {} for s in SETTINGS}
    for i in ids:
        values = [scores[i, *c] for c in CONFIGS]
        for s, (a, b) in SETTINGS.items():
            reward = [a * (v['score'] - norm['score_min']) / (norm['score_max'] - norm['score_min'])
                      - b * (math.log(v['cost_usd']) - norm['log_cost_min'])
                      / (norm['log_cost_max'] - norm['log_cost_min']) for v in values]
            labels[s][i] = min(range(len(CONFIGS)), key=lambda k: (-reward[k], values[k]['cost_usd'], k))
    return labels


def finalize():
    rows = load_rows()
    scores = load_scores(RUN)
    retests = load_scores(RETEST_RUN)
    completion = json.loads((OUT / 'completion.json').read_text())
    order, mean_cost = cost_order()
    rank = {c: k for k, c in enumerate(order)}
    flags = flags_for(rows, scores, completion, rank)
    jobs = read_jsonl(OUT / 'retest_jobs.jsonl')
    missing = [j for j in jobs if (j['sample_id'], j['model'], j['effort']) not in retests]
    if missing:
        raise SystemExit(f'{len(missing)} retest responses missing, e.g. {missing[:3]}')
    for f in flags.values():
        for axis in ('model', 'effort'):
            pair = f.get(f'{axis}_pair')
            if not pair or not f['difference_pool']:
                continue
            src = retests[f['sample_id'], *pair['source'].split('/')]['score']
            tgt = retests[f['sample_id'], *pair['target'].split('/')]['score']
            pair['retest'] = {'source_score': src, 'target_score': tgt, 'gain': tgt - src, 'stable': improves(src, tgt)}
        if f.get('difference_pool'):
            f['difference_stable'] = any((f.get(f'{a}_pair') or {}).get('retest', {}).get('stable')
                                         for a in ('model', 'effort'))
    write_jsonl(OUT / 'question_flags.jsonl', [flags[i] for i in sorted(flags)])

    train = sorted(i for i, f in flags.items() if f['full9'] and f['pool'] == 'train')
    test = sorted(i for i, f in flags.items() if f['full9'] and f['pool'] == 'test')
    values = [scores[i, *c] for i in train for c in CONFIGS]
    norm = {'score_min': min(v['score'] for v in values), 'score_max': max(v['score'] for v in values),
            'log_cost_min': min(math.log(v['cost_usd']) for v in values),
            'log_cost_max': max(math.log(v['cost_usd']) for v in values)}
    labels = gold(train + test, scores, norm)
    manifest = {
        'version': 'expansion_1000_labels', 'configs': [list(c) for c in CONFIGS], 'settings': SETTINGS,
        'normalizer': norm,
        'normalization_source': f'main-run responses (no retests) of the {len(train)} training candidates with all '
                                f'nine configurations',
        'label_rule': 'argmax of alpha * p~ - beta * c~ (log-cost min-max); ties to the cheaper response, then the '
                      'earlier configuration (as data/sampled_v4_balance/split_fixed.py)',
        'train_ids': train, 'test_ids': test,
        'train_gold_labels': {s: {i: labels[s][i] for i in train} for s in SETTINGS},
        'test_gold_labels': {s: {i: labels[s][i] for i in test} for s in SETTINGS},
        'label_counts': {pool: {s: [sum(labels[s][i] == k for i in ids) for k in range(len(CONFIGS))]
                                for s in SETTINGS} for pool, ids in [('train', train), ('test', test)]},
        'cost_order': [name(c) for c in order], 'mean_cost_full_run': {name(c): mean_cost[c] for c in order},
        'sources_sha256': {'data/expansion_1000/all.jsonl': sha256(OUT / 'all.jsonl'),
                           f'runs/{RUN}/scores.jsonl': sha256(RUNS / RUN / 'scores.jsonl'),
                           f'runs/{RETEST_RUN}/scores.jsonl': sha256(RUNS / RETEST_RUN / 'scores.jsonl')}}
    (OUT / 'labels.json').write_text(json.dumps(manifest, indent=2) + '\n')
    pool = [f for f in flags.values() if f.get('difference_pool')]
    print(f"full9: train {len(train)}, test {len(test)}; difference pool {len(pool)}, "
          f"stable {sum(f['difference_stable'] for f in pool)}")
    print(json.dumps(manifest['label_counts'], indent=1))


if __name__ == '__main__':
    stages = {'sample': sample, 'select': select, 'retest': retest, 'finalize': finalize}
    if len(sys.argv) != 2 or sys.argv[1] not in stages:
        raise SystemExit(f'usage: expand.py {{{"|".join(stages)}}}')
    stages[sys.argv[1]]()
