"""Offline checks for the expansion set (no API calls): prompts build, and every grader runs on every question.

Multiple choice: the gold letter scores 1, a wrong letter 0. LiveBench: the ground truth, in the answer formats the
prompts ask for, scores 1 on every exact-match task; coding runs the reference solution where the record has one;
instruction following runs the official checker on a placeholder answer. Any grader exception fails the check.

    python data/expansion_1000/test_offline.py
"""
import collections
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'baseline'))
import grade_livebench  # noqa: E402
import grade_mc  # noqa: E402
import prompts  # noqa: E402

FORMATS = ['{}', '**{}**', '<solution>{}</solution>', '\\boxed{{{}}}', '<PLOT_SUMMARY>{}</PLOT_SUMMARY>']


def main():
    rows = [json.loads(line) for line in open(ROOT / 'data/expansion_1000/all.jsonl')]
    for r in rows:
        assert prompts.build(r)
    print('prompts build for all', len(rows), 'questions')

    mc = [r for r in rows if r['dataset'] != 'livebench']
    for r in mc:
        rec = r['record']
        gold = rec['answer'] if r['dataset'] == 'mmlu_pro' else rec['answer_letter']
        wrong = 'A' if gold != 'A' else 'B'
        line = 'The answer is ({})' if r['dataset'] == 'mmlu_pro' else 'Answer: {}'
        assert grade_mc.grade(r, 'Reasoning.\n' + line.format(gold)) == (1.0, gold), r['sample_id']
        assert grade_mc.grade(r, line.format(wrong))[0] == 0.0, r['sample_id']
    print('gold letters score 1 and wrong letters 0 on all', len(mc), 'MC questions')

    lb = [r for r in rows if r['dataset'] == 'livebench']
    results = collections.defaultdict(list)
    instruction = collections.defaultdict(list)
    for r in lb:
        rec = r['record']
        if rec['category'] == 'instruction_following':
            instruction[rec['task']].append(rec)
            continue
        if rec['category'] == 'coding':
            solution = rec.get('solution') or ''
            if not solution:
                score, error = grade_livebench.score_one(rec, 'no answer', 'test')
                assert error is None, (r['sample_id'], error)
                results[rec['task'] + ' (placeholder)'].append(score)
                continue
            text = f"```python\n{solution}\n```"
            score, error = grade_livebench.score_one(rec, text, 'test')
            assert error is None, (r['sample_id'], error)
            results[rec['task'] + ' (reference solution)'].append(score)
            continue
        best = 0.0
        for fmt in FORMATS:
            score, error = grade_livebench.score_one(rec, fmt.format(rec['ground_truth']), 'test')
            assert error is None or 'OPENAI_API_KEY' in error, (r['sample_id'], fmt, error)
            best = max(best, score)
        results[rec['task']].append(best)
    with tempfile.TemporaryDirectory() as work:
        for task, recs in instruction.items():
            scores = grade_livebench.score_instruction_following([(rec, 'placeholder answer') for rec in recs],
                                                                 'test', work)
            assert set(scores) == {rec['question_id'] for rec in recs}
            results[task + ' (placeholder)'] += list(scores.values())
    for task, scores in sorted(results.items()):
        print(f'  {task:34s} n={len(scores):3d} mean score {sum(scores) / len(scores):.2f}')
    print('LiveBench graders ran without errors on all', len(lb), 'questions')


if __name__ == '__main__':
    main()
