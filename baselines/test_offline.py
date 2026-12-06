"""Offline regression checks for prepared questions, prompts, and MC scoring.

Run from the repository root: python baselines/test_offline.py
"""
import json
from pathlib import Path
import grade_mc
import prompts

ROOT = Path(__file__).resolve().parents[1]


def main():
    folder = ROOT/'data/expanded613_split2_v1'
    rows = [json.loads(line) for split in ('train','test')
            for line in (folder/f'{split}.jsonl').read_text().splitlines()]
    assert len(rows) == 709
    mc = 0
    for row in rows:
        prompt = prompts.build(row)
        rec = row['record']
        if row['dataset'] == 'livebench':
            assert prompt == rec['turns'][0]
            continue
        assert rec['question'] in prompt
        assert all(option in prompt for option in rec['options'])
        gold = rec['answer'] if row['dataset'] == 'mmlu_pro' else rec['answer_letter']
        wrong = 'A' if gold != 'A' else 'B'
        fmt = 'The answer is ({})' if row['dataset'] == 'mmlu_pro' else 'Answer: {}'
        assert grade_mc.grade(row, fmt.format(gold)) == (1., gold)
        assert grade_mc.grade(row, fmt.format(wrong))[0] == 0.
        mc += 1
    print(f'PASS: {len(rows)} prompts; correct and incorrect answers on {mc} multiple-choice questions')


if __name__ == '__main__':
    main()
