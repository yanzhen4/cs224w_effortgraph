"""Question and task text formatting, shared by all retained encoders."""

import sys as _sys
from pathlib import Path as _Path
if __package__ in (None, ""):
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import os
REVISION = os.environ.get('EFFORTGRAPH_MINILM_REVISION')
MODEL='sentence-transformers/all-MiniLM-L6-v2'
DATASET_NAMES={'mmlu_pro':'MMLU-Pro','supergpqa':'SuperGPQA','livebench':'LiveBench'}
def query_text(row):
    rec = row['record']
    if row['dataset'] == 'livebench':
        return rec['turns'][0]
    return rec['question'] + '\n' + '\n'.join(f'{chr(65 + i)}. {o}' for i, o in enumerate(rec['options']))


def task_text(group):
    dataset, name = group.split('/', 1)
    return f"{DATASET_NAMES[dataset]}: {name.replace('_', ' ')}"
