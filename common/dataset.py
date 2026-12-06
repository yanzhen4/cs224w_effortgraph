"""Load the shared prepared question split and measured configuration outcomes."""
import json
import numpy as np
from common import data
from common.data import ROOT

def expanded_rows():
    folder=ROOT/'data/expanded613_split2_v1'
    return [json.loads(l) for name in ('train','test') for l in (folder/(name+'.jsonl')).read_text().splitlines()]

def load_expanded():
    rows=expanded_rows();ids=[r['sample_id'] for r in rows]
    lookup={(r['sample_id'],r['model'],r['effort']):r for l in (ROOT/'data/expanded613_split2_v1/scores.jsonl').read_text().splitlines() if (r:=json.loads(l))}
    p=np.array([[lookup[q,m,e]['score'] for m,e in data.CONFIGS] for q in ids]);c=np.array([[lookup[q,m,e]['cost_usd'] for m,e in data.CONFIGS] for q in ids])
    assert np.isfinite(p).all() and (c>0).all()
    return data.Table(ids,np.array([r['dataset'] for r in rows]),np.array([r['task_group'] for r in rows]),np.zeros(len(ids)),p,c)
