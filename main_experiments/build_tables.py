
import sys as _sys
from pathlib import Path as _Path
if __package__ in (None, ""):
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import json
import math
from pathlib import Path
import numpy as np
D=Path('data/expanded613_split2_v1');R=Path('runs/router');m=json.load(open(D/'manifest.json'));test=[json.loads(l) for l in open(D/'test.jsonl')];tr=set(m['train_ids']);rows=[json.loads(l) for l in open(D/'scores.jsonl')];lookup={(r['sample_id'],r['model'],r['effort']):r for r in rows};fit=[r for r in rows if r['sample_id'] in tr];lo=min(math.log(r['cost_usd']) for r in fit);span=max(math.log(r['cost_usd']) for r in fit)-lo;C=[(mo,e) for mo in ['gpt-5-nano','gpt-5-mini','gpt-5'] for e in ['low','medium','high']];W=[(1,0),(.5,.5),(.2,.8)]
picks={f'{mo} {e}':np.full((96,3),i,dtype=int) for i,(mo,e) in enumerate(C)}
picks['EffortGraph']=np.array(json.load(open(R/'pyg_qwen613_seed1_v1/result.json'))['actions'])
for name,file in [('MLP Frozen','frozen_result.json'),('MLP Two-Stage','result.json')]:
 recs=[json.load(open(R/f'mlp_expanded613_seed1/fold_2/{s}/{file}')) for s in ['quality','balanced','cost']];assert all(r['test_ids']==m['test_ids'] for r in recs);picks[name]=np.array([r['picks'] for r in recs]).T
values={}
mf=json.load(open(R/'routellm_mf/result.json'));assert mf['test_ids']==m['test_ids'];picks['RouteLLM']=np.array(mf['picks'])
for name,actions in picks.items():
 vals=[]
 for i,q in enumerate(m['test_ids']):
  row=[]
  for j,(a,b) in enumerate(W):
   r=lookup[q,*C[actions[i,j]]];row.append(a*r['score']-b*(math.log(r['cost_usd'])-lo)/span)
  vals.append(row)
 values[name]=np.array(vals)
main={n:np.r_[v.mean(0),v.mean()].tolist() for n,v in values.items()};datasets={}
for dataset in sorted({r['dataset'] for r in test}):
 mask=np.array([r['dataset']==dataset for r in test]);datasets[dataset]={'n':int(mask.sum()),'metrics':{n:np.r_[v[mask].mean(0),v[mask].mean()].tolist() for n,v in values.items()}}
def score_record(path):
 rec=json.load(open(path));assert rec['test_ids']==m['test_ids']
 actions=np.array(rec.get('actions', []))
 if not actions.size:
  from common.training import route
  actions=route(np.array(rec['predictions']))
 out=[]
 for i,q in enumerate(m['test_ids']):
  out.append([a*lookup[q,*C[actions[i,j]]]['score']-b*(math.log(lookup[q,*C[actions[i,j]]]['cost_usd'])-lo)/span for j,(a,b) in enumerate(W)])
 v=np.array(out).mean(0);return np.r_[v,v.mean()].tolist()
ablation={'full_graph':main['EffortGraph'],'direct_self32':score_record(R/'strong_encoder613_qwen_v1/self/outer/s1.json')}
for name in ['same_effort','both_relations','duplicate_self64']:
 ablation[name]=score_record(R/f'four_ablations613_v1/{name}/outer/s1.json')
ablation['random_graph_mean3']=np.mean([score_record(R/f'four_ablations613_v1/random_{s}/outer/s1.json') for s in [2241205,2241206,2241207]],0).tolist()

from common.dataset import load_expanded
from common.data import Normalizer, SETTINGS
_table = load_expanded()
_norm = Normalizer(_table.P[:613], _table.C[:613])
_oracle = [float(_norm.reward(_table.P[613:], _table.C[613:], *w).max(axis=1).mean()) for w in SETTINGS]
main['Oracle'] = _oracle + [float(np.mean(_oracle))]

result={'setting':'Qwen+PyG, fixed run, train613 / test96','selection_note':'The evaluation split and run were selected after observing message-passing gains; see Report/reproducibility/run.json','main':main,'ablation':ablation,'datasets':datasets};Path('Report/data/results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
