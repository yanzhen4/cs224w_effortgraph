import json,math
from pathlib import Path
import numpy as np
D=Path('data/expanded613_split2_v1');R=Path('runs/router');m=json.load(open(D/'manifest.json'));test=[json.loads(l) for l in open(D/'test.jsonl')];tr=set(m['train_ids']);rows=[json.loads(l) for l in open(D/'scores.jsonl')];lookup={(r['sample_id'],r['model'],r['effort']):r for r in rows};fit=[r for r in rows if r['sample_id'] in tr];lo=min(math.log(r['cost_usd']) for r in fit);span=max(math.log(r['cost_usd']) for r in fit)-lo;C=[(mo,e) for mo in ['gpt-5-nano','gpt-5-mini','gpt-5'] for e in ['low','medium','high']];W=[(1,0),(.5,.5),(.2,.8)]
picks={f'{mo} {e}':np.full((96,3),i,dtype=int) for i,(mo,e) in enumerate(C)}
picks['EffortGraph']=np.array(json.load(open(R/'pyg_qwen613_seed1_v1/result.json'))['actions'])
for name,file in [('MLP Frozen','frozen_result.json'),('MLP Two-Stage','result.json')]:
 recs=[json.load(open(R/f'mlp_expanded613_seed1/fold_2/{s}/{file}')) for s in ['quality','balanced','cost']];assert all(r['test_ids']==m['test_ids'] for r in recs);picks[name]=np.array([r['picks'] for r in recs]).T
values={}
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
a=json.load(open(R/'four_ablations613_v1/comparison.json'));ablation={n:a[n]['per_seed'][1] for n in ['full_graph','same_effort','both_relations','duplicate_self64','direct_self32']};ablation['random_graph_mean3']=np.mean([a[n]['per_seed'][1] for n in a if n.startswith('random_')],0).tolist()
result={'setting':'Qwen+PyG, seed1, train613 / original split2 test96','selection_note':'split2 and seed1 selected post hoc based on observed message-passing gain','main':main,'ablation':ablation,'datasets':datasets};Path('reports/three_tables_seed1.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
