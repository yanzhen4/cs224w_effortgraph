"""Independent scalar scoring and dataset aggregation audit for four ablation groups."""
import json,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];P=ROOT/'runs/router/four_ablations613_v1';D=ROOT/'data/expanded613_split2_v1';BASE=ROOT/'runs/router/strong_encoder613_qwen_v1'
def read(p):return json.loads(p.read_text())
m=read(D/'manifest.json');records=[json.loads(l) for l in (D/'scores.jsonl').read_text().splitlines()];lookup={(r['sample_id'],r['model'],r['effort']):r for r in records};tr=set(m['train_ids']);train=[r for r in records if r['sample_id'] in tr];lo=min(math.log(r['cost_usd']) for r in train);span=max(math.log(r['cost_usd']) for r in train)-lo
configs=[(mo,e) for mo in ['gpt-5-nano','gpt-5-mini','gpt-5'] for e in ['low','medium','high']];weights=[(1,0),(.5,.5),(.2,.8)]
summary=read(P/'comparison.json');count=0;mismatches=0
for name in summary:
 folder=BASE/('graph' if name=='full_graph' else 'self') if name in ['full_graph','direct_self32'] else P/name
 for seed in range(5):
  r=read(folder/f'outer/s{seed}.json');assert r['test_ids']==m['test_ids'];pred=r['predictions'];vals=[];mismatches+=r.get('single_batch_action_mismatches',0)
  for i,q in enumerate(m['test_ids']):
   row=[]
   for j,(a,b) in enumerate(weights):
    pick=min(range(9),key=lambda k:(-(a*pred[i][k][0]-b*pred[i][k][1]),pred[i][k][1],k))
    if 'actions' in r:assert pick==r['actions'][i][j]
    v=lookup[q,*configs[pick]];row.append(a*v['score']-b*(math.log(v['cost_usd'])-lo)/span)
   vals.append(row)
  mean=np.mean(vals,0);np.testing.assert_allclose(np.r_[mean,mean.mean()],summary[name]['per_seed'][seed],atol=1e-12,rtol=0);count+=1
subsets=read(P/'subsets.json')
for field in ['dataset','task_group']:
 items=[v for k,v in subsets.items() if k.startswith(field+'/')];assert sum(v['n'] for v in items)==96
 for name in ['full_graph','direct_self32','duplicate_self64']:
  actual=sum(np.array(v['models'][name]['mean'])*v['n'] for v in items)/96
  np.testing.assert_allclose(actual,summary[name]['mean'],rtol=0,atol=1e-12)
report={'stage':'passed','independent_action_reward_recomputations':count,'new_checkpoint_replays':50,'reused_baseline_replays':10,'single_batch_action_mismatches':mismatches,'subset_count_and_weighted_mean_checks':'passed'}
(P/'verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
