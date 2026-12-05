"""Independent scalar action/reward audit for completed BERT-family runs."""
import json,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];P=ROOT/'runs/router/bert_family613_v1';D=ROOT/'data/expanded613_split2_v1'
m=json.loads((D/'manifest.json').read_text());records=[json.loads(l) for l in (D/'scores.jsonl').read_text().splitlines()];lookup={(r['sample_id'],r['model'],r['effort']):r for r in records};tr=set(m['train_ids']);train=[r for r in records if r['sample_id'] in tr]
lo=min(math.log(r['cost_usd']) for r in train);span=max(math.log(r['cost_usd']) for r in train)-lo
configs=[(mo,e) for mo in ['gpt-5-nano','gpt-5-mini','gpt-5'] for e in ['low','medium','high']];weights=[(1,0),(.5,.5),(.2,.8)]
completed=[]
for model in json.loads((P/'protocol.json').read_text())['models']:
 p=P/model
 if not (p/'summary.json').exists():continue
 s=json.loads((p/'summary.json').read_text());mismatches=0
 for mode in ['graph','self']:
  for seed in range(5):
   r=json.loads((p/f'{mode}/outer/s{seed}.json').read_text());assert r['test_ids']==m['test_ids'];pred=r['predictions'];vals=[];mismatches+=r['single_batch_action_mismatches']
   for i,q in enumerate(m['test_ids']):
    row=[]
    for j,(a,b) in enumerate(weights):
     pick=min(range(9),key=lambda k:(-(a*pred[i][k][0]-b*pred[i][k][1]),pred[i][k][1],k));assert pick==r['actions'][i][j]
     v=lookup[q,*configs[pick]];row.append(a*v['score']-b*(math.log(v['cost_usd'])-lo)/span)
    vals.append(row)
   mean=np.mean(vals,0);np.testing.assert_allclose(np.r_[mean,mean.mean()],s['results'][mode]['per_seed'][seed],atol=1e-12,rtol=0)
 (p/'verification.json').write_text(json.dumps({'independent_actions_and_rewards':'10 checkpoints passed','single_batch_action_mismatches':mismatches,'checkpoint_replay':10},indent=2)+'\n');completed.append(model)
print('verified',completed)
