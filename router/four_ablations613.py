"""Locked Qwen/PyG graph, capacity and dataset-subset ablations."""
import json,hashlib,time,os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from model_common import SimplifiedRouter
from pyg_effortgraph import SameModelMean
from experiment_utils import bounds,inner_folds,route,COEFF,ACTIONS,write
from experiment_utils import predict,check_mask
import experiment_utils as training
ROOT=Path(__file__).resolve().parents[1];OUT=Path(os.environ.get('EFFORTGRAPH_ABLATION_DIR',ROOT/'runs/router/four_ablations613_v1'));DATA=ROOT/'data/expanded613_split2_v1';BASE=ROOT/'runs/router/strong_encoder613_qwen_v1'
ARMS={
 'same_effort':dict(topology='effort'),
 'both_relations':dict(topology='both'),
 **{f'random_{s}':dict(topology='random',permutation_seed=s) for s in [2241205,2241206,2241207]},
 'duplicate_self64':dict(mode='duplicate'),
}
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(l) for l in p.read_text().splitlines()]
class AblationRouter(SimplifiedRouter):
 def __init__(self,mode='graph',topology='model',permutation_seed=0):
  super().__init__('linear_head' if mode=='self' else 'both','self' if mode=='self' else 'graph')
  self.query=nn.Linear(2048,32);self.arm_mode=mode
  a=torch.arange(9);same_model=(a[:,None]//3==a[None,:]//3)&(a[:,None]!=a[None,:]);same_effort=(a[:,None]%3==a[None,:]%3)&(a[:,None]!=a[None,:])
  adj=same_model if topology in ('model','random') else same_effort if topology=='effort' else same_model|same_effort
  if topology=='random':
   p=torch.tensor(np.random.default_rng(permutation_seed).permutation(9));adj=adj[p][:,p]
  target,source=adj.nonzero(as_tuple=True)
  self.register_buffer('edge_index',torch.stack([source,target]),persistent=False)
  self.message_passing=SameModelMean()
 def forward(self,x,context=None):
  h=F.silu(self.query(x)[:,None,:]+self.identity(self.action_features))
  if self.arm_mode=='self':return self.head(h)
  n=h if self.arm_mode=='duplicate' else self.message_passing(h,self.edge_index)
  return self.head(torch.cat([h,n],-1))

def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 OUT.mkdir(parents=True,exist_ok=True);assert not (OUT/'protocol.json').exists(),'Preserve prior run'
 manifest=read(DATA/'manifest.json');rr=rows(DATA/'train.jsonl')+rows(DATA/'test.jsonl');z=np.load(BASE/'embeddings.npz');assert list(z['ids'])==manifest['train_ids']+manifest['test_ids']
 x=torch.tensor(z['x'][:613]);qx=torch.tensor(z['x'][613:]);lookup={(r['sample_id'],r['model'],r['effort']):r for r in rows(DATA/'scores.jsonl')}
 def raw(ids):return torch.tensor([[[lookup[q,m,e]['score'],np.log(lookup[q,m,e]['cost_usd'])] for m,e in ACTIONS] for q in ids],dtype=torch.float64)
 y=raw(manifest['train_ids']);done=[];began=time.time()
 def status(stage,current=None):write(OUT/'status.json',dict(stage=stage,current=current,completed=done,total=len(ARMS),elapsed_seconds=time.time()-began))
 protocol=dict(arms=ARMS,train=613,test=96,encoder='frozen cached Qwen3-Embedding-0.6B',epochs=[12,48,144],inner_seeds=[0,1],seeds=list(range(5)),selection='3 inner task-stratified folds, pooled composite reward; earliest epoch on tie',normalization='same support-only minibatch and training-pool normalization',capacity='duplicate own32 twice then same Linear64->2; identical parameter count, redundant representation',random_graph='three fixed node permutations of same-model graph; preserve topology and degree2',baseline='reuse original Qwen predictions after PyG checkpoint replay for all five seeds',subset_analysis='all three datasets plus all task groups; report sizes, seed1, seed mean; no subset selection',code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),manifest_sha256=hashlib.sha256((DATA/'manifest.json').read_bytes()).hexdigest())
 write(OUT/'protocol.json',protocol)
 # Verify all reused baseline checkpoints through PyG and check that ablations change only intended inputs/edges.
 audit=[]
 for mode in ['graph','self']:
  for seed in range(5):
   checkpoint=BASE/f'{mode}/outer/s{seed}.pt'
   if checkpoint.exists():
    net=AblationRouter(mode=mode);net.load_state_dict(torch.load(checkpoint,weights_only=True))
   else:
    # Public checkouts contain predictions/caches, not local checkpoint weights.
    training.DirectSelf=lambda mode=mode:AblationRouter(mode=mode)
    ep=read(BASE/'selection_lock.json')[mode]['epoch']
    net,_,_=training.fit(seed,x,y,qx,[ep])
   p=predict(net,x,y,qx);original=np.array(read(BASE/f'{mode}/outer/s{seed}.json')['predictions']);np.testing.assert_array_equal(p,original)
   audit.append(dict(mode=mode,seed=seed,max_error=0))
 for name,cfg in ARMS.items():
  net=AblationRouter(**cfg);src,dst=net.edge_index
  assert not torch.any(src==dst);assert torch.all(torch.bincount(dst,minlength=9)==(4 if name=='both_relations' else 2))
 write(OUT/'preflight.json',{'baseline_checkpoint_replays':audit,'edge_degrees':'passed'})
 for name,cfg in ARMS.items():
  training.DirectSelf=lambda cfg=cfg:AblationRouter(**cfg)
  sums={e:np.zeros(4) for e in training.EPOCHS}
  for k,(tr,va) in enumerate(inner_folds([r['task_group'] for r in rr[:613]])):
   lo,span=bounds(y[tr]);truth=((y[va]-lo)/span).numpy()@COEFF.T
   for seed in [0,1]:
    net,preds,diag=training.fit(seed,x[tr],y[tr],x[va],training.EPOCHS);check_mask(net,x[tr],y[tr])
    for ep,p in preds.items():
     actual=np.take_along_axis(truth,route(p)[:,None,:],axis=1)[:,0];sums[ep]+=np.r_[actual.sum(0),len(va)]
    write(OUT/name/f'inner/k{k}_s{seed}.json',diag);status('inner_validation',f'{name}/k{k}/s{seed}')
  means={e:(v[:3]/v[3]).tolist() for e,v in sums.items()};ep=max(training.EPOCHS,key=lambda e:np.mean(means[e]));write(OUT/name/'selection_lock.json',{'epoch':ep,'scores':means})
  for seed in range(5):
   net,preds,diag=training.fit(seed,x,y,qx,[ep]);check_mask(net,x,y);p=preds[ep]
   f=OUT/name/f'outer/s{seed}';f.parent.mkdir(parents=True,exist_ok=True);torch.save(net.state_dict(),f.with_suffix('.pt'))
   fresh=AblationRouter(**cfg);fresh.load_state_dict(torch.load(f.with_suffix('.pt'),weights_only=True));np.testing.assert_array_equal(p,predict(fresh,x,y,qx))
   single=np.concatenate([predict(net,x,y,q[None]) for q in qx]);np.testing.assert_allclose(p,single,rtol=1e-5,atol=2e-6)
   write(f.with_suffix('.json'),dict(seed=seed,epoch=ep,test_ids=manifest['test_ids'],predictions=p.tolist(),actions=route(p).tolist(),single_batch_action_mismatches=int(np.sum(route(p)!=route(single))),parameters=sum(v.numel() for v in net.parameters()),**diag))
  done.append(name);status('arm_predictions_complete',name);print('completed predictions',name,flush=True)
 # Score after all prescribed training runs, with no new test-dependent choices.
 lo,span=bounds(y);truth=((raw(manifest['test_ids'])-lo)/span).numpy()@COEFF.T
 results={};per_question={}
 for name,folder in {**{n:OUT/n for n in ARMS},'full_graph':BASE/'graph','direct_self32':BASE/'self'}.items():
  vals=[];question_values=[]
  for seed in range(5):
   r=read(folder/f'outer/s{seed}.json');assert r['test_ids']==manifest['test_ids'];actions=route(np.array(r['predictions']))
   q=np.array([[truth[i,actions[i,j],j] for j in range(3)] for i in range(96)]);v=q.mean(0);vals.append(np.r_[v,v.mean()].tolist());question_values.append(q)
  per_question[name]=np.array(question_values)
  results[name]={'per_seed':vals,'mean':np.mean(vals,0).tolist(),'seed_sd':np.std(vals,axis=0,ddof=1).tolist()}
 write(OUT/'comparison.json',results)
 subsets={}
 for field in ['dataset','task_group']:
  for group in sorted({r[field] for r in rr[613:]}):
   mask=np.array([r[field]==group for r in rr[613:]]);entry={'n':int(mask.sum()),'models':{}}
   for name in ['full_graph','direct_self32','duplicate_self64']:
    a=per_question[name][:,mask,:].mean(1);v=np.concatenate([a,a.mean(1,keepdims=True)],axis=1)
    entry['models'][name]={'mean':v.mean(0).tolist(),'seed1':v[1].tolist(),'per_seed':v.tolist()}
   entry['graph_minus_self_mean']=entry['models']['full_graph']['mean'][-1]-entry['models']['direct_self32']['mean'][-1]
   subsets[field+'/'+group]=entry
 write(OUT/'subsets.json',subsets);status('complete');print(json.dumps({k:v['mean'][-1] for k,v in results.items()}),flush=True)
if __name__=='__main__':main()
