"""Locked BERT-family encoder comparison; mean pooling, frozen models, current graph/self pair."""
import os,json,time,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('HF_HOME',str(ROOT.parent/'.cache/huggingface'))
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import numpy as np
import torch
from experiment_utils import bounds,inner_folds,route,COEFF,ACTIONS,write
from experiment_utils import predict,check_mask
import experiment_utils as training
from model_common import SimplifiedRouter
from embed import query_text,task_text
KEY=sys.argv[1]
OUT=Path(os.environ.get('EFFORTGRAPH_BERT_RUN_DIR',ROOT/'runs/router/bert_family613_v1'))/KEY
CONFIG=json.loads((OUT/'protocol.json').read_text())
MODEL=CONFIG['model']
REVISION=CONFIG['revision']
DATA=ROOT/'data/expanded613_split2_v1'
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(l) for l in p.read_text().splitlines()]
def make_model(mode,dim):
 net=SimplifiedRouter('both' if mode=='graph' else 'linear_head',mode)
 net.query=torch.nn.Linear(dim,32)
 return net

def main():
 torch.set_num_threads(4);torch.set_num_interop_threads(1)
 OUT.mkdir(parents=True,exist_ok=True)
 lock=read(OUT/'protocol.json');assert lock['revision']==REVISION
 m=read(DATA/'manifest.json');ids=m['train_ids']+m['test_ids'];rr=rows(DATA/'train.jsonl')+rows(DATA/'test.jsonl');assert [r['sample_id'] for r in rr]==ids
 group=sorted({r['task_group'] for r in rr});texts=[query_text(r) for r in rr]+[task_text(g) for g in group]
 from transformers import AutoModel,AutoTokenizer
 from huggingface_hub import snapshot_download
 write(OUT/'status.json',{'stage':'download_encoder','model':MODEL})
 modelpath=snapshot_download(MODEL,revision=REVISION,allow_patterns=['*.json','*.txt','*.safetensors'],token=False)
 tokenizer=AutoTokenizer.from_pretrained(modelpath,padding_side='right',local_files_only=True)
 device='mps' if torch.backends.mps.is_available() else 'cpu'
 encoder=AutoModel.from_pretrained(modelpath,local_files_only=True,dtype=torch.float32,attn_implementation='sdpa').to(device).eval()
 vectors=[]
 with torch.inference_mode():
  for start in range(0,len(texts),16):
   batch=tokenizer(texts[start:start+16],padding=True,truncation=True,max_length=256,return_tensors='pt').to(device)
   h=encoder(**batch).last_hidden_state.float()
   mask=batch['attention_mask'].unsqueeze(-1).to(h.dtype)
   h=(h*mask).sum(1)/mask.sum(1).clamp(min=1e-9)
   vectors.append(torch.nn.functional.normalize(h,p=2,dim=1).cpu().numpy())
   write(OUT/'status.json',{'stage':'encode','completed':min(start+16,len(texts)),'total':len(texts),'device':device})
 v=np.concatenate(vectors);assert np.isfinite(v).all() and v.shape[1]==768
 del encoder
 if device=='mps':torch.mps.empty_cache()
 task=v[len(rr):];features=np.concatenate([v[:len(rr)],task[[group.index(r['task_group']) for r in rr]]],1)
 np.savez_compressed(OUT/'embeddings.npz',ids=ids,x=features,model=MODEL,revision=REVISION)
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 x=torch.tensor(features[:613]);qx=torch.tensor(features[613:]);dim=features.shape[1]
 lookup={(r['sample_id'],r['model'],r['effort']):r for r in rows(DATA/'scores.jsonl')}
 def raw(keys):return torch.tensor([[[lookup[q,mo,e]['score'],np.log(lookup[q,mo,e]['cost_usd'])] for mo,e in ACTIONS] for q in keys],dtype=torch.float64)
 y=raw(m['train_ids']);locks={}
 for mode in ['graph','self']:
  training.DirectSelf=lambda mode=mode:make_model(mode,dim)
  sums={e:np.zeros(4) for e in training.EPOCHS}
  for k,(tr,va) in enumerate(inner_folds([r['task_group'] for r in rr[:613]])):
   lo,span=bounds(y[tr]);truth=((y[va]-lo)/span).numpy()@COEFF.T
   for seed in [0,1]:
    net,pred,diag=training.fit(seed,x[tr],y[tr],x[va],training.EPOCHS);check_mask(net,x[tr],y[tr])
    for ep,z in pred.items():
     selected=np.take_along_axis(truth,route(z)[:,None,:],axis=1)[:,0];sums[ep]+=np.r_[selected.sum(0),len(va)]
    write(OUT/f'{mode}/inner/k{k}_s{seed}.json',diag)
    write(OUT/'status.json',{'stage':'inner_validation','mode':mode,'fold':k,'seed':seed})
  means={e:(a[:3]/a[3]).tolist() for e,a in sums.items()};ep=max(training.EPOCHS,key=lambda e:np.mean(means[e]));locks[mode]={'epoch':ep,'scores':means}
 write(OUT/'selection_lock.json',locks)
 for mode in ['graph','self']:
  training.DirectSelf=lambda mode=mode:make_model(mode,dim)
  for seed in range(5):
   net,pred,diag=training.fit(seed,x,y,qx,[locks[mode]['epoch']]);check_mask(net,x,y);z=pred[locks[mode]['epoch']]
   single=np.concatenate([predict(net,x,y,q[None]) for q in qx]);np.testing.assert_allclose(z,single,rtol=1e-5,atol=2e-6)
   p=OUT/f'{mode}/outer/s{seed}';p.parent.mkdir(parents=True,exist_ok=True);torch.save(net.state_dict(),p.with_suffix('.pt'))
   fresh=make_model(mode,dim);fresh.load_state_dict(torch.load(p.with_suffix('.pt'),weights_only=True));np.testing.assert_array_equal(predict(fresh,x,y,qx),z)
   write(p.with_suffix('.json'),dict(seed=seed,epoch=locks[mode]['epoch'],test_ids=m['test_ids'],predictions=z.tolist(),actions=route(z).tolist(),single_batch_action_mismatches=int(np.sum(route(z)!=route(single))),**diag))
  print('completed',mode,'predictions',flush=True)
 ty=raw(m['test_ids']);lo,span=bounds(y);truth=((ty-lo)/span).numpy()@COEFF.T;summary={'results':{},'epochs':locks,'train':613,'test':96,'normalizer':{'low':lo.tolist(),'span':span.tolist()}}
 for mode in ['graph','self']:
  values=[]
  for seed in range(5):
   rec=read(OUT/f'{mode}/outer/s{seed}.json');z=np.array(rec['predictions']);actions=route(z)
   actual=np.array([[truth[i,actions[i,j],j] for j in range(3)] for i in range(96)]).mean(0);values.append(np.r_[actual,actual.mean()].tolist())
  summary['results'][mode]={'per_seed':values,'mean':np.mean(values,0).tolist(),'seed_sd':np.std(values,axis=0,ddof=1).tolist(),'parameters':sum(p.numel() for p in make_model(mode,dim).parameters())}
 old=read(ROOT/'runs/router/expanded613_split2_v1/summary.json')['results'];summary['minilm_reference']={mode:old[mode+'_613'] for mode in ['graph','self']}
 summary['comparisons']={}
 for name,rs in [(KEY,summary['results']),('minilm',summary['minilm_reference'])]:
  g,s=rs['graph'],rs['self'];summary['comparisons'][name]={'mean_delta':g['mean'][-1]-s['mean'][-1],'mean_relative_pct':100*(g['mean'][-1]/s['mean'][-1]-1),'seed1_delta':g['per_seed'][1][-1]-s['per_seed'][1][-1],'seed1_relative_pct':100*(g['per_seed'][1][-1]/s['per_seed'][1][-1]-1)}
 write(OUT/'summary.json',summary);write(OUT/'status.json',{'stage':'complete','checkpoint_replay_count':10});print(json.dumps(summary['comparisons']),flush=True)
if __name__=='__main__':main()
