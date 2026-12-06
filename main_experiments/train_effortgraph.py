"""Train the final Qwen/PyG model from scratch on the prepared 613/96 split."""

import sys as _sys
from pathlib import Path as _Path
if __package__ in (None, ""):
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
import torch
from common import training as training
from common.training import ACTIONS,COEFF,bounds,route,predict,check_mask,write
from models.effortgraph import PyGEffortGraph
ROOT=Path(__file__).resolve().parents[1]
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=ROOT/'runs/reproduction/effortgraph');args=ap.parse_args()
 config=json.loads((ROOT/'main_experiments/config.json').read_text())
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 out=args.output;out.mkdir(parents=True,exist_ok=True);assert not (out/'result.json').exists(),'Use a new output directory'
 d=ROOT/'data/expanded613_split2_v1';m=json.loads((d/'manifest.json').read_text());cache=ROOT/'runs/router/strong_encoder613_qwen_v1/embeddings.npz';z=np.load(cache);assert list(z['ids'])==m['train_ids']+m['test_ids']
 x=torch.tensor(z['x'][:613]);qx=torch.tensor(z['x'][613:]);lookup={}
 for line in (d/'scores.jsonl').read_text().splitlines():
  r=json.loads(line);lookup[r['sample_id'],r['model'],r['effort']]=r
 def raw(ids):return torch.tensor([[[lookup[q,mo,e]['score'],np.log(lookup[q,mo,e]['cost_usd'])] for mo,e in ACTIONS] for q in ids],dtype=torch.float64)
 y=raw(m['train_ids']);training.DirectSelf=lambda:PyGEffortGraph();net,pred,diag=training.fit(config['seed'],x,y,qx,[12]);p=pred[12];check_mask(net,x,y)
 torch.save(net.state_dict(),out/'checkpoint.pt');fresh=PyGEffortGraph();fresh.load_state_dict(torch.load(out/'checkpoint.pt',weights_only=True));np.testing.assert_array_equal(p,predict(fresh,x,y,qx))
 lo,span=bounds(y);truth=((raw(m['test_ids'])-lo)/span).numpy()@COEFF.T;picks=route(p);v=np.array([[truth[i,picks[i,j],j] for j in range(3)] for i in range(96)]).mean(0)
 result=dict(seed=config['seed'],epochs=12,train_ids=m['train_ids'],test_ids=m['test_ids'],predictions=p.tolist(),actions=picks.tolist(),rewards=np.r_[v,v.mean()].tolist(),embedding_sha256=hashlib.sha256(cache.read_bytes()).hexdigest(),normalizer={'low':lo.tolist(),'span':span.tolist()},**diag)
 write(out/'result.json',result);print(json.dumps({'output':str(out),'rewards':result['rewards']}))
if __name__=='__main__':main()
