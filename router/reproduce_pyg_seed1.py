"""Forward/backward audit, saved checkpoint replay, and seed1 PyG retraining."""
import json,hashlib
from pathlib import Path
import numpy as np
import torch
import torch_geometric
from torch import nn
import experiment_utils as training
from model_common import SimplifiedRouter
from pyg_effortgraph import PyGEffortGraph
from experiment_utils import ACTIONS,COEFF,bounds,route,write
from experiment_utils import predict,check_mask
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'runs/router/strong_encoder613_qwen_v1'
OUT=ROOT/'runs/router/pyg_qwen613_seed1_v1'
DATA=ROOT/'data/expanded613_split2_v1'
def read(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dense():
 net=SimplifiedRouter('both','graph');net.query=nn.Linear(2048,32);return net

def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 OUT.mkdir(parents=True,exist_ok=True);assert not (OUT/'protocol.json').exists()
 m=read(DATA/'manifest.json');z=np.load(SOURCE/'embeddings.npz');assert list(z['ids'])==m['train_ids']+m['test_ids']
 x=torch.tensor(z['x'][:613]);qx=torch.tensor(z['x'][613:]);assert x.shape==(613,2048) and qx.shape==(96,2048)
 scores={}
 for line in (DATA/'scores.jsonl').read_text().splitlines():
  r=json.loads(line);scores[r['sample_id'],r['model'],r['effort']]=r
 def outcomes(ids):return torch.tensor([[[scores[q,mo,e]['score'],np.log(scores[q,mo,e]['cost_usd'])] for mo,e in ACTIONS] for q in ids],dtype=torch.float64)
 y=outcomes(m['train_ids']);epoch=read(SOURCE/'selection_lock.json')['graph']['epoch'];assert epoch==12
 paths=[DATA/'manifest.json',DATA/'scores.jsonl',SOURCE/'embeddings.npz',SOURCE/'selection_lock.json',ROOT/'router/pyg_effortgraph.py',ROOT/'router/experiment_utils.py']
 write(OUT/'protocol.json',dict(seed=1,epochs=epoch,train=613,test=96,encoder='frozen Qwen3-Embedding-0.6B cache',change='adj @ h replaced by PyG MessagePassing(mean), 18 directed edges, no self loops',training='same fit function, initialization order, batch32, AdamW .001 weight_decay .01, support-only normalization',torch=torch.__version__,pyg=torch_geometric.__version__,source_hashes={str(p.relative_to(ROOT)):digest(p) for p in paths}))
 torch.manual_seed(1);a=dense();torch.manual_seed(1);b=PyGEffortGraph()
 for k,v in a.state_dict().items():torch.testing.assert_close(v,b.state_dict()[k],rtol=0,atol=0)
 src,dst=b.edge_index;assert len(src)==18 and torch.all(src!=dst) and torch.all(src//3==dst//3) and torch.all(torch.bincount(dst,minlength=9)==2)
 xa=x[:8].clone().requires_grad_();xb=xa.detach().clone().requires_grad_();za=a(xa);zb=b(xb)
 torch.testing.assert_close(za,zb,rtol=1e-6,atol=1e-7)
 za.square().mean().backward();zb.square().mean().backward()
 graderr=max(float((p.grad-dict(b.named_parameters())[k].grad).abs().max()) for k,p in a.named_parameters())
 for k,p in a.named_parameters():torch.testing.assert_close(p.grad,dict(b.named_parameters())[k].grad,rtol=1e-5,atol=1e-7)
 torch.testing.assert_close(xa.grad,xb.grad,rtol=1e-5,atol=1e-7)
 state=torch.load(SOURCE/'graph/outer/s1.pt',weights_only=True);a.load_state_dict(state);b.load_state_dict(state)
 old=read(SOURCE/'graph/outer/s1.json');saved=np.array(old['predictions']);densepred=predict(a,x,y,qx);replay=predict(b,x,y,qx)
 np.testing.assert_allclose(densepred,saved,rtol=0,atol=0);np.testing.assert_allclose(replay,saved,rtol=1e-5,atol=2e-6);np.testing.assert_array_equal(route(replay),route(saved))
 audit={'initial_parameter_match':True,'forward_max_error':float((za-zb).abs().max().detach()),'parameter_gradient_max_error':graderr,'input_gradient_max_error':float((xa.grad-xb.grad).abs().max()),'saved_checkpoint_pyg_max_error':float(abs(replay-saved).max()),'saved_checkpoint_action_mismatches':int(np.sum(route(replay)!=route(saved)))}
 print('equivalence audit',audit,flush=True)
 training.DirectSelf=lambda:PyGEffortGraph();net,pred,diag=training.fit(1,x,y,qx,[epoch]);check_mask(net,x,y);p=pred[epoch]
 torch.save(net.state_dict(),OUT/'checkpoint.pt');fresh=PyGEffortGraph();fresh.load_state_dict(torch.load(OUT/'checkpoint.pt',weights_only=True));np.testing.assert_array_equal(p,predict(fresh,x,y,qx))
 single=np.concatenate([predict(net,x,y,q[None]) for q in qx]);np.testing.assert_allclose(single,p,rtol=1e-5,atol=2e-6)
 lo,span=bounds(y);truth=((outcomes(m['test_ids'])-lo)/span).numpy()@COEFF.T
 def score(prediction):
  picks=route(prediction);v=np.array([[truth[i,picks[i,j],j] for j in range(3)] for i in range(96)]).mean(0);return np.r_[v,v.mean()].tolist()
 result=dict(seed=1,epochs=epoch,test_ids=m['test_ids'],pytorch_rewards=score(saved),pyg_rewards=score(p),predictions=p.tolist(),actions=route(p).tolist(),retrained_prediction_max_error=float(abs(p-saved).max()),retrained_action_mismatches=int(np.sum(route(p)!=route(saved))),single_batch_action_mismatches=int(np.sum(route(p)!=route(single))),parameter_count=sum(v.numel() for v in net.parameters()),**audit,**diag)
 write(OUT/'result.json',result);write(OUT/'status.json',{'stage':'complete','checkpoint_replay':'passed','gradient_and_forward_checks':'passed'})
 print(json.dumps({k:v for k,v in result.items() if k not in ['predictions','actions','test_ids','losses','parameter_changes']},indent=2))
if __name__=='__main__':main()
