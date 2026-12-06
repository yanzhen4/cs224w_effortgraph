"""Reproduce graph ablations or frozen-encoder comparisons with fixed settings."""
import sys
from pathlib import Path
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from common import training
from common.data import ROOT, Normalizer, SETTINGS
from common.dataset import load_expanded
from models.reference import SimplifiedRouter
from models.effortgraph import SameModelMean, PyGEffortGraph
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', choices=['ablations', 'encoders'], required=True)
    parser.add_argument('--output', type=Path, default=ROOT/'runs/reproduction/analysis')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = json.loads((ROOT/'main_experiments/config.json').read_text())
    table = load_expanded()
    norm = Normalizer(table.P[:613], table.C[:613])
    targets = torch.tensor(np.stack([table.P[:613], np.log(table.C[:613])], -1), dtype=torch.float64)
    jobs = []
    if args.experiment == 'ablations':
        for name, settings in cfg['ablations'].items():
            opts = {'same_effort': {'topology':'effort'}, 'both_relations': {'topology':'both'},
                    'duplicate_self64': {'mode':'duplicate'}, 'direct_self32': {'mode':'self'}}.get(name, {})
            if name.startswith('random_'):
                opts = dict(topology='random', permutation_seed=int(name.split('_')[1]))
            factory = PyGEffortGraph if name == 'full_graph' else lambda opts=opts: AblationRouter(**opts)
            jobs.append((name, cfg['encoders']['Qwen']['cache'], settings['epochs'], factory))
    else:
        for name, settings in cfg['encoders'].items():
            for mode in ('graph', 'self'):
                def make_model(mode=mode, cache=settings['cache'], encoder=name):
                    dim = np.load(ROOT/cache)['x'].shape[1]
                    model = SimplifiedRouter('both' if mode == 'graph' else 'linear_head', mode)
                    if encoder != 'MiniLM':
                        model.query = nn.Linear(dim, 32)
                    return model
                jobs.append((f'{name}/{mode}', settings['cache'], settings['epochs'][mode], make_model))
    results = {}
    for name, cache, epochs, factory in jobs:
        z = np.load(ROOT/cache)
        assert list(z['ids']) == table.ids
        x = torch.tensor(z['x'][:613]); test_x = torch.tensor(z['x'][613:])
        training.DirectSelf = factory
        model, pred, diag = training.fit(cfg['seed'], x, targets, test_x, [epochs])
        training.check_mask(model, x, targets)
        picks = training.route(pred[epochs])
        values = [float(norm.reward(table.P[613:],table.C[613:],*ab)[np.arange(96),picks[:,j]].mean())
                  for j,ab in enumerate(SETTINGS)]
        result = dict(metrics=values+[float(np.mean(values))], actions=picks.tolist(),
                      test_ids=table.ids[613:], epochs=epochs, diagnostics=diag)
        folder = args.output/args.experiment/name
        training.write(folder/'result.json', result)
        torch.save(model.state_dict(), folder/'checkpoint.pt')
        results[name] = result['metrics']
        print(name, result['metrics'], flush=True)
    if args.experiment == 'ablations':
        results['random_graph_mean3'] = np.mean([v for k,v in results.items() if k.startswith('random_')],0).tolist()
    training.write(args.output/args.experiment/'summary.json', results)

if __name__ == '__main__':
    main()
