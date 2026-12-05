"""Dense reference model preserving the published checkpoint parameter layout."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
def topology(mode, seed):
    vertex = np.arange(9)
    family = vertex // 3
    effort = vertex % 3
    same = np.stack([(attr[:, None] == attr) & ~np.eye(9, dtype=bool) for attr in (family, effort)])
    perm = vertex
    if mode == 'shuffle':
        generator = np.random.default_rng(9124 + seed)
        def rank(p):
            scrambled = same[:, p][:, :, p]
            return (int((scrambled & same).sum()), tuple(p))
        perm = min((generator.permutation(9) for _ in range(256)), key=rank)
    graph = same[:, perm][:, :, perm]
    assert (graph.sum(1) == 2).all() and (graph.sum(2) == 2).all()
    return graph, perm


class SimplifiedRouter(nn.Module):
    def __init__(self, variant, mode):
        super().__init__()
        assert variant in ('both','linear_head') and mode in ('graph','self')
        self.variant,self.mode=variant,mode
        self.query=nn.Linear(768,32)
        self.identity=None if variant=='fixed_identity' else nn.Linear(15,32)
        v=torch.arange(9)
        self.register_buffer('action_features',torch.cat([F.one_hot(v,9),F.one_hot(v//3,3),F.one_hot(v%3,3)],1).float())
        self.relation=nn.Linear(32,32) if mode=='graph' and variant not in ('no_message_transform','both') else None
        adj,_=topology('semantic',0)
        self.register_buffer('adj',torch.tensor(adj[0]/2,dtype=torch.float32))
        width=64 if mode=='graph' else 32
        self.head=nn.Linear(width,2) if variant in ('linear_head','both') else nn.Sequential(nn.Linear(width,32),nn.SiLU(),nn.Linear(32,2))

    def support_context(self,x,y):
        return None

    def forward(self,x,context=None):
        a=F.pad(self.action_features,(0,17)) if self.identity is None else self.identity(self.action_features)
        h=self.query(x)[:,None,:]+a
        if self.variant!='no_node_activation':h=F.silu(h)
        if self.mode=='self':return self.head(h)
        value=F.silu(self.relation(h)) if self.relation is not None else h
        return self.head(torch.cat([h,self.adj @ value],-1))
