"""Frozen + Two-Stage, locked 613/96 split and seed 1; inherited baseline hyperparameters."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('HF_HOME', str(ROOT.parent / '.cache/huggingface'))
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
import data
import embed
import mlp
from mlp_encoder import FullRouter
from experiment_utils import save, write_json


def expanded_rows():
    folder=ROOT/'data/expanded613_split2_v1'
    return [json.loads(l) for name in ('train','test') for l in (folder/(name+'.jsonl')).read_text().splitlines()]

def load_expanded():
    rows=expanded_rows();ids=[r['sample_id'] for r in rows]
    lookup={(r['sample_id'],r['model'],r['effort']):r for l in (ROOT/'data/expanded613_split2_v1/scores.jsonl').read_text().splitlines() if (r:=json.loads(l))}
    p=np.array([[lookup[q,m,e]['score'] for m,e in data.CONFIGS] for q in ids]);c=np.array([[lookup[q,m,e]['cost_usd'] for m,e in data.CONFIGS] for q in ids])
    assert np.isfinite(p).all() and (c>0).all()
    return data.Table(ids,np.array([r['dataset'] for r in rows]),np.array([r['task_group'] for r in rows]),np.zeros(len(ids)),p,c)

def prepare_frozen(table,xq,xt,out):
    torch.set_num_threads(1)
    train=np.arange(613);test=np.arange(613,709);norm=data.Normalizer(table.P[train],table.C[train])
    for setting,(a,b) in zip(('quality','balanced','cost'),data.SETTINGS):
        folder=out/'fold_2'/setting;folder.mkdir(parents=True,exist_ok=True)
        if (folder/'frozen_result.json').exists():continue
        torch.manual_seed(1);rng=torch.Generator().manual_seed(1);net=mlp.MLPRouter(384);opt=torch.optim.Adam(net.parameters(),lr=.001)
        labels=torch.tensor(data.best(norm.reward(table.P[train],table.C[train],a,b),table.C[train]));gold=F.one_hot(labels,9).float()
        losses=[]
        for ep in range(1000):
            total=0.
            for pos in torch.randperm(613,generator=rng).split(32):
                loss=F.binary_cross_entropy_with_logits(net(xq[pos],xt[pos]),gold[pos]);opt.zero_grad(set_to_none=True);loss.backward();opt.step();total+=float(loss.detach())*len(pos)
            losses.append(total/613)
        net.eval()
        with torch.inference_mode():picks=net(xq[test],xt[test]).argmax(1).numpy()
        reward=norm.reward(table.P[test],table.C[test],a,b)
        save(folder/'frozen.pt',dict(state_dict=net.state_dict(),train_ids=table.ids[:613],seed=1))
        write_json(folder/'frozen_result.json',dict(seed=1,setting=setting,train_ids=table.ids[:613],test_ids=table.ids[613:],picks=picks.tolist(),reward=float(reward[np.arange(96),picks].mean()),epochs=1000,losses=losses))
        print('FROZEN COMPLETE',setting,float(reward[np.arange(96),picks].mean()),flush=True)
    torch.set_num_threads(4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', choices=['cpu','mps','cuda'], default='mps')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--output', type=Path, default=ROOT/'runs/router/reproduction/mlp_expanded613_seed1')
    ap.add_argument('--epochs', type=int, default=50)
    args = ap.parse_args()
    torch.set_num_threads(4)
    out = args.output
    if args.smoke:
        out = out/'smoke'
    out.mkdir(parents=True, exist_ok=True)
    lock = (out/'runner.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    device = torch.device(args.device)
    table = load_expanded()
    index = {q:i for i,q in enumerate(table.ids)}
    z=np.load(ROOT/'data/expanded613_split2_v1/embeddings.npz'); assert list(z['ids'])==table.ids
    xq,xt=torch.tensor(z['x'][:,:384]),torch.tensor(z['x'][:,384:])
    tokenizer = AutoTokenizer.from_pretrained(embed.MODEL, revision=embed.REVISION, local_files_only=True)
    rows = expanded_rows()
    groups = sorted(set(table.group))
    group_ids = [groups.index(g) for g in table.group]
    qt = tokenizer([embed.query_text(q) for q in rows], truncation=True,max_length=256)
    tt = tokenizer([embed.task_text(g) for g in groups], truncation=True,max_length=256)
    epochs = 1 if args.smoke else args.epochs
    config = dict(device=args.device, seed=1, epochs=epochs, frozen_epochs=1000,
                  effective_batch=32,microbatch=8,max_length=256,encoder_lr=2e-5,head_lr=1e-4,
                  weight_decay=0.01,gradient_clip=1.0,optimizer='AdamW',precision='float32',
                  selection='Final epoch, no test-based selection',split='expanded613_split2_v1; 613 training / original96 test; seed1',
                  manifest_sha256=hashlib.sha256((ROOT/'data/expanded613_split2_v1/manifest.json').read_bytes()).hexdigest(),
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if (out/'config.json').exists():
        assert json.loads((out/'config.json').read_text()) == config
    else:
        write_json(out/'config.json',config)

    def batch(indices):
        tasks = sorted({group_ids[i] for i in indices})
        q = tokenizer.pad([{k:v[i] for k,v in qt.items()} for i in indices],return_tensors='pt').to(device)
        t = tokenizer.pad([{k:v[i] for k,v in tt.items()} for i in tasks],return_tensors='pt').to(device)
        ti = torch.tensor([tasks.index(group_ids[i]) for i in indices],device=device)
        return q,t,ti

    def synchronize():
        if args.device=='mps': torch.mps.synchronize()
        elif args.device=='cuda': torch.cuda.synchronize()

    status = dict(state='running',pid=os.getpid(),started=time.time(),completed=[])
    try:
        prepare_frozen(table,xq,xt,out)
        for fold in [2]:
            manifest = json.loads((ROOT/'data/expanded613_split2_v1/manifest.json').read_text())
            train = np.array([index[q] for q in manifest['train_ids']])
            test = np.array([index[q] for q in manifest['test_ids']])
            assert len(train)==613 and len(test)==96 and not set(train)&set(test)
            norm = data.Normalizer(table.P[train],table.C[train])

            for j,(setting,(alpha,beta)) in enumerate(zip(('quality','balanced','cost'),data.SETTINGS)):
                folder = out/f'fold_{fold}'/setting
                folder.mkdir(parents=True,exist_ok=True)
                name=f'fold_{fold}/{setting}'
                status.update(current=name,epoch=0)
                write_json(out/'status.json',status)
                if (folder/'result.json').exists():
                    status['completed'].append(name)
                    continue
                labels = torch.tensor(data.best(norm.reward(table.P[train],table.C[train],alpha,beta),table.C[train]))
                warm = folder/'frozen.pt'
                if not warm.exists():
                    torch.set_num_threads(1)
                    torch.manual_seed(1)
                    generator=torch.Generator().manual_seed(1)
                    frozen=mlp.MLPRouter(384)
                    opt=torch.optim.Adam(frozen.parameters(),lr=0.001)
                    gold=F.one_hot(labels,9).float()
                    for _ in range(1000):
                        for pos in torch.randperm(len(train),generator=generator).split(32):
                            loss=F.binary_cross_entropy_with_logits(frozen(xq[train[pos]],xt[train[pos]]),gold[pos])
                            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                    frozen.eval()
                    with torch.inference_mode():
                        picks=frozen(xq[test],xt[test]).argmax(1).numpy()
                    reward=norm.reward(table.P[test],table.C[test],alpha,beta)
                    write_json(folder/'frozen_result.json',dict(seed=1,train_ids=manifest['train_ids'],test_ids=manifest['test_ids'],setting=setting,picks=picks.tolist(),reward=float(reward[np.arange(96),picks].mean()),epochs=1000))
                    save(warm,dict(state_dict=frozen.state_dict(),train_ids=manifest['train_ids'],seed=1))
                    del frozen,opt
                    torch.set_num_threads(4)
                torch.manual_seed(1)
                if args.device=='mps': torch.mps.manual_seed(1)
                generator=torch.Generator().manual_seed(1)
                model=FullRouter().to(device)
                checkpoint=torch.load(warm,map_location='cpu',weights_only=True)
                model.router.load_state_dict(checkpoint['state_dict'])
                model.eval()
                with torch.inference_mode():
                    err=float((model.encode(batch(train[:8])[0]).cpu()-xq[train[:8]]).abs().max())
                assert err<1e-4, f'Embedding mismatch {err}'
                optimizer=torch.optim.AdamW([{'params':model.encoder.parameters(),'lr':2e-5},
                                             {'params':model.router.parameters(),'lr':1e-4}],weight_decay=0.01)
                history=[]
                resume=folder/'resume.pt'
                if resume.exists():
                    state=torch.load(resume,map_location=device,weights_only=False)
                    model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
                    generator.set_state(state['generator'].cpu());torch.set_rng_state(state['cpu_rng'].cpu())
                    if args.device=='mps': torch.mps.set_rng_state(state['device_rng'].cpu())
                    elif args.device=='cuda': torch.cuda.set_rng_state(state['device_rng'].cpu())
                    history=state['history']
                    del state
                labels=labels.to(device)
                for epoch in range(len(history),epochs):
                    model.train();synchronize();began=time.time();total=0.0
                    for positions in torch.randperm(len(train),generator=generator).split(32):
                        optimizer.zero_grad(set_to_none=True)
                        for pos in positions.split(8):
                            logits=model(*batch(train[pos.numpy()]))
                            loss=F.binary_cross_entropy_with_logits(logits,F.one_hot(labels[pos.to(device)],9).float())
                            (loss*len(pos)/len(positions)).backward()
                            total+=float(loss.detach())*len(pos)
                        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                        optimizer.step()
                    synchronize()
                    history.append(dict(epoch=epoch+1,seconds=time.time()-began,loss=total/len(train)))
                    status.update(epoch=epoch+1,last_epoch_seconds=history[-1]['seconds'])
                    write_json(out/'status.json',status)
                    write_json(folder/'history.json',history)
                    print(name,history[-1],flush=True)
                    if (epoch+1)%5==0 or epoch+1==epochs:
                        rng=torch.mps.get_rng_state() if args.device=='mps' else torch.cuda.get_rng_state() if args.device=='cuda' else torch.get_rng_state()
                        save(resume,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),generator=generator.get_state(),
                                         cpu_rng=torch.get_rng_state(),device_rng=rng,history=history))
                model.eval();picks=[]
                with torch.inference_mode():
                    for ii in np.array_split(test,12): picks.extend(model(*batch(ii)).argmax(1).cpu().tolist())
                reward=norm.reward(table.P[test],table.C[test],alpha,beta)
                selected=np.array(picks)
                result=dict(fold=fold,setting=setting,train_ids=manifest['train_ids'],test_ids=manifest['test_ids'],
                            picks=picks,reward=float(reward[np.arange(96),selected].mean()),
                            score=float(table.P[test][np.arange(96),selected].mean()),
                            cost_usd=float(table.C[test][np.arange(96),selected].mean()),
                            epochs=epochs,embedding_error=err,seed=1)
                save(folder/'checkpoint.pt',dict(state_dict=model.state_dict(),train_ids=manifest['train_ids']))
                write_json(folder/'result.json',result)
                resume.unlink()
                status['completed'].append(name)
                del model,optimizer
                if args.device=='mps':torch.mps.empty_cache()
                if args.smoke:break
        status['state']='completed'
        results=[json.loads(p.read_text()) for p in out.glob('fold_*/*/result.json')]
        frozen=[json.loads(p.read_text()) for p in out.glob('fold_*/*/frozen_result.json')]
        summary={}
        for name,records in [('frozen',frozen),('two_stage',results)]:
            vals=[next(r['reward'] for r in records if r['setting']==setting) for setting in ('quality','balanced','cost')]
            summary[name]=dict(rewards=vals,composite=float(np.mean(vals)))
        write_json(out/'summary.json',dict(results=results,frozen_results=frozen,metrics=summary,seed=1,train=613,test=96))
    except BaseException as error:
        status.update(state='failed',error=repr(error))
        raise
    finally:
        write_json(out/'status.json',status)


if __name__=='__main__':main()
