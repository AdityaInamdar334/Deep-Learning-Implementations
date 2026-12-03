"""Train and prune small causal transformers on a synthetic token process."""
import argparse, copy, json, platform, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.stats import spearmanr
V,T,D,L=12,16,32,6
class Block(nn.Module):
    def __init__(self):
        super().__init__(); self.n1=nn.LayerNorm(D); self.attn=nn.MultiheadAttention(D,4,batch_first=True); self.n2=nn.LayerNorm(D); self.ff=nn.Sequential(nn.Linear(D,2*D),nn.GELU(),nn.Linear(2*D,D))
    def forward(self,x,mode='both'):
        if mode!='attention':
            z=self.n1(x); mask=torch.ones(x.shape[1],x.shape[1],device=x.device,dtype=torch.bool).triu(1); x=x+self.attn(z,z,z,attn_mask=mask,need_weights=False)[0]
        if mode!='ffn': x=x+self.ff(self.n2(x))
        return x
class Model(nn.Module):
    def __init__(self,depth=L):
        super().__init__(); self.emb=nn.Embedding(V,D); self.pos=nn.Embedding(T,D); self.blocks=nn.ModuleList(Block() for _ in range(depth)); self.norm=nn.LayerNorm(D); self.head=nn.Linear(D,V,bias=False)
    def forward(self,ids,skip=(),mode='block',trace=False):
        x=self.emb(ids)+self.pos(torch.arange(ids.shape[1],device=ids.device)); scores=[]
        for i,b in enumerate(self.blocks):
            old=x
            if i not in skip or mode!='block': x=b(x,mode if i in skip else 'both')
            if trace: scores.append((1-F.cosine_similarity(old,x,dim=-1)).mean().item())
        out=self.head(self.norm(x)); return (out,scores) if trace else out

def data(n,seed,shift=False):
    g=torch.Generator().manual_seed(seed); x=torch.empty(n,T+1,dtype=torch.long); x[:,:2]=torch.randint(V,(n,2),generator=g)
    for t in range(2,T+1):
        noise=torch.rand(n,generator=g)<(.30 if shift else .10)
        rule=(x[:,t-2]+1)%V
        x[:,t]=torch.where(noise,torch.randint(V,(n,),generator=g),rule)
    return x

def train(m,x,steps,seed,lr=.002):
    g=torch.Generator().manual_seed(seed); opt=torch.optim.AdamW(m.parameters(),lr=lr); m.train()
    for _ in range(steps):
        b=x[torch.randint(len(x),(24,),generator=g)]; loss=F.cross_entropy(m(b[:,:-1]).reshape(-1,V),b[:,1:].reshape(-1)); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1); opt.step()
    return float(loss.detach())
@torch.inference_mode()
def evaluate(m,x,skip=(),mode='block'):
    m.eval(); losses=[]; accuracies=[]
    for b in x.split(64):
        z=m(b[:,:-1],skip,mode); y=b[:,1:]; losses.extend(F.cross_entropy(z.transpose(1,2),y,reduction='none').mean(1).tolist()); accuracies.extend((z.argmax(-1)==y).float().mean(1).tolist())
    nll=float(np.mean(losses)); return {'nll':nll,'ppl':float(np.exp(nll)),'accuracy':float(np.mean(accuracies))}

def physical(m,skip):
    c=copy.deepcopy(m); c.blocks=nn.ModuleList(b for i,b in enumerate(c.blocks) if i not in skip); return c.eval()
@torch.inference_mode()
def latency(m,x):
    for _ in range(4): m(x)
    ts=[]
    for _ in range(21):
        t=time.perf_counter(); m(x); ts.append(time.perf_counter()-t)
    return float(np.median(ts)*1000)
def params(m): return sum(p.numel() for p in m.parameters())

def experiment(seed,steps):
    torch.manual_seed(seed); m=Model(); trainx=data(2048,100+seed); cal=data(128,200+seed); test=data(256,300+seed); shift=data(256,400+seed,True)
    last=train(m,trainx,steps,seed+900); m.eval(); base=evaluate(m,test); basecal=evaluate(m,cal)['nll'];
    with torch.no_grad(): bi=np.mean([m(b[:,:-1],trace=True)[1] for b in cal.split(64)],axis=0)
    ab=np.array([evaluate(m,cal,[i])['nll']-basecal for i in range(L)])
    held_ab=[evaluate(m,test,[i])['nll']-base['nll'] for i in range(L)]
    orders={'tail':list(reversed(range(L))),'head':list(range(L)),'cosine':np.argsort(bi).tolist(),'ablation':np.argsort(ab).tolist(),'random':np.random.default_rng(seed).permutation(L).tolist()}
    remaining=list(range(L)); removed=[]
    while remaining:
        best=min(remaining,key=lambda i:evaluate(m,cal,removed+[i])['nll']); remaining.remove(best); removed.append(best)
    orders['greedy']=removed
    rows=[]
    for strategy,order in orders.items():
        for k in range(L):
            skip=order[:k]; p=physical(m,skip); a=evaluate(p,test); sh=evaluate(p,shift); rows.append(dict(strategy=strategy,k=k,removed=skip,**a,shift_ppl=sh['ppl'],parameters=params(p)))
    timings=[]
    for k in range(L):
        p=physical(m,orders['greedy'][:k]); timings.append(dict(k=k,parameters=params(p),median_ms=latency(p,test[:1,:-1])))
    sub=[]
    for mode in ['attention','ffn']:
        order=sorted(range(L),key=lambda i:evaluate(m,cal,[i],mode)['nll'])
        for k in range(L+1): sub.append(dict(mode=mode,k=k,removed=order[:k],**evaluate(m,test,order[:k],mode)))
    p=physical(m,orders['greedy'][:3]); recovery_before=evaluate(p,test); train(p,trainx,80,seed+1000,lr=.001); recovery=evaluate(p,test)
    torch.manual_seed(seed+4000); scratch=Model(3); train(scratch,trainx,steps,seed+900); scratch_result=evaluate(scratch,test)
    return dict(seed=seed,train_steps=steps,last_train_loss=last,baseline=base,bi=bi.tolist(),cal_ablation=ab.tolist(),held_ablation=held_ab,spearman=float(spearmanr(bi,held_ab).statistic),orders=orders,sweep=rows,timings=timings,sublayers=sub,recovery_before=recovery_before,recovery=recovery,scratch=scratch_result)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--steps',type=int,default=180); ap.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]); args=ap.parse_args(); torch.set_num_threads(2); out=[]
    for seed in args.seeds:
        row=experiment(seed,args.steps); out.append(row); print('seed',seed,'baseline',row['baseline'],'correlation',row['spearman'],flush=True)
        Path('results.json').write_text(json.dumps({'torch':torch.__version__,'platform':platform.platform(),'threads':2,'runs':out},indent=2))
if __name__=='__main__': main()
