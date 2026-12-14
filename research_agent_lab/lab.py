import argparse, itertools, json, math, random, time, urllib.request
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

SPACE = dict(lr=[.0001,.0003,.001,.003], dropout=[0.,.1,.2], weight_decay=[0.,.01,.1], clip=[.5,1.,2.])
KEYS=list(SPACE)
GRID=list(itertools.product(*SPACE.values()))
STRATEGIES=['random','local','explore','agent']

def distance(a,b): return sum(x!=y for x,y in zip(a,b))

class Model(nn.Module):
    def __init__(self,vocab,block,dropout):
        super().__init__()
        self.emb=nn.Embedding(vocab,64); self.pos=nn.Embedding(block,64)
        self.layers=nn.ModuleList([nn.TransformerEncoderLayer(64,4,256,dropout,batch_first=True,norm_first=True,activation='gelu') for _ in range(2)])
        self.head=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,vocab))
        self.register_buffer('mask',torch.ones(block,block,dtype=torch.bool).triu(1))
    def forward(self,x):
        t=x.size(1); h=self.emb(x)+self.pos(torch.arange(t,device=x.device))
        for layer in self.layers: h=layer(h,src_mask=self.mask[:t,:t])
        return self.head(h)

def sync(device):
    if device=='cuda': torch.cuda.synchronize()
    elif device=='mps': torch.mps.synchronize()

def train(cfg,seed,data,args,test=False):
    torch.manual_seed(seed)
    device=args.device; block=args.block; batch=args.batch
    model=Model(data[3],block,cfg[1]).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg[0],weight_decay=cfg[2])
    g=torch.Generator().manual_seed(seed)
    def get(split,g):
        source=data[split]; idx=torch.randint(len(source)-block,(batch,),generator=g)
        seq=source[idx[:,None]+torch.arange(block+1)] .to(device)
        return seq[:,:-1],seq[:,1:]
    sync(device); start=time.perf_counter(); done=0
    for _ in range(args.steps):
        x,y=get(0,g); loss=F.cross_entropy(model(x).flatten(0,1),y.flatten())
        if not torch.isfinite(loss): break
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),cfg[3]); opt.step(); done+=1
    sync(device); training=time.perf_counter()-start
    def evaluate(split):
        model.eval(); eg=torch.Generator().manual_seed(12345+split); losses=[]
        with torch.no_grad():
            for _ in range(args.eval_batches):
                x,y=get(split,eg); losses.append(F.cross_entropy(model(x).flatten(0,1),y.flatten()).item())
        v=sum(losses)/len(losses); return v if math.isfinite(v) else None
    val=evaluate(1) if done==args.steps else None
    result=dict(config=dict(zip(KEYS,cfg)),val_loss=val,train_seconds=training,total_seconds=time.perf_counter()-start,tokens=done*block*batch,seed=seed)
    if test: result['test_loss']=evaluate(2) if val is not None else None
    return result

def choose(strategy,history,remaining,rng,args):
    valid=[r for r in history if r['val_loss'] is not None]
    best=tuple(min(valid,key=lambda r:r['val_loss'])['config'][k] for k in KEYS) if valid else None
    if strategy=='random' or not history: return rng.choice(remaining),'initial/random',False
    if strategy=='local' or (strategy=='explore' and rng.random()>=.35):
        if best is None: return rng.choice(remaining),'no valid result',False
        d=min(distance(c,best) for c in remaining); return rng.choice([c for c in remaining if distance(c,best)==d]),'nearest untested neighbor',False
    if strategy=='explore':
        seen=[tuple(r['config'][k] for k in KEYS) for r in history]; d=max(min(distance(c,s) for s in seen) for c in remaining)
        return rng.choice([c for c in remaining if min(distance(c,s) for s in seen)==d]),'maximin exploration',False
    prompt='Minimize validation loss for a fixed tiny character transformer. Choose an untested configuration from the discrete space. Return JSON with config (all four keys) and hypothesis. No other text.\n'+json.dumps(dict(space=SPACE,history=[dict(config=r['config'],val_loss=r['val_loss']) for r in history]))
    try:
        payload=dict(model=args.model,messages=[dict(role='user',content=prompt)],format='json',stream=False,options=dict(temperature=0,seed=args.seed,num_predict=512))
        req=urllib.request.Request(args.url.rstrip('/')+'/api/chat',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=180) as response: reply=json.load(response)
        obj=json.loads(reply['message']['content']); cfg=tuple(obj['config'][k] for k in KEYS)
        if cfg not in remaining: raise ValueError('invalid or repeated configuration')
        return cfg,str(obj.get('hypothesis','')),False
    except Exception as exc: return rng.choice(remaining),f'Fallback: {exc}',True

def main():
    p=argparse.ArgumentParser(); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--steps',type=int,default=300); p.add_argument('--trials',type=int,default=12); p.add_argument('--batch',type=int,default=16); p.add_argument('--block',type=int,default=64); p.add_argument('--eval-batches',type=int,default=20); p.add_argument('--seed',type=int,default=42); p.add_argument('--model',default='qwen2.5:7b'); p.add_argument('--url',default='http://localhost:11434'); p.add_argument('--strategies',nargs='+',choices=STRATEGIES,default=STRATEGIES); p.add_argument('--out',default='results'); p.add_argument('--data',default='input.txt'); p.add_argument('--final-seeds',nargs='+',type=int,default=[101,102,103]); a=p.parse_args()
    if not 1<=a.trials<=len(GRID) or min(a.steps,a.batch,a.block,a.eval_batches)<1: p.error('invalid budget')
    if a.seed in a.final_seeds: p.error('final seeds must differ from search seed')
    if 'agent' in a.strategies:
        with urllib.request.urlopen(a.url.rstrip('/')+'/api/tags',timeout=10) as r: tags=json.load(r)
        if a.model not in [m['name'] for m in tags['models']]: p.error('pull the requested Ollama model first')
    text=Path(a.data).read_text(); vocab=sorted(set(text)); mapping={c:i for i,c in enumerate(vocab)}; x=torch.tensor([mapping[c] for c in text]); n=len(x); data=(x[:int(.8*n)],x[int(.8*n):int(.9*n)],x[int(.9*n):],len(vocab))
    if min(map(len,data[:3]))<=a.block: p.error('dataset too short')
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    meta=dict(args=vars(a),torch=torch.__version__,gpu=torch.cuda.get_device_name() if a.device=='cuda' else a.device,space=SPACE)
    (out/f'meta_{a.seed}.json').write_text(json.dumps(meta,indent=2))
    for strategy in a.strategies:
        path=out/f'{strategy}_{a.seed}.json'
        if path.exists(): raise FileExistsError(f'{path} exists; choose a new output directory or seed')
        rng=random.Random(a.seed); remaining=GRID.copy(); history=[]
        for i in range(a.trials):
            start=time.perf_counter(); cfg,hyp,fb=choose(strategy,history,remaining,rng,a); overhead=time.perf_counter()-start; remaining.remove(cfg)
            r=train(cfg,a.seed,data,a); r.update(trial=i+1,hypothesis=hyp,fallback=fb,proposal_seconds=overhead); history.append(r); path.write_text(json.dumps(history,indent=2)); print(strategy,i+1,r,flush=True)
        valid=[r for r in history if r['val_loss'] is not None]
        if valid:
            best=min(valid,key=lambda r:r['val_loss']); cfg=tuple(best['config'][k] for k in KEYS)
            final=[train(cfg,s,data,a,test=True) for s in a.final_seeds]; (out/f'final_{strategy}_{a.seed}.json').write_text(json.dumps(final,indent=2))
if __name__=='__main__': main()
