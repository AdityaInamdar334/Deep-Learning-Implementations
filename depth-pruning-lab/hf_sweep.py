"""Optional local Llama/Mistral checkpoint sweep; no cache, no remote code."""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ap=argparse.ArgumentParser(); ap.add_argument('--model',required=True,help='Local model directory'); ap.add_argument('--calibration',required=True);ap.add_argument('--test',required=True);ap.add_argument('--counts',type=int,nargs='+',default=[0,1,2]);ap.add_argument('--length',type=int,default=128);ap.add_argument('--windows',type=int,default=16);ap.add_argument('--device',choices=['cpu','cuda','mps'],default='cpu');ap.add_argument('--strategy',choices=['tail','cosine','ablation'],default='tail'); args=ap.parse_args()
    if args.length<2 or args.windows<1: ap.error('length >=2 and windows >=1 required')
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True,trust_remote_code=False); m=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,trust_remote_code=False,torch_dtype=torch.float32 if args.device=='cpu' else torch.float16).to(args.device).eval()
    if m.config.model_type not in ('llama','mistral'): raise ValueError('Only conventional Llama/Mistral decoder stacks supported')
    layers=list(m.model.layers); depth=len(layers)
    if any(k<0 or k>=depth for k in args.counts): ap.error('counts must leave at least one block')
    def windows(path):
        ids=tok(Path(path).read_text(),return_tensors='pt',add_special_tokens=False).input_ids[0]; n=min(len(ids)//args.length,args.windows)
        if n==0: raise ValueError('Text too short for one full window')
        return ids[:n*args.length].view(n,args.length).to(args.device)
    cal,test=windows(args.calibration),windows(args.test)
    def install(skip):
        m.model.layers=nn.ModuleList([b for i,b in enumerate(layers) if i not in skip]);m.config.num_hidden_layers=len(m.model.layers)
        for i,b in enumerate(m.model.layers):
            if hasattr(b.self_attn,'layer_idx'): b.self_attn.layer_idx=i
    @torch.inference_mode()
    def loss(xs):
        total=0.; n=0
        for x in xs:
            logits=m(x[None],use_cache=False).logits[0,:-1].float(); total+=F.cross_entropy(logits,x[1:],reduction='sum').item();n+=len(x)-1
        return total/n
    def sync():
        if args.device=='cuda':torch.cuda.synchronize()
        elif args.device=='mps':torch.mps.synchronize()
    @torch.inference_mode()
    def measure():
        x=test[:1]; ts=[]
        for i in range(13):
            sync(); t=time.perf_counter();m(x,use_cache=False);sync()
            if i>=3: ts.append(time.perf_counter()-t)
        return float(np.median(ts)*1000)
    install([]); base=loss(cal)
    if args.strategy=='tail': order=list(reversed(range(depth)))
    elif args.strategy=='ablation':
        scores=[]
        for i in range(depth): install([i]);scores.append(loss(cal)-base)
        order=np.argsort(scores).tolist()
    else:
        acc=np.zeros(depth); install([])
        with torch.inference_mode():
            for x in cal:
                # Hook each block's true residual input/output; last HF hidden state may be normalized.
                handles=[]
                for i,b in enumerate(m.model.layers):
                    def hook(mod,ins,out,i=i):
                        z=out[0] if isinstance(out,tuple) else out; acc[i]+=(1-F.cosine_similarity(ins[0].float(),z.float(),dim=-1)).mean().item()
                    handles.append(b.register_forward_hook(hook))
                try:m(x[None],use_cache=False)
                finally:
                    for h in handles:h.remove()
        order=np.argsort(acc).tolist()
    results=[]
    for k in args.counts:
        install(order[:k]); nll=loss(test);results.append({'removed':order[:k],'nll':nll,'ppl':float(np.exp(nll)),'forward_ms':measure(),'active_parameters':sum(p.numel() for p in m.parameters())})
        print(results[-1],flush=True)
    install([]); Path('hf_results.json').write_text(json.dumps({'model':args.model,'strategy':args.strategy,'device':args.device,'length':args.length,'test_windows':len(test),'results':results},indent=2))
if __name__=='__main__':main()
