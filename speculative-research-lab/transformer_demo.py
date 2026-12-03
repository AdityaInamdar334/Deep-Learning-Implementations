"""Train two tiny causal transformers on the same synthetic language, then verify
multiple positions with one target invocation. CPU-only pedagogical experiment.
No KV cache: timings measure this implementation, not production inference."""
import json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
ROOT=Path(__file__).parent
torch.set_num_threads(1)
V=16; LENGTH=96
class Model(nn.Module):
    def __init__(self,width,layers):
        super().__init__();self.emb=nn.Embedding(V,width);self.pos=nn.Embedding(LENGTH,width)
        self.blocks=nn.TransformerEncoder(nn.TransformerEncoderLayer(width,4,width*2,dropout=0,batch_first=True),layers,enable_nested_tensor=False)
        self.head=nn.Linear(width,V)
    def forward(self,x):
        n=x.shape[1];mask=torch.ones(n,n,dtype=torch.bool,device=x.device).triu(1)
        return self.head(self.blocks(self.emb(x)+self.pos(torch.arange(n,device=x.device)),mask=mask,is_causal=True))
def corpus(n,seed):
    rng=np.random.default_rng(seed); x=rng.integers(0,V,(n,33))
    for i in range(2,33):
        predictable=(x[:,i-1]+x[:,i-2])%V
        x[:,i]=np.where(rng.random(n)<.94,predictable,x[:,i])
    return torch.from_numpy(x)
def train(m,data,steps,seed):
    g=torch.Generator().manual_seed(seed);opt=torch.optim.AdamW(m.parameters(),lr=.003)
    for _ in range(steps):
        x=data[torch.randint(len(data),(64,),generator=g)];opt.zero_grad(); loss=nn.functional.cross_entropy(m(x[:,:-1]).reshape(-1,V),x[:,1:].reshape(-1));loss.backward();opt.step()
    return m.eval()
@torch.inference_mode()
def loss(m,x):return nn.functional.cross_entropy(m(x[:,:-1]).reshape(-1,V),x[:,1:].reshape(-1)).item()
@torch.inference_mode()
def generate(target,draft,prefix,n,k):
    x=list(prefix);target_calls=draft_calls=accepted=proposed=0
    def logits(m,seq):return m(torch.tensor([seq]))[0]
    while len(x)<len(prefix)+n:
        k_now=min(k,len(prefix)+n-len(x)-1)
        guessed=[]
        for _ in range(k_now):guessed.append(int(logits(draft,x+guessed)[-1].argmax()));draft_calls+=1
        proposed+=k_now
        preds=logits(target,x+guessed)[len(x)-1:].argmax(-1).tolist();target_calls+=1
        for j,t in enumerate(guessed):
            if preds[j]!=t:x.append(preds[j]);break
            x.append(t);accepted+=1
        else:x.append(preds[-1])
    return x[len(prefix):],dict(target_calls=target_calls,draft_calls=draft_calls,accepted=accepted,proposed=proposed)
def main():
    torch.manual_seed(4);data=corpus(4096,31);held=corpus(256,32)
    target=train(Model(64,2),data,650,8);draft=train(Model(32,1),data,500,9)
    result={'target_params':sum(p.numel() for p in target.parameters()),'draft_params':sum(p.numel() for p in draft.parameters()),'target_heldout_nll':loss(target,held),'draft_heldout_nll':loss(draft,held),'prompts':32,'tokens_each':48,'methods':{}}
    base=None
    for k in (0,1,2,4,8):
        records=[];outputs=[];start=time.perf_counter()
        for x in held[:32]:
            y,r=generate(target,draft,x[:8].tolist(),48,k);outputs.append(y);records.append(r)
        seconds=time.perf_counter()-start
        if base is None:base=outputs
        result['methods'][str(k)]={key:sum(r[key] for r in records) for key in records[0]};result['methods'][str(k)].update(seconds=seconds,identical=outputs==base,tokens_per_second=32*48/seconds)
        assert outputs==base
    (ROOT/'transformer_results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
