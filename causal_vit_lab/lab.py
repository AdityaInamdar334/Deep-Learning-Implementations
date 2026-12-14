import argparse, json, time, random
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

class ViT(nn.Module):
    def __init__(self, causal=False, dim=128):
        super().__init__(); self.causal=causal
        self.patch=nn.Conv2d(3,dim,4,4); self.pos=nn.Parameter(torch.randn(1,65,dim)*.02); self.cls=nn.Parameter(torch.zeros(1,1,dim))
        self.blocks=nn.ModuleList([nn.TransformerEncoderLayer(dim,4,dim*4,dropout=.1,batch_first=True,norm_first=True,activation='gelu') for _ in range(4)])
        self.head=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,10))
    def forward(self,x,n=64):
        h=self.patch(x).flatten(2).transpose(1,2)[:,:n]+self.pos[:,:n]
        h=torch.cat([h,self.cls.expand(x.shape[0],-1,-1)+self.pos[:,64:]],1)
        mask=torch.ones(n+1,n+1,device=x.device,dtype=torch.bool).triu(1) if self.causal else None
        for block in self.blocks: h=block(h,src_mask=mask)
        return self.head(h[:,-1])

def main():
    from torchvision import datasets, transforms
    p=argparse.ArgumentParser(); p.add_argument('--epochs',type=int,default=20); p.add_argument('--seed',type=int,default=42); p.add_argument('--batch',type=int,default=128); p.add_argument('--device',default='cuda'); p.add_argument('--limit',type=int,default=0); p.add_argument('--out',default='results'); p.add_argument('--workers',type=int,default=2); a=p.parse_args()
    device=torch.device(a.device); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize((.4914,.4822,.4465),(.247,.243,.261))]); ds=datasets.CIFAR10('data',train=True,download=True,transform=transform); test=datasets.CIFAR10('data',train=False,download=True,transform=transform)
    train,val=random_split(ds,[45000,5000],generator=torch.Generator().manual_seed(2026))
    if a.limit:
        from torch.utils.data import Subset
        train=Subset(train,range(min(a.limit,len(train)))); val=Subset(val,range(min(a.limit,len(val)))); test=Subset(test,range(min(a.limit,len(test))))
    def loader(d,shuffle=False): return DataLoader(d,batch_size=a.batch,shuffle=shuffle,num_workers=a.workers,generator=torch.Generator().manual_seed(a.seed))
    def sync():
        if device.type=='cuda': torch.cuda.synchronize(device)
    @torch.no_grad()
    def evaluate(model,d,n):
        model.eval(); correct=total=0; loss=0.; sync(); start=time.perf_counter()
        for x,y in loader(d):
            x,y=x.to(device),y.to(device); z=model(x,n); correct+=(z.argmax(1)==y).sum().item(); total+=len(y); loss+=nn.functional.cross_entropy(z,y,reduction='sum').item()
        sync(); return dict(accuracy=correct/total,loss=loss/total,seconds=time.perf_counter()-start,examples=total)
    for mode in ['bidirectional','causal','causal_prefix']:
        torch.manual_seed(a.seed); rng=random.Random(a.seed); model=ViT(mode!='bidirectional').to(device); opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.05); tr=loader(train,True); history=[]; best=-1; path=out/f'{mode}_{a.seed}.pt'; tokens=0
        if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
        for epoch in range(a.epochs):
            model.train(); sync(); start=time.perf_counter(); total=0; loss_sum=0.
            for x,y in tr:
                x,y=x.to(device),y.to(device); n=rng.choice([16,32,48,64]) if mode=='causal_prefix' else 64; opt.zero_grad(set_to_none=True); loss=nn.functional.cross_entropy(model(x,n),y); loss.backward(); opt.step(); tokens+=len(y)*(n+1); total+=len(y); loss_sum+=loss.item()*len(y)
            sync(); elapsed=time.perf_counter()-start; v=evaluate(model,val,64); row=dict(epoch=epoch+1,train_loss=loss_sum/total,train_seconds=elapsed,val=v,training_tokens=tokens); history.append(row); print(mode,row,flush=True)
            if v['accuracy']>best: best=v['accuracy']; torch.save(model.state_dict(),path)
        peak=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None
        model.load_state_dict(torch.load(path,map_location=device,weights_only=True)); results={str(n):evaluate(model,test,n) for n in [16,32,48,64]}; record=dict(mode=mode,seed=a.seed,args=vars(a),parameters=sum(p.numel() for p in model.parameters()),history=history,test=results,peak_cuda_allocated_bytes=peak,torch_version=torch.__version__,gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None); (out/f'{mode}_{a.seed}.json').write_text(json.dumps(record,indent=2)); del model,opt
if __name__=='__main__': main()
