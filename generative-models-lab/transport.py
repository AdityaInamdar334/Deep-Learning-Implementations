"""Compare independent endpoint regression and teacher-coupled regression.
Educational distillation, not MeanFlow. CPU only.
"""
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from lab import data, net, Flow, metrics
import matplotlib.pyplot as plt
ROOT=Path(__file__).parent

@torch.no_grad()
def integrate(model,z,steps=40,method='euler'):
    if steps < 1 or method not in ('euler','heun'): raise ValueError('Invalid solver')
    x=z.clone(); dt=1/steps
    for i in range(steps):
        t=x.new_full((len(x),1),i*dt)
        a=model.v(torch.cat((x,t),1))
        if method=='heun':
            b=model.v(torch.cat((x+dt*a,t+dt),1))
            a=(a+b)/2
        x=x+dt*a
    return x

def run(steps=1000):
    torch.set_num_threads(1); records=[]
    for seed in range(3):
        torch.manual_seed(seed+1000); train=data(12000); ref=data(2048)
        torch.manual_seed(seed); teacher=Flow(); opt=torch.optim.Adam(teacher.parameters(),lr=.001)
        for _ in range(steps):
            opt.zero_grad(); loss=teacher.loss(train[torch.randint(len(train),(128,))]); loss.backward(); opt.step()
        z=torch.randn(12000,2); targets=integrate(teacher,z)
        torch.manual_seed(seed+9000); test_z=torch.randn_like(ref)
        outputs={'reference':ref,'teacher_40':integrate(teacher,test_z)}
        for method,n in [('euler',1),('euler',4),('euler',10),('heun',2),('heun',5),('heun',20)]:
            outputs[f'{method}_{n}']=integrate(teacher,test_z,n,method)
        for name in ['independent','distilled']:
            torch.manual_seed(seed+50); student=net(2,2); opt=torch.optim.Adam(student.parameters(),lr=.001)
            for _ in range(steps):
                idx=torch.randint(len(z),(128,)); target=targets[idx] if name=='distilled' else train[torch.randint(len(train),(128,))]
                opt.zero_grad(); loss=F.mse_loss(student(z[idx]),target); loss.backward(); opt.step()
            with torch.no_grad(): outputs[name]=student(test_z)
        for name,y in outputs.items():
            if name!='reference': records.append(dict(seed=seed,method=name,**metrics(y,ref)))
        if seed==0:
            fig,axes=plt.subplots(1,4,figsize=(13,3.5))
            for ax,name in zip(axes,['reference','teacher_40','independent','distilled']):
                ax.scatter(*outputs[name].numpy().T,s=4,alpha=.35); ax.set(title=name,xlim=(-3.3,3.3),ylim=(-3.3,3.3),aspect='equal')
            fig.tight_layout(); fig.savefig(ROOT/'figures/transport.png',dpi=170); plt.close(fig)
    (ROOT/'transport_results.json').write_text(json.dumps(records,indent=2))
    for name in dict.fromkeys(r['method'] for r in records):
        a=[r['sliced_w1'] for r in records if r['method']==name]; print(name, sum(a)/len(a))
if __name__=='__main__': run()
