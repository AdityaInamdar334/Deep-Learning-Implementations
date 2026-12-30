"""CPU toy experiment: local reach, shared convolution and parameter budgets.
No ImageNet data, ConvNeXt, attention, or pretrained models."""
import argparse, csv, json
from pathlib import Path
import numpy as np

SIZE=13
CENTER=SIZE//2
VARIANTS={"single":(1,(0,)), "shared3":(1,(0,0,0)), "independent3":(3,(0,1,2))}

def data(n,seed):
    if n%2: raise ValueError("n must be even")
    rng=np.random.default_rng(seed)
    x=np.zeros((n,SIZE,SIZE),dtype=np.float64)
    y=np.repeat([0.,1.],n//2)
    rng.shuffle(y)
    for i,label in enumerate(y):
        r=int(rng.choice([2,3] if label else [4,5]))
        ring=[(dy,dx) for dy in range(-r,r+1) for dx in range(-r,r+1)
              if max(abs(dy),abs(dx))==r]
        dy,dx=ring[rng.integers(len(ring))]
        x[i,CENTER+dy,CENTER+dx]=1.
    return x,y

def corr(x,k):
    p=np.pad(x,((0,0),(1,1),(1,1)))
    h,w=x.shape[1:]
    out=np.zeros_like(x)
    for i in range(3):
        for j in range(3):
            out+=k[i,j]*p[:,i:i+h,j:j+w]
    return out

def corr_backward(x,k,g):
    p=np.pad(x,((0,0),(1,1),(1,1)))
    gx=np.zeros_like(p)
    gk=np.zeros_like(k)
    h,w=x.shape[1:]
    for i in range(3):
        for j in range(3):
            gk[i,j]=np.sum(g*p[:,i:i+h,j:j+w])
            gx[:,i:i+h,j:j+w]+=k[i,j]*g
    return gx[:,1:-1,1:-1],gk

def forward(x,p,order):
    states=[x]
    for index in order:
        states.append(corr(states[-1],p[index]))
    center=states[-1][:,CENTER,CENTER]
    z=p[-1,0,0]*center+p[-1,0,1]
    return z,states,center

def loss_grad(x,y,p,order):
    z,states,center=forward(x,p,order)
    loss=np.mean(np.logaddexp(0,z)-y*z)
    prob=1/(1+np.exp(-np.clip(z,-50,50)))
    dz=(prob-y)/len(y)
    grad=np.zeros_like(p)
    grad[-1,0,0]=np.sum(dz*center)
    grad[-1,0,1]=np.sum(dz)
    g=np.zeros_like(states[-1])
    g[:,CENTER,CENTER]=dz*p[-1,0,0]
    for step in reversed(range(len(order))):
        i=order[step]
        g,gk=corr_backward(states[step],p[i],g)
        grad[i]+=gk   # repeated uses accumulate into the same kernel
    return float(loss),grad

def train(variant,seed,epochs=18):
    n_k,order=VARIANTS[variant]
    rng=np.random.default_rng(seed)
    # Same initialization distribution, distinct draws for untied kernels.
    # Separate RNG ensures the minibatch order remains identical.
    init_rng=np.random.default_rng(seed+123)
    p=np.zeros((n_k+1,3,3));p[:n_k]=init_rng.uniform(.30,.40,(n_k,3,3))
    p[-1,0,0]=1.;p[-1,0,1]=0.
    train_x,train_y=data(768,seed+100)
    test_x,test_y=data(400,seed+10000)
    m=np.zeros_like(p);v=np.zeros_like(p);t=0
    for _ in range(epochs):
        order_ids=rng.permutation(len(train_y))
        for start in range(0,len(train_y),64):
            ids=order_ids[start:start+64]
            _,g=loss_grad(train_x[ids],train_y[ids],p,order)
            t+=1;m=.9*m+.1*g;v=.999*v+.001*g*g
            p-=.02*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
    z,_,_=forward(test_x,p,order)
    accuracy=float(np.mean((z>=0)==test_y))
    return dict(variant=variant,seed=seed,epochs=epochs,train=768,test=400,
                parameters=n_k*9+2,executions=len(order),
                conv_macs=SIZE*SIZE*9*len(order),
                accuracy=accuracy,loss=float(np.mean(np.logaddexp(0,z)-test_y*z)),
                kernels=p[:n_k].tolist(),readout=p[-1,0,:2].tolist())

def impulse_support(passes):
    x=np.zeros((1,SIZE,SIZE));x[:,CENTER,CENTER]=1.
    k=np.ones((3,3))
    for _ in range(passes):x=corr(x,k)
    return int(np.count_nonzero(x)),x[0]

def stage_costs():
    out=[]
    for i,(s,c,d,r) in enumerate(zip([56,28,14,7],[96,192,384,768],[3,3,3,1],[1,1,3,3]),1):
        p=8*c*c+65*c
        mac=s*s*(8*c*c+49*c)
        out.append(dict(stage=i,grid=s,width=c,distinct=d,passes=r,executions=d*r,
                        block_parameters=p,block_macs=mac,shared_parameters=d*p,
                        independent_parameters=d*r*p,stage_macs=d*r*mac))
    return out

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("results"))
    parser.add_argument("--epochs",type=int,default=18)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for variant in VARIANTS:
        for seed in (42,43,44):
            row=train(variant,seed,args.epochs);rows.append(row)
            print(variant,seed,row["accuracy"],row["loss"],flush=True)
    summary={name:dict(mean_accuracy=float(np.mean([r["accuracy"] for r in rows if r["variant"]==name])),
                       std_accuracy=float(np.std([r["accuracy"] for r in rows if r["variant"]==name])),
                       parameters=next(r["parameters"] for r in rows if r["variant"]==name),
                       conv_macs=next(r["conv_macs"] for r in rows if r["variant"]==name))
             for name in VARIANTS}
    reach=[dict(passes=i,nonzero_cells=impulse_support(i)[0]) for i in range(7)]
    report=dict(summary=summary,runs=rows,receptive_field=reach,block_costs=stage_costs(),
                settings=dict(size=SIZE,epochs=args.epochs,train=768,test=400,seeds=[42,43,44],
                              optimizer="Adam",learning_rate=.02,batch_size=64))
    (args.out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    with (args.out/"runs.csv").open("w",newline="") as f:
        keys=["variant","seed","epochs","train","test","parameters","executions","conv_macs","accuracy","loss"]
        w=csv.DictWriter(f,fieldnames=keys,extrasaction="ignore");w.writeheader();w.writerows(rows)
    print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
