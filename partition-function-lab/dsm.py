"""Train a small noise-conditioned score network on a known Gaussian mixture.
CPU only. Evaluate against the analytic smoothed-mixture score on a fixed grid.
"""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import expit
ROOT=Path(__file__).parent

def true_score(x,sigma):
    var=.5**2+sigma**2
    right=expit(np.log(.25/.75)+6*x/var)
    return -(x-(-3+6*right))/var

def main():
    torch.set_num_threads(1); torch.manual_seed(42)
    net=nn.Sequential(nn.Linear(2,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,1))
    opt=torch.optim.Adam(net.parameters(),lr=.003)
    sigmas=torch.tensor([.25,.5,1.,2.,4.])
    for step in range(3000):
        clean=(torch.rand(256,1)<.25).float()*6-3+.5*torch.randn(256,1)
        sigma=sigmas[torch.randint(len(sigmas),(256,))].view(-1,1)
        eps=torch.randn_like(clean); noisy=clean+sigma*eps
        pred=net(torch.cat([noisy,sigma.log()],1))
        # Predict sigma times score for comparable target scale across noise levels.
        loss=(pred+eps).square().mean()
        opt.zero_grad();loss.backward();opt.step()
    x=np.linspace(-9,9,500); scores={}; fig,axes=plt.subplots(1,3,figsize=(12,3.6))
    for ax,s in zip(axes,[.5,2.,4.]):
        with torch.no_grad(): pred=net(torch.tensor(np.c_[x,np.full_like(x,np.log(s))],dtype=torch.float32)).numpy().ravel()/s
        target=true_score(x,s)
        scores[str(s)]={'grid_rmse':float(np.sqrt(np.mean((pred-target)**2)))}
        ax.plot(x,target,label='Analytic score');ax.plot(x,pred,'--',label='Learned score');ax.set_title(f'Noise std = {s}');ax.set_xlabel('x');ax.set_ylabel('Score');ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(ROOT/'figures/dsm.png',dpi=170);plt.close(fig)
    torch.save(net.state_dict(),ROOT/'results/dsm_weights.pt')
    (ROOT/'results/dsm.json').write_text(json.dumps(scores,indent=2));print(scores)
if __name__=='__main__':main()
