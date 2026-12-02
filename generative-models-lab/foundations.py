"""Small exact discrete models and a stochastic-gradient demonstration."""
import torch,itertools
import torch.nn.functional as F

def states(n): return torch.tensor(list(itertools.product([0.,1.],repeat=n)))
def rbm(seed=0):
 torch.manual_seed(seed); v=states(6); w=torch.nn.Parameter(torch.randn(6,4)*.1); b=torch.nn.Parameter(torch.zeros(6)); c=torch.nn.Parameter(torch.zeros(4)); opt=torch.optim.Adam([w,b,c],lr=.03)
 x=(torch.arange(6)%2).float().repeat(4000,1); x=(x+torch.randint(2,(4000,1)))%2; x=(x+(torch.rand_like(x)<.08))%2; train,test=x[:3000],x[3000:]
 def score(x): return x@b+F.softplus(x@w+c).sum(1)
 for _ in range(200):
  opt.zero_grad(); loss=score(v).logsumexp(0)-score(train).mean(); loss.backward(); opt.step()
 with torch.no_grad():
  nll=score(v).logsumexp(0)-score(test).mean(); p=train.mean(0).clamp(1e-6,1-1e-6); baseline=-(test*p.log()+(1-test)*(1-p).log()).sum(1).mean()
  print('RBM exact test NLL',float(nll),'independent baseline',float(baseline))
  print('Normalization',float(score(v).softmax(0).sum()))

def reinforce():
 torch.manual_seed(0); p=.3; y=(torch.rand(100000)<p).float(); score=y-p; raw=y*score; centered=(y-(1-p))*score
 print('Exact logit derivative',p*(1-p),'raw mean/std',float(raw.mean()),float(raw.std()),'baseline mean/std',float(centered.mean()),float(centered.std()))
if __name__=='__main__': torch.set_num_threads(1); rbm(); reinforce()
