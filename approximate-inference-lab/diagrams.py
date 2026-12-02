from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.stats import norm
P=Path(__file__).parent/'figures'; P.mkdir(exist_ok=True)
blue='#235c91'; green='#168477'; orange='#c16a37'; ink='#172b43'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':ink,'text.color':ink,'axes.titleweight':'bold'})
def save(fig,name):
 fig.savefig(P/(name+'.png'),dpi=170,bbox_inches='tight',pad_inches=.25,facecolor=fig.get_facecolor()); plt.close(fig)
def flow(name,title,rows,edges,foot):
 fig,ax=plt.subplots(figsize=(10,5.2)); ax.set(xlim=(0,10),ylim=(0,5)); ax.axis('off'); ax.set_title(title,pad=18,fontsize=20)
 for x,y,t,c in rows:
  ax.add_patch(FancyBboxPatch((x-1.25,y-.36),2.5,.72,boxstyle='round,pad=.06,rounding_size=.12',fc=c+'16',ec=c,lw=1.6)); ax.text(x,y,t,ha='center',va='center',fontsize=11)
 for a,b in edges:
  x,y,_,_=rows[a]; u,v,_,_=rows[b]; dx=u-x; dy=v-y; scale=min(1.31/abs(dx) if dx else 1e6,.42/abs(dy) if dy else 1e6); ax.annotate('',(u-dx*scale,v-dy*scale),(x+dx*scale,y+dy*scale),arrowprops=dict(arrowstyle='-|>',color='#64748b',lw=1.7))
 ax.text(5,.12,foot,ha='center',fontsize=10,color='#475569'); save(fig,name)
flow('inference','Learning hidden causes',[(2,3.7,'Hidden state z',blue),(8,3.7,'Observed data x',green),(5,1.6,'Posterior p(z | x)',orange)],[(0,1),(1,2),(0,2)],'The model specifies generation; inference estimates hidden causes given evidence.')
flow('collider','Explaining away',[(2.5,3.8,'Spilled water',blue),(7.5,3.8,'Leaking pipe',blue),(5,2,'Wet floor\n(observed)',green)],[(0,2),(1,2)],'Conditioning on a shared consequence can create dependence between causes.')
flow('em_cycle','Expectation maximization',[(2.5,3.7,'Current parameters',blue),(7.5,3.7,'E-step\nInfer responsibilities',orange),(7.5,1.6,'M-step\nImprove parameters',green),(2.5,1.6,'Updated parameters',blue)],[(0,1),(1,2),(2,3),(3,0)],'Exact E-step + improving M-step: observed-data likelihood cannot decrease.')
flow('amortized','Amortized inference',[(2,3.8,'Observation A',blue),(2,2.5,'Observation B',blue),(2,1.2,'Observation C',blue),(5,2.5,'Shared encoder',orange),(8,3.8,'Posterior A',green),(8,2.5,'Posterior B',green),(8,1.2,'Posterior C',green)],[(0,3),(1,3),(2,3),(3,4),(3,5),(3,6)],'Pay the training cost once; reuse the inference mapping across observations.')
flow('lista','Unrolling sparse inference',[(1.5,3.4,'Input x',blue),(5,3.4,'Update h₁',orange),(8.5,3.4,'Update h₂',orange),(8.5,1.6,'Update h₃',orange),(5,1.6,'Sparse code',green)],[(0,1),(1,2),(2,3),(3,4)],'Each learned stage refines the code; the input can be reused at every stage.')
flow('vae','Variational autoencoder',[(1.5,3.5,'Observation x',blue),(5,3.5,'Encoder: μ, log σ²',blue),(8.5,3.5,'Noise ε ~ N(0,I)',orange),(5,1.9,'z = μ + σ ⊙ ε',orange),(8.5,1.9,'Decoder p(x | z)',green)],[(0,1),(1,3),(2,3),(3,4)],'Optimize reconstruction likelihood and KL regularization together.')
flow('sbi','Simulation-based inference',[(1.5,3.6,'Sample θ',blue),(5,3.6,'Simulator',orange),(8.5,3.6,'Synthetic x',blue),(5,1.5,'Train q(θ | x)',green)],[(0,1),(1,2),(2,3),(0,3)],'Training uses known parameter–observation pairs; no explicit likelihood needed for basic NPE.')
fig,ax=plt.subplots(figsize=(9,4.5)); n=np.arange(1,101); ax.plot(n,n*np.log10(2),color=blue,lw=3); ax.scatter([10,40,100],np.array([10,40,100])*np.log10(2),color=orange); ax.set(xlabel='Binary latent variables',ylabel='log₁₀(number of configurations)',title='The exponential cost of enumeration'); ax.grid(alpha=.2); save(fig,'scaling')
fig,ax=plt.subplots(figsize=(9,4.5)); ax.bar(['Initial q','Improved q','Exact posterior'],[1,2.5,4],color=[orange,blue,green]); ax.axhline(4,color=ink,ls='--',label='Log evidence (schematic)'); ax.set(ylabel='Relative ELBO (illustrative)',title='The ELBO gap equals reverse KL at fixed θ'); ax.legend(frameon=False); save(fig,'elbo')
x=np.linspace(-7,7,500); p=.5*norm.pdf(x,-3,.65)+.5*norm.pdf(x,3,.65); fig,axs=plt.subplots(1,2,figsize=(10,4));
for ax,q,t in zip(axs,[norm.pdf(x,0,np.sqrt(9+.65**2)),norm.pdf(x,-3,.65)],['Forward KL: mass-covering example','Reverse KL: mode-seeking example']):
 ax.plot(x,p,color=blue,lw=2,label='Target'); ax.plot(x,q,color=orange,ls='--',lw=2,label='Illustrative q'); ax.set_title(t,fontsize=12); ax.set_xlabel('z'); ax.legend(frameon=False,fontsize=9)
save(fig,'kl')
fig,ax=plt.subplots(figsize=(9,4)); h=np.zeros(16); h[[1,6,12]]=[2,-1.5,1]; ax.bar(np.arange(16),h,color=green); ax.set(xlabel='Dictionary atom',ylabel='Coefficient',title='Sparse representation: only three active atoms'); ax.axhline(0,color=ink,lw=.8); save(fig,'sparse')
fig,ax=plt.subplots(figsize=(8,4.5)); x=np.linspace(-3,3,300); ax.plot(x,x,ls='--',color='#94a3b8',label='Identity');
for t,c in [(.5,blue),(1,green),(1.5,orange)]: ax.plot(x,np.sign(x)*np.maximum(abs(x)-t,0),lw=2,label=f'τ = {t}',color=c)
ax.set(xlabel='Input',ylabel='Output',title='Soft thresholding'); ax.legend(frameon=False); save(fig,'threshold')
fig,axs=plt.subplots(1,2,figsize=(9,4)); pos=np.c_[np.cos(np.arange(5)*2*np.pi/5),np.sin(np.arange(5)*2*np.pi/5)];
for k,ax in enumerate(axs):
 if k==0:
  for i in range(5):
   for j in range(i): ax.plot(pos[[i,j],0],pos[[i,j],1],color='#94a3b8',lw=1.5)
 ax.scatter(*pos.T,s=650,color=blue if k==0 else green,zorder=3)
 for i,(a,b) in enumerate(pos): ax.text(a,b,str(i+1),color='white',ha='center',va='center',zorder=4)
 ax.set(xlim=(-1.4,1.4),ylim=(-1.4,1.4),aspect='equal',title=['Dependent posterior','Mean-field factors'][k]); ax.axis('off')
save(fig,'meanfield')
fig,ax=plt.subplots(figsize=(9,4.5)); r=np.linspace(0,.99,200); ax.plot(r,np.ones_like(r),color=blue,lw=2,label='True marginal variance'); ax.plot(r,1-r*r,color=orange,lw=3,label='Optimal reverse-KL mean field'); ax.scatter([.99],[.0199],color=orange,zorder=4); ax.annotate('0.0199 at ρ = 0.99',(.99,.0199),(.53,.22),arrowprops={'arrowstyle':'->'}); ax.set(xlabel='Correlation ρ',ylabel='Marginal variance',title='Independence can erase uncertainty'); ax.legend(frameon=False); save(fig,'variance')
rng=np.random.default_rng(18); z=rng.normal(size=(700,2)); y=np.c_[z[:,0],z[:,1]*.4+z[:,0]**2*.7]; fig,axs=plt.subplots(1,2,figsize=(9,4));
for ax,a,t in zip(axs,[z,y],['Gaussian base','Invertible nonlinear transform']): ax.scatter(*a.T,s=5,alpha=.4,color=blue); ax.set_title(t); ax.set(xlabel='Coordinate 1',ylabel='Coordinate 2');
save(fig,'flow')
fig=plt.figure(figsize=(12,6),facecolor='#112238'); ax=fig.add_axes([.04,.15,.43,.72]); ax.set_facecolor('#112238'); t=np.linspace(-3,3,350); X,Y=np.meshgrid(t,t); g=np.stack([X,Y],-1)
for C,c in [(np.array([[1,.99],[.99,1]]),'#80b9ef'),(np.eye(2)*.0199,'#ffb77d')]: ax.contour(X,Y,np.einsum('...i,ij,...j->...',g,np.linalg.inv(C),g),levels=[2.3,6.18,11.83],colors=c,linewidths=2)
ax.scatter([0],[0],color='white',s=18); ax.set_aspect('equal'); ax.axis('off'); fig.text(.53,.75,'RIGHT MEAN.',color='white',fontsize=29,weight='bold'); fig.text(.53,.61,'WRONG UNCERTAINTY.',color='#ffb77d',fontsize=23,weight='bold'); fig.text(.53,.35,'98.01%',color='white',fontsize=66,weight='bold'); fig.text(.53,.25,'MARGINAL VARIANCE LOST',color='#a7c9e5',fontsize=15); fig.text(.5,.075,'APPROXIMATE INFERENCE  •  ANALYTICAL GAUSSIAN EXAMPLE (ρ = 0.99)',ha='center',color='#b3cbe1',fontsize=12); save(fig,'cover')
