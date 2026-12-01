"""Static conceptual diagrams for the Markdown article."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
R=Path(__file__).parent/'figures'
def flow(name,title,rows):
    fig,ax=plt.subplots(figsize=(10, max(2.8,len(rows)*1.25))); ax.set(xlim=(0,10),ylim=(0,len(rows)*1.25)); ax.axis('off'); ax.set_title(title,fontsize=16,pad=15)
    for i,row in enumerate(rows):
        y=(len(rows)-i-1)*1.25+.2; w=min(8.8/len(row),4.7); centers=[5+(j-(len(row)-1)/2)*(9/len(row)) for j in range(len(row))]
        for c,label in zip(centers,row):
            ax.add_patch(FancyBboxPatch((c-w/2,y),w,.7,boxstyle='round,pad=.07',facecolor='#e8eff6',edgecolor='#37648a')); ax.text(c,y+.35,label,ha='center',va='center',fontsize=10)
        if i<len(rows)-1:
            for c in centers: ax.annotate('',xy=(5,y-.15),xytext=(c,y),arrowprops={'arrowstyle':'->','color':'#68788a','lw':1.2})
    fig.tight_layout(); fig.savefig(R/name,dpi=180,bbox_inches='tight'); plt.close(fig)
flow('encoder.png','A representation is an interface between data and tasks',[['Raw observations'],['Learned encoder'],['Latent representation'],['Classification','Retrieval','Control']])
flow('pretraining.png','Greedy layer-wise pretraining',[['Train layer 1 on raw input'],['Freeze layer 1; train layer 2'],['Freeze layers 1–2; train layer 3'],['Attach task head; optionally fine-tune all layers']])
flow('contrastive.png','Contrastive learning: two views, shared encoder',[['Original observation'],['Augmented view A','Augmented view B'],['Shared encoder + projection head'],['Positive agreement; separate other samples']])
flow('clip.png','Image–text alignment',[['Image','Caption'],['Visual encoder','Text encoder'],['Normalized embeddings'],['Match paired representations in both directions']])
flow('jepa.png','Predict representations rather than pixels',[['Visible context','Target observation'],['Context encoder','Target encoder'],['Predict target embedding from context'],['Compare prediction to target embedding']])
flow('transfer.png','Two ways to share representations',[['Shared input encoder'],['Task head A','Task head B'],['Alternative: distinct input encoders'],['Shared downstream decoder']])
flow('causal.png','Latent factors generate observations',[['Object identity','Pose','Lighting','Background'],['Observed image'],['Learned encoder'],['Task-relevant factors (desired, not guaranteed)']])

# Explicit architectures: separate branches should not appear to share raw inputs.
def layout(name,title,nodes,edges,figsize=(10,4.8)):
    fig,ax=plt.subplots(figsize=figsize); ax.set(xlim=(0,10),ylim=(0,6)); ax.axis('off'); ax.set_title(title,fontsize=16,pad=10)
    for label,(x,y,w,h) in nodes.items():
        ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=.06',facecolor='#edf3f8',edgecolor='#37648a',linewidth=1.3)); ax.text(x,y,label,ha='center',va='center',fontsize=10)
    for a,b in edges:
        x,y,w,h=nodes[a]; xx,yy,ww,hh=nodes[b]
        ax.annotate('',xy=(xx,yy+hh/2),xytext=(x,y-h/2),arrowprops={'arrowstyle':'->','color':'#68788a','lw':1.3,'shrinkA':2,'shrinkB':2})
    fig.tight_layout(); fig.savefig(R/name,dpi=180,bbox_inches='tight'); plt.close(fig)
layout('transfer.png','Share the part of the model where the task structure overlaps',{'Common input':(2.5,5.1,3,.65),'Shared encoder':(2.5,3.75,3,.65),'Head A':(1.2,2.1,2,.65),'Head B':(3.8,2.1,2,.65),'Input A':(6.2,5.1,2.15,.65),'Input B':(8.8,5.1,2.15,.65),'Encoder A':(6.2,3.75,2.15,.65),'Encoder B':(8.8,3.75,2.15,.65),'Shared decoder':(7.5,2.1,3.5,.65)},[('Common input','Shared encoder'),('Shared encoder','Head A'),('Shared encoder','Head B'),('Input A','Encoder A'),('Input B','Encoder B'),('Encoder A','Shared decoder'),('Encoder B','Shared decoder')])
layout('clip.png','Contrastive image–text alignment',{'Image':(2.5,5.2,3,.65),'Caption':(7.5,5.2,3,.65),'Image encoder':(2.5,3.9,3,.65),'Text encoder':(7.5,3.9,3,.65),'Image embedding':(2.5,2.6,3,.65),'Text embedding':(7.5,2.6,3,.65),'Bidirectional matching loss':(5,.9,5,.7)},[('Image','Image encoder'),('Caption','Text encoder'),('Image encoder','Image embedding'),('Text encoder','Text embedding'),('Image embedding','Bidirectional matching loss'),('Text embedding','Bidirectional matching loss')])
layout('jepa.png','Joint-embedding predictive architecture (schematic)',{'Visible context':(2.5,5.2,3,.65),'Target observation':(7.5,5.2,3,.65),'Context encoder':(2.5,3.9,3,.65),'Target encoder':(7.5,3.9,3,.65),'Predict target embedding':(2.5,2.6,3.5,.65),'Target embedding':(7.5,2.6,3.5,.65),'Prediction loss in latent space':(5,.9,5,.7)},[('Visible context','Context encoder'),('Target observation','Target encoder'),('Context encoder','Predict target embedding'),('Target encoder','Target embedding'),('Predict target embedding','Prediction loss in latent space'),('Target embedding','Prediction loss in latent space')])
# Analytic geometry; no training results implied.
import numpy as np
fig,axes=plt.subplots(1,2,figsize=(9,3.7)); x=np.array([[0,0],[0,1],[1,0],[1,1]]); y=np.array([0,1,1,0]); c=['#37648a','#d97836']
for k in [0,1]:
    axes[0].scatter(x[y==k,0],x[y==k,1],s=100,c=c[k],label=f'Class {k}'); axes[1].scatter(np.abs(x[y==k,0]-x[y==k,1]),[-.05,.05],s=100,c=c[k])
axes[0].set(xlabel='x1',ylabel='x2',title='Original XOR coordinates',xlim=(-.2,1.2),ylim=(-.2,1.2)); axes[0].legend(); axes[1].axvline(.5,ls='--',c='gray'); axes[1].set(xlabel='|x1 − x2|',title='After a nonlinear transformation',xlim=(-.2,1.2),ylim=(-.2,.2),yticks=[]); fig.tight_layout(); fig.savefig(R/'xor.png',dpi=180); plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4.5)); xx=np.linspace(-4,4,401); yy=np.linspace(-3,3,301); X,Y=np.meshgrid(xx,yy); a=X>-.5; b=Y>.5*X+.6; c=Y>-.7*X-.4; code=4*a.astype(int)+2*b.astype(int)+c.astype(int); ax.contourf(X,Y,code,levels=np.arange(-.5,8.5,1),cmap='tab20',alpha=.35); ax.axvline(-.5,c='black'); ax.plot(xx,.5*xx+.6,c='black'); ax.plot(xx,-.7*xx-.4,c='black'); ax.set(xlim=(-4,4),ylim=(-3,3),xlabel='x1',ylabel='x2',title='Three threshold features partition the plane into seven regions')
for k in np.unique(code):
    # pick an interior point furthest from boundaries for a legible label
    dist=np.minimum.reduce([abs(X+.5),abs(Y-.5*X-.6),abs(Y+.7*X+.4),4-abs(X),3-abs(Y)]); d=np.where(code==k,dist,-1); i,j=np.unravel_index(np.argmax(d),d.shape); ax.text(X[i,j],Y[i,j],f'{k:03b}',ha='center',va='center',fontsize=11,fontweight='bold')
fig.tight_layout(); fig.savefig(R/'hyperplanes.png',dpi=180); plt.close(fig)
fig,ax=plt.subplots(figsize=(8,3.6)); x=np.linspace(-5,5,500); dens=[np.exp(-.5*((x-m)/.45)**2)/(.45*np.sqrt(2*np.pi)) for m in [-2.5,0,2.5]]
for k,d in enumerate(dens): ax.plot(x,d/3,label=f'Component {k+1}'); ax.fill_between(x,0,d/3,alpha=.15)
ax.set(xlabel='Observation',ylabel='Weighted density',title='Unlabeled data helps if class identity matches mixture structure'); ax.legend(); fig.tight_layout(); fig.savefig(R/'mixture.png',dpi=180); plt.close(fig)
fig,ax=plt.subplots(figsize=(8,3.6)); rng=np.random.default_rng(3); t=np.linspace(-3,3,200); ax.scatter(t+.07*rng.normal(size=200),np.sin(t)+.07*rng.normal(size=200),s=11,alpha=.5,label='observations'); ax.plot(t,np.sin(t),lw=2,label='underlying curve'); ax.set(xlabel='Ambient coordinate 1',ylabel='Ambient coordinate 2',title='Data can concentrate near a lower-dimensional manifold'); ax.legend(); fig.tight_layout(); fig.savefig(R/'manifold.png',dpi=180); plt.close(fig)
