import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
from pathlib import Path
ROOT=Path(__file__).parent/'figures'
def graph(name,title,nodes,edges,subtitle='',squares=()):
    fig,ax=plt.subplots(figsize=(8,3.8)); ax.set(xlim=(0,10),ylim=(0,5)); ax.axis('off'); ax.set_title(title,fontsize=17,pad=12)
    for a,b,d in edges:
        x,y=nodes[a];u,v=nodes[b]
        ax.annotate('',(u,v),(x,y),arrowprops=dict(arrowstyle='->' if d else '-',shrinkA=24,shrinkB=24,lw=1.8,color='#52667d'))
    for n,(x,y) in nodes.items():
        p=FancyBboxPatch((x-.65,y-.37),1.3,.74,boxstyle='round,pad=.12',fc='#f4e3cc',ec='#9a6a35',lw=1.5) if n in squares else Circle((x,y),.54,fc='#e4eef8',ec='#37638c',lw=1.5)
        ax.add_patch(p);ax.text(x,y,n,ha='center',va='center',fontsize=11)
    fig.text(.5,.03,subtitle,ha='center',fontsize=10);fig.savefig(ROOT/f'{name}.png',dpi=180,bbox_inches='tight');plt.close(fig)
graph('bayes','Bayesian network',{'Battery':(2,4),'Starter':(8,4),'Engine':(5,2),'Click':(2,1)},[('Battery','Engine',1),('Starter','Engine',1),('Battery','Click',1)],'Each node has a conditional probability distribution.')
graph('relay','A relay race is a Markov chain',{'Alice':(2,2.5),'Bob':(5,2.5),'Carol':(8,2.5)},[('Alice','Bob',1),('Bob','Carol',1)],'Given Bob, Alice supplies no additional information about Carol under the model.')
graph('factor','Factor graph',{'A':(1.5,3.5),'B':(5,3.5),'C':(8.5,3.5),'f(A,B)':(3.25,1.5),'g(B,C)':(6.75,1.5)},[('A','f(A,B)',0),('B','f(A,B)',0),('B','g(B,C)',0),('C','g(B,C)',0)],'Circles are variables; boxes are factors.',('f(A,B)','g(B,C)'))
graph('moral','Moralizing a collider',{'A':(2.5,3.7),'B':(7.5,3.7),'C':(5,1.3)},[('A','B',0),('A','C',0),('B','C',0)],'Connect co-parents before removing directions; the marginal independence is no longer encoded.')
graph('chord','Triangulating a four-cycle',{'A':(2.5,4),'B':(7.5,4),'C':(7.5,1),'D':(2.5,1)},[('A','B',0),('B','C',0),('C','D',0),('D','A',0),('A','C',0)],'A fill-in chord permits a perfect elimination ordering.')
graph('latent','One hidden cause explains multiple observations',{'H':(5,4),'Sensor 1':(2,1.4),'Sensor 2':(8,1.4)},[('H','Sensor 1',1),('H','Sensor 2',1)],'Conditionally independent sensors can be marginally dependent.')
graph('rbm','Restricted Boltzmann machine', {**{f'h{i}':(2+2*i,3.7) for i in range(4)},**{f'v{i}':(1+1.6*i,1.2) for i in range(6)}},[(f'h{i}',f'v{j}',0) for i in range(4) for j in range(6)],'No within-layer edges. Each layer can be sampled in parallel conditional on the other.')
graph('diffusion','Reverse diffusion: a directed latent-variable chain',{'Noise':(1.3,2.5),'x(T−1)':(3.8,2.5),'x(1)':(6.3,2.5),'Image':(8.8,2.5)},[('Noise','x(T−1)',1),('x(T−1)','x(1)',1),('x(1)','Image',1)],'Intermediate steps abbreviated; a neural network parameterizes reverse transitions.')
graph('circuit','A mixture of independent distributions',{'Sum':(5,4.4),'Prod 1':(2.6,2.8),'Prod 2':(7.4,2.8),'A1':(1.2,1),'B1':(3.8,1),'A2':(6.2,1),'B2':(8.8,1)},[('Sum','Prod 1',1),('Sum','Prod 2',1),('Prod 1','A1',1),('Prod 1','B1',1),('Prod 2','A2',1),('Prod 2','B2',1)],'Equal scopes at sums, disjoint scopes at products: marginalize by replacing missing leaves with 1.')
fig,ax=plt.subplots(figsize=(9,4));ax.axis('off');ax.set_title('Three elementary d-separation patterns',fontsize=17)
for y,arrows,label in [( .8,('→','→'),'Chain: observing B blocks the path'),(.5,('←','→'),'Fork: observing B blocks the path'),(.2,('→','←'),'Collider: observing B or a descendant opens the path')]:
    ax.text(.5,y,'A   '+arrows[0]+'   B   '+arrows[1]+'   C',ha='center',fontsize=20,transform=ax.transAxes);ax.text(.5,y-.1,label,ha='center',fontsize=11,transform=ax.transAxes)
fig.savefig(ROOT/'dseparation.png',dpi=180,bbox_inches='tight');plt.close(fig)
