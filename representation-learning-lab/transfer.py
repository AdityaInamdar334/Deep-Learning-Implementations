"""Controlled toy transfer: color shortcuts and compositional zero-shot retrieval."""
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

def shapes(n, correlation, rng):
    # Shape identity and color are independently controllable factors.
    y=rng.integers(0,2,n)
    c=np.where(rng.random(n)<correlation,y,1-y)
    yy,xx=np.mgrid[:16,:16]; X=[]
    for shape,color in zip(y,c):
        cx,cy=rng.uniform(6,9,2); r=rng.uniform(3.5,5)
        mask=((xx-cx)**2+(yy-cy)**2<=r*r) if shape==0 else ((abs(xx-cx)<=r)&(abs(yy-cy)<=r))
        image=np.zeros((16,16,2));image[:,:,color]=mask
        X.append(np.clip(image+rng.normal(0,.03,image.shape),0,1))
    return np.array(X),y,c

def main():
    rng=np.random.default_rng(42); X,y,_=shapes(1200,.98,rng); T,t,_=shapes(600,.02,rng)
    # This is deliberately engineered invariance, not a learned SSL result.
    def rgb(x):return x.reshape(len(x),-1)
    def gray(x):return x.sum(-1).reshape(len(x),-1)
    def geometry(x):
        m=x.sum(-1)>.5
        area=m.sum((1,2)); widths=m.any(1).sum(1); heights=m.any(2).sum(1)
        return (area/np.maximum(widths*heights,1))[:,None]
    results={}
    for name,rep in [('raw_channels',rgb),('color_invariant',gray),('shape_descriptor',geometry)]:
        clf=LogisticRegression(max_iter=2000).fit(rep(X),y)
        results[name]={'train_accuracy':float(clf.score(rep(X),y)), 'reversed_test_accuracy':float(clf.score(rep(T),t))}
    # Compositional task descriptors: analytical alignment, no trained model.
    # A symbolic one-hot code cannot express a shared attribute by itself.
    attrs=np.array([[s,c] for s in [-1,1] for c in [-1,1]])
    # Fit image-to-attribute linear map on three combinations, test fourth.
    A=np.array([[2.,.4],[-.3,1.5]])
    obs=attrs@A.T; train=np.arange(3); test=3
    W=np.linalg.lstsq(obs[train],attrs[train],rcond=None)[0]
    pred=obs[test]@W
    results['zero_shot_toy']={'held_out_attributes':attrs[test].tolist(),'predicted_attributes':pred.tolist(),'nearest_descriptor':attrs[np.argmin(((attrs-pred)**2).sum(1))].tolist()}
    Path('outputs').mkdir(exist_ok=True);Path('outputs/transfer.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
if __name__=='__main__':main()
