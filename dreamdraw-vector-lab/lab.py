"""Small, deterministic experiments in path representation; no trained DreamDraw model."""
import argparse, csv, gzip, json
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from scipy.optimize import linear_sum_assignment
from PIL import Image, ImageDraw

def sample_shape(rng, kind, n=64):
    """Synthetic closed contours, centered and scaled; aligned phase convention."""
    a=np.linspace(0,2*np.pi,n,endpoint=False)
    if kind==0: # ellipse
        x=np.cos(a); y=rng.uniform(.28,1)*np.sin(a)
    elif kind==1: # star-like radial curve
        r=1+rng.uniform(.1,.45)*np.cos(rng.integers(3,9)*a)
        x=r*np.cos(a); y=r*np.sin(a)
    elif kind==2: # superellipse
        p=rng.uniform(.35,1.5)
        x=np.sign(np.cos(a))*abs(np.cos(a))**p
        y=np.sign(np.sin(a))*abs(np.sin(a))**p
    else: # asymmetric harmonic curve
        r=1+rng.uniform(.1,.35)*np.cos(3*a+rng.uniform(0,6))+rng.uniform(.02,.16)*np.sin(7*a)
        x=r*np.cos(a); y=r*np.sin(a)
    p=np.column_stack([x,y]); p-=p.mean(0); p/=np.max(np.linalg.norm(p,axis=1))
    # Approximate equi-arclength sampling using the closed polyline.
    closed=np.vstack([p,p[0]]); ds=np.linalg.norm(np.diff(closed,axis=0),axis=1)
    s=np.r_[0,ds.cumsum()]; q=np.linspace(0,s[-1],n,endpoint=False)
    return np.column_stack([np.interp(q,s,closed[:,j]) for j in range(2)])

def dataset(seed, n):
    rng=np.random.default_rng(seed); kinds=np.arange(n)%4
    return np.stack([sample_shape(rng,k) for k in kinds]),kinds

def fit_codec(train):
    x=train.reshape(len(train),-1); mu=x.mean(0)
    _,_,B=np.linalg.svd(x-mu,full_matrices=False)
    return mu,B

def reconstruct(data,mu,B,k):
    x=data.reshape(len(data),-1)
    return (((x-mu)@B[:k].T)@B[:k]+mu).reshape(data.shape)

def mask(p,size=96):
    image=Image.new('1',(size,size)); d=ImageDraw.Draw(image)
    d.polygon([tuple((v+1.2)/2.4*(size-1)) for v in p],fill=1)
    return np.asarray(image,dtype=bool)

def iou(a,b):
    x,y=mask(a),mask(b); return (x&y).sum()/max(1,(x|y).sum())

def match(noise,data):
    cost=((noise[:,None,:]-data[None,:,:])**2).sum(-1)
    i,j=linear_sum_assignment(cost)
    return data[j[np.argsort(i)]]

def mean_sq(a,b): return float(np.mean((a-b)**2))

def scene():
    # Each tuple holds depth, path points, fill. Simple original geometric composition.
    return [
      (0,[(35,210),(285,210),(285,35),(35,35)],'#dcebe9'),
      (1,[(50,210),(130,72),(220,210)],'#175d65'),
      (2,[(130,210),(220,95),(282,210)],'#218d86'),
      (3,[(190,62),(202,50),(219,48),(234,57),(239,72),(234,87),(218,94),(203,91),(192,80)],'#e6a755'),
      (4,[(35,210),(285,210),(285,245),(35,245)],'#173b49')]
def export_svg(paths):
    root=ET.Element('svg',{'xmlns':'http://www.w3.org/2000/svg','viewBox':'0 0 320 280'})
    for depth,points,color in sorted(paths, key=lambda r:r[0]):
        path='M '+' L '.join(f'{x:.3f} {y:.3f}' for x,y in points)+' Z'
        ET.SubElement(root,'path',{'id':f'layer-{depth}','d':path,'fill':color})
    return ET.tostring(root,encoding='unicode')

def main(out):
    out.mkdir(parents=True,exist_ok=True); fit,_=dataset(42,1600); test,kinds=dataset(43,400)
    mu,B=fit_codec(fit); codec=[]
    for k in [2,4,8,16,32,64]:
        recon=reconstruct(test,mu,B,k)
        for label in ['all',0,1,2,3]:
            sel=np.ones(len(test),dtype=bool) if label=='all' else kinds==label
            scores=[iou(a,b) for a,b in zip(test[sel],recon[sel])]
            codec.append(dict(components=k,kind=label,rmse=float(np.sqrt(mean_sq(test[sel],recon[sel]))),mean_iou=float(np.mean(scores))))
    rng=np.random.default_rng(123); rows=[]
    # Two-dimensional synthetic path centers with local mean clusters; all normalized.
    for n in [8,16,32,64]:
        for trial in range(100):
            # Path attributes: center, log-scale, RGB, depth, and eight abstract shape coordinates.
            data=rng.normal(size=(n,15))
            data[:,0]+=rng.choice([-1,1],n)
            noise=rng.normal(size=data.shape)
            shuffled=data[rng.permutation(n)]
            matched=match(noise,data)
            rows.append(dict(paths=n,trial=trial,random_mse=mean_sq(noise,shuffled),matched_mse=mean_sq(noise,matched)))
    for name,items in [('codec.csv',codec),('assignment.csv',rows)]:
        with (out/name).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(items[0]));writer.writeheader();writer.writerows(items)
    originals=scene(); changed=[(d,p,'#c05734' if d==3 else c) for d,p,c in originals]
    raw=export_svg(originals); shuffled=export_svg([originals[i] for i in rng.permutation(len(originals))])
    (out/'original.svg').write_text(raw);(out/'edited.svg').write_text(export_svg(changed))
    summary={'training_contours':len(fit),'test_contours':len(test),'codec_all':[r for r in codec if r['kind']=='all'],
      'matching':[{ 'paths':n,'random_mse':float(np.mean([r['random_mse'] for r in rows if r['paths']==n])),'matched_mse':float(np.mean([r['matched_mse'] for r in rows if r['paths']==n]))} for n in [8,16,32,64]],
      'shuffled_svg_identical':shuffled==raw,'svg_bytes':len(raw.encode()),'gzip_bytes':len(gzip.compress(raw.encode()))}
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('results'));a=p.parse_args();main(a.out)
