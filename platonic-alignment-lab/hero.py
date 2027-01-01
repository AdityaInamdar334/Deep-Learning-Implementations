"""Render an animated research graphic from recorded synthetic measurements."""
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
import json, numpy as np
W,H=1440,810
DARK="#17283e"; MUTED="#53687e"; LINE="#dce5ec"; BLUE="#1765b4"; TEAL="#008475"; AMBER="#be641d"; PALE="#f6f9fc"
font="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"; bold="/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
data=json.loads(Path("results/results.json").read_text())
widths=list(map(int,data["null"]))
null=np.array([np.mean(data["null"][str(w)],axis=0) for w in widths])
cluster=np.mean(data["clusters"]["False"],axis=0)
def frame(k):
    im=Image.new("RGB",(W,H),"white"); d=ImageDraw.Draw(im)
    def text(x,y,s,size=24,c=DARK,b=False,anchor=None):
        d.text((x,y),s,font=ImageFont.truetype(bold if b else font,size),fill=c,anchor=anchor)
    def rr(box,fill,outline=None,r=18,wd=1):d.rounded_rectangle(box,radius=r,fill=fill,outline=outline,width=wd)
    text(64,42,"When similar representations are not the same",43,DARK,True)
    text(66,101,"Two synthetic experiments reveal the limits of a single alignment score.",25,MUTED)
    d.line((64,147,1376,147),fill=LINE,width=2)
    rr((64,177,699,723),PALE,LINE)
    rr((741,177,1376,723),PALE,LINE)
    text(88,199,"Independent random features",26,DARK,True)
    text(88,242,"Raw CKA rises even though no signal is shared.",19,MUTED)
    text(765,199,"Shared classes, private details",26,DARK,True)
    text(765,242,"A learned map retrieves categories, not instances.",19,MUTED)
    x0,y0,x1,y1=150,599,664,337
    for val in [0,.25,.5,.75,1]:
        y=y0-val*(y0-y1)
        d.line((x0,y,x1,y),fill=LINE,width=1)
        text(x0-12,y,f"{val:.2g}",16,MUTED,anchor="rm")
    for i,w in enumerate(widths):
        x=x0+i*(x1-x0)/4; text(x,y0+25,str(w),15,MUTED,anchor="mm")
    text((x0+x1)//2,y0+58,"Embedding width",17,MUTED,anchor="mm")
    text(x0,y1-16,"CKA",17,MUTED,anchor="ls")
    for j,c in [(1,AMBER),(0,BLUE)]:
        points=[(x0+i*(x1-x0)/4,y0-null[i,j]*(y0-y1)) for i in range(k+1)]
        if len(points)>1:d.line(points,fill=c,width=5 if j==1 else 2)
        for x,y in points:d.ellipse((x-4,y-4,x+4,y+4),fill=c if j==0 else "white",outline=c,width=2)
    d.line((95,681,125,681),fill=BLUE,width=3);text(136,671,"Observed",18,MUTED)
    d.line((300,681,330,681),fill=AMBER,width=4);text(341,671,"Shuffled baseline",18,MUTED)
    text(668,275,f"{null[k,0]:.3f}",37,BLUE,True,anchor="ra")
    text(668,316,f"null: {null[k,1]:.3f}",16,AMBER,False,"ra")
    text(766,291,"Held-out retrieval",23,DARK,True)
    for i,(label,v,c) in enumerate([("Correct category",cluster[2],TEAL),("Exact instance",cluster[3],AMBER)]):
        y=360+i*132; text(766,y,label,22,DARK,True); text(1347,y,f"{100*v:.2f}%" if i else f"{100*v:.0f}%",29,c,True,"ra")
        rr((766,y+41,1348,y+67),"#e5ebf0",r=8)
        rr((766,y+41,766+max(3,582*v),y+67),c,r=8)
    text(766,645,"Same category ≠ same observation",22,DARK,True)
    text(766,679,"256 held-out examples per seed",17,MUTED)
    text(65,764,"Measured NumPy experiments • 3 seeds • no trained neural networks",18,MUTED)
    return im
frames=[frame(i) for i in range(5)]
frames[0].save("/mnt/data/Platonic-Representation-Hero.gif",save_all=True,append_images=frames[1:],duration=[900,800,800,800,2200],loop=0,optimize=True)
frames[-1].save("/tmp/platonic-hero-preview.png")
