"""Generate schematic loop. Requires Pillow and numpy."""
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from pathlib import Path
import math
import argparse
p=argparse.ArgumentParser()
p.add_argument("--out",type=Path,default=Path("Prefix-Cache-One-Token-Hero.gif"))
args=p.parse_args()
W,H=1440,810
FONT=Path('/usr/share/fonts/truetype/dejavu')
def ft(n,b=False,mono=False):
    return ImageFont.truetype(str(FONT/('DejaVuSansMono.ttf' if mono else ('DejaVuSans-Bold.ttf' if b else 'DejaVuSans.ttf'))),n)
f13=ft(13,mono=True);f15=ft(15,mono=True);f17=ft(17);f20=ft(20,True);f25=ft(25,True);f35=ft(35,True);f48=ft(48,True);f59=ft(59,True);f71=ft(70,True)
C=(229,242,250); M=(169,189,205); RED=(255,169,122); GREEN=(88,234,204); GRID=(22,37,51)
def text(d,x,y,s,f,c):d.text((x,y),s,font=f,fill=c)
def ct(d,x,y,s,f,c):
    left,top,right,bottom=d.textbbox((0,0),s,font=f)
    text(d,x-(right-left)/2,y,s,f,c)
def box(d,xy,fill,edge=None,r=9,w=1):d.rounded_rectangle(xy,r,fill=fill,outline=edge,width=w)

xx,yy=np.meshgrid(np.linspace(0,1,W),np.linspace(0,1,H))
rad=np.exp(-((xx-.78)**2+(yy-.53)**2)/.3)
a=np.stack([9+4*rad,13+13*rad,22+18*rad],axis=-1).astype(np.uint8)
base=Image.fromarray(a);d=ImageDraw.Draw(base)
for y in range(231,639,36):
    d.line((68,y,1372,y),fill=GRID,width=1)
for x in range(68,1372,36):
    d.line((x,231,x,640),fill=GRID,width=1)
text(d,69,46,'LLM SERVING  /  AUTOMATIC PREFIX CACHING',f17,GREEN)
text(d,65,90,'One token can break',f59,C)
text(d,65,157,'your LLM’s prompt cache.',f59,C)
text(d,70,234,'100 synthetic requests · 8,320 tokens per request · same token multiset, different order',f17,M)

def panel(x,title,subtitle,late):
    y=283;w=642;accent=GREEN if late else RED
    box(d,(x,y,x+w,y+355),(13,24,36),(47,72,86),r=16)
    text(d,x+22,y+20,title,f25,accent)
    text(d,x+22,y+60,subtitle,f17,M)
    # scheme: widths deliberately non-proportional. Chained cache compatibility across boxes.
    start=x+22; yb=y+118; bh=86
    blocks=[('64','SYSTEM',78),('8,128','DOCUMENT',313),('1','ID',59),('127','QUESTION',113)] if late else [('64','SYSTEM',78),('1','ID',59),('8,128','DOCUMENT',313),('127','QUESTION',113)]
    coords=[]
    for j,(num,label,bw) in enumerate(blocks):
        match=(j<2 if late else j==0)
        color=(84,210,181) if match else (234,153,110)
        fill=(18,63,60) if match else (53,34,35)
        box(d,(start,yb,start+bw,yb+bh),fill,color,r=8)
        ct(d,start+bw/2,yb+13,num,f25,color)
        ct(d,start+bw/2,yb+51,label,f13,C)
        coords.append((start,yb,start+bw,yb+bh,match))
        start+=bw+6
    # Under-sequence markers
    preend=coords[1][2] if late else coords[0][2]
    liney=yb+102
    d.line((x+22,liney,preend,liney),fill=GREEN,width=3)
    d.line((preend+7,liney,coords[-1][2],liney),fill=RED,width=3)
    text(d,x+22,liney+11,'REUSED PREFIX',f13,GREEN)
    text(d,x+344,liney+11,'FRESH PREFILL',f13,RED)
    text(d,x+22,y+261,'CACHE REUSE',f15,M)
    text(d,x+19,y+279,'97.48%' if late else '0.76%',f48,accent)
    # small efficiency strip
    bx=x+257;by=y+295;bw=356
    box(d,(bx,by,bx+bw,by+23),(48,34,34),(87,67,63),r=8)
    val=.974769 if late else .007615
    d.rounded_rectangle((bx,by,bx+max(3,bw*val),by+23),radius=7,fill=GREEN)
    return coords
a1=panel(68,'PERSONALIZED TOKEN EARLY','Identical document follows a changed history',False)
a2=panel(730,'PERSONALIZED TOKEN LATE','The complete shared prefix remains reusable',True)
box(d,(68,656,1372,763),(12,28,41),(49,86,94),r=12)
text(d,87,676,'FRESH PREFILL POSITIONS',f15,M)
text(d,88,704,'825,664',f35,RED)
text(d,430,699,'→',f35,M)
text(d,522,704,'20,992',f35,GREEN)
text(d,936,676,'39.33× FEWER POSITIONS',f25,GREEN)
text(d,936,719,'Not a measured latency speedup',f15,M)
text(d,70,779,'Deterministic block-cache simulation · 16-token blocks · 2,048-block capacity · Schematic lengths',f13,(131,153,171))
frames=[]
for i in range(55):
    frame=base.copy();f=ImageDraw.Draw(frame)
    t=i/55; phase=t*4
    for coords in (a1,a2):
        j=int(phase)%4;fraction=phase-int(phase)
        x,y,x2,y2,match=coords[j]
        accent=GREEN if match else RED
        pulse=math.sin(math.pi*fraction)
        if pulse>.05:
            f.rounded_rectangle((x-2,y-2,x2+2,y2+2),radius=9,outline=accent,width=3)
            pos=x+12+(x2-x-24)*fraction
            f.ellipse((pos-4,y+4,pos+4,y+12),fill=accent)
    frames.append(frame)
palette=frames[10].quantize(colors=220,method=Image.Quantize.MEDIANCUT)
frames=[f.quantize(palette=palette,dither=Image.Dither.NONE) for f in frames]
frames[0].save(args.out,save_all=True,append_images=frames[1:],duration=90,loop=0,optimize=True,disposal=1)
frames[16].convert('RGB').save('/tmp/prefix-hero-preview.png')
print(args.out)
