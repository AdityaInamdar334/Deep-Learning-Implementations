from PIL import Image, ImageDraw, ImageFont
import numpy as np
import math
from pathlib import Path

W,H=1440,810
fontroot='/usr/share/fonts/truetype/dejavu'
def font(n,bold=False,mono=False):
    name='DejaVuSansMono.ttf' if mono else ('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')
    return ImageFont.truetype(str(Path(fontroot)/name),n)
f12=font(13,mono=True); f16=font(16,mono=True); f18=font(18); f20=font(20,True); f26=font(26,True); f32=font(32,True); f54=font(54,True); f68=font(59,True)
def txt(d,x,y,s,f,c):d.text((x,y),s,font=f,fill=c)
def center(d,x,y,s,f,c):
    l,t,r,b=d.textbbox((0,0),s,font=f)
    txt(d,x-(r-l)/2,y,s,f,c)
def rect(d,xy,fill,stroke=None,r=13,w=1):d.rounded_rectangle(xy,r,fill=fill,outline=stroke,width=w)
def arrow(d,x,y,end,c):
    d.line((x,y,end,y),fill=c,width=2)
    d.polygon([(end,y),(end-10,y-6),(end-10,y+6)],fill=c)
bg=Image.new('RGB',(W,H)); a=np.zeros((H,W,3),np.uint8)
X,Y=np.meshgrid(np.linspace(0,1,W),np.linspace(0,1,H))
g=np.exp(-((X-.83)**2+(Y-.52)**2)/.25)
for i,(base,inc) in enumerate([(9,3),(13,15),(23,19)]):a[:,:,i]=np.clip(base+g*inc,0,255)
bg=Image.fromarray(a)
d=ImageDraw.Draw(bg)
for x in range(64,1380,40):d.line((x,235,x,646),fill=(20,30,42),width=1)
for y in range(235,647,40): d.line((64,y,1376,y),fill=(20,30,42),width=1)
txt(d,68,51,'AUTOREGRESSIVE INFERENCE  /  KV CACHE',f18,(109,231,216))
txt(d,65,91,'Your LLM remembers.',f68,(242,246,252))
txt(d,65,160,'Its memory still has to be read.',f54,(242,246,252))
txt(d,70,231,'Qwen2.5-0.5B  •  One sequence  •  16-bit K/V tensor payload',f18,(173,191,205))
# Panels
def make_panel(x,y,width,title,sub,accent,large=False):
    rect(d,(x,y,x+width,y+361),(14,24,37),(48,65,80))
    txt(d,x+22,y+17,title,f26,accent)
    txt(d,x+22,y+58,sub,f18,(170,187,201))
    # query to K/V banks to output
    qx=x+30; qy=y+170
    rect(d,(qx,qy,qx+98,qy+80),(29,46,57),accent,r=10)
    center(d,qx+49,qy+13,'q',f32,accent);center(d,qx+49,qy+53,'NEW TOKEN',f12,(176,196,205))
    arrow(d,qx+101,qy+40,qx+145,accent)
    cachex=x+181; cachey=y+113
    rect(d,(cachex,cachey,cachex+258,cachey+195),(10,18,30),(51,74,85),r=11)
    txt(d,cachex+12,cachey+10,'KEY / VALUE CACHE',f16,(192,211,221))
    cells=[]
    cols=8;rows=5
    for j in range(rows):
        for i in range(cols):
            xx=cachex+12+i*29; yy=cachey+44+j*27
            on=large or (j==0 and i<2)
            fill=(22,75,77) if on and large else ((52,77,101) if on else (15,29,41))
            outline=(42,130,128) if on and large else ((100,142,175) if on else (32,49,65))
            rect(d,(xx,yy,xx+24,yy+21),fill,outline,r=3)
            if on:cells.append((xx,yy,xx+24,yy+21))
    arrow(d,cachex+262,qy+40,x+488,accent)
    rect(d,(x+491,qy,x+593,qy+80),(29,46,57),accent,r=10)
    center(d,x+542,qy+16,'Σ',f32,accent);center(d,x+542,qy+54,'ATTENTION',f12,(176,196,205))
    return cells
short=make_panel(68,278,642,'SHORT CONTEXT','256 tokens — compact stored state',(130,182,225))
long=make_panel(730,278,642,'LONG CONTEXT','32,768 tokens — 128× as much state',(87,231,208),True)
# metric footer
rect(d,(68,660,1372,762),(13,26,40),(52,83,91),r=12)
txt(d,89,676,'LOGICAL KV CACHE SIZE',f16,(179,195,211))
txt(d,89,708,'12 KiB per token',f26,(220,236,244))
txt(d,520,678,'3 MiB',f32,(130,182,225))
txt(d,520,722,'256 tokens',f16,(175,193,207))
txt(d,750,683,'→',f32,(180,207,211))
txt(d,950,678,'384 MiB',f32,(87,231,208))
txt(d,950,722,'32,768 tokens',f16,(175,193,207))
txt(d,72,775,'Analytical cache payload, not measured VRAM or inference latency. Cache blocks are schematic.',f12,(127,150,168))

frames=[]
for i in range(50):
    f=bg.copy(); p=ImageDraw.Draw(f)
    for cells,accent in [(short,(152,205,255)),(long,(81,244,211))]:
        n=len(cells)
        phase=i/50
        for k in range(min(n,4)):
            idx=(int(phase*n)+k)%n
            x,y,x2,y2=cells[idx]
            p.rounded_rectangle((x,y,x2,y2),radius=3,fill=accent,outline=(230,252,249))
    for x,accent in [(68,(152,205,255)),(730,(81,244,211))]:
        qx=x+30; yy=278+210
        for start,end in [(qx+103,qx+143),(x+445,x+486)]:
            px=start+(end-start)*(i/50)
            p.ellipse((px-4,yy-4,px+4,yy+4),fill=accent)
    frames.append(f)
# Generate one stable palette from background + representative frame.
pal=frames[10].quantize(colors=192,method=Image.Quantize.MEDIANCUT)
out=[f.quantize(palette=pal,dither=Image.Dither.NONE) for f in frames]
path='KV-Cache-Reading-Memory-Hero.gif'
out[0].save(path,save_all=True,append_images=out[1:],duration=100,loop=0,optimize=True,disposal=1)
out[10].convert('RGB').save('/tmp/kv_hero_preview.png')
print(path)
