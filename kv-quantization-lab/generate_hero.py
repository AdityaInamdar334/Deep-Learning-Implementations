"""Original schematic animation based on measured synthetic results."""
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from pathlib import Path
import argparse
p=argparse.ArgumentParser()
p.add_argument("--out",type=Path,default=Path("KV-Quantization-Same-Four-Bits-Hero.gif"))
a=p.parse_args()
W,H=1440,810
F=Path('/usr/share/fonts/truetype/dejavu')
def ft(n,b=False,mono=False):return ImageFont.truetype(str(F/('DejaVuSansMono.ttf' if mono else ('DejaVuSans-Bold.ttf' if b else 'DejaVuSans.ttf'))),n)
f13=ft(13,mono=True);f15=ft(15,mono=True);f16=ft(16);f18=ft(18);f24=ft(24,True);f29=ft(29,True);f36=ft(36,True);f48=ft(48,True);f58=ft(58,True);f64=ft(64,True)
C=(234,245,251);M=(169,189,206);G=(85,232,205);O=(255,163,115);B=(100,167,214);L=(42,64,80)
def txt(d,x,y,s,f,c):d.text((x,y),s,font=f,fill=c)
def center(d,x,y,s,f,c):
    l,t,r,b=d.textbbox((0,0),s,font=f);txt(d,x-(r-l)/2,y,s,f,c)
def box(d,xy,c,edge=None,r=12,w=1):d.rounded_rectangle(xy,r,fill=c,outline=edge,width=w)
xx,yy=np.meshgrid(np.linspace(0,1,W),np.linspace(0,1,H))
r=np.exp(-((xx-.81)**2+(yy-.43)**2)/.28)
img=Image.fromarray(np.stack([9+4*r,13+14*r,22+18*r],axis=-1).astype(np.uint8))
d=ImageDraw.Draw(img)
txt(d,68,40,'LLM MEMORY  /  KV CACHE QUANTIZATION',f16,G)
txt(d,64,83,'Same 4 bits. Same memory.',f58,C)
txt(d,64,154,'3.90× less attention error.',f58,C)
txt(d,69,226,'Controlled synthetic attention · outlier workload · 10 seeds · 32-element groups',f16,M)

rng=np.random.default_rng(42)
K=np.abs(rng.normal(size=(9,12)));K[:,::4]*=6
V=np.abs(rng.normal(size=(9,12)));V[::3,:]*=6

def matrix(x,y,data):
    step=15;size=12
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            intensity=min(1,float(data[i,j])/6)
            color=tuple(int(v+(w-v)*intensity) for v,w in zip((20,41,56),(126,190,230)))
            box(d,(x+j*step,y+i*step,x+j*step+size,y+i*step+size),color,None,r=2)
    return x,y,step,size

def panel(x,late):
    y=270
    box(d,(x,y,x+642,y+367),(13,25,37),L,r=14)
    accent=G if late else O
    txt(d,x+23,y+16,'ASYMMETRIC GROUPING' if late else 'SAME GROUPING FOR K AND V',f24,accent)
    txt(d,x+23,y+56,'Shared precision and group count',f16,M)
    x1=x+61;x2=x+365;gy=y+121
    txt(d,x1,gy-29,'KEYS',f15,C);txt(d,x2,gy-29,'VALUES',f15,C)
    m1=matrix(x1,gy,K);m2=matrix(x2,gy,V)
    txt(d,x1,gy+143,'Across tokens' if late else 'Within token',f15,accent)
    txt(d,x2,gy+143,'Within token',f15,accent)
    txt(d,x+23,y+298,'RELATIVE OUTPUT L2 ERROR',f13,M)
    txt(d,x+20,y+318,'13.48%' if late else '52.60%',f36,accent)
    txt(d,x+358,y+325,'48 KiB stored',f18,C)
    return m1,m2
l1,l2=panel(68,False)
r1,r2=panel(730,True)
box(d,(68,653,1372,760),(12,28,41),(50,88,97),r=13)
txt(d,89,669,'PACKED 4-BIT CODES',f15,M);txt(d,89,705,'32 KiB',f29,C)
txt(d,390,689,'+',f29,M);txt(d,447,669,'GROUP METADATA',f15,M);txt(d,447,705,'16 KiB',f29,C)
txt(d,751,689,'=',f29,M);txt(d,809,669,'TOTAL BUFFER STORAGE',f15,M);txt(d,809,704,'48 KiB',f29,G)
txt(d,1120,674,'SAME BYTES',f24,G);txt(d,1120,713,'Different error',f16,M)
txt(d,69,777,'Schematic matrices; measured synthetic output error, not model accuracy or GPU speed. FP16 comparison payload = 128 KiB.',f13,(131,153,170))
frames=[]
for i in range(55):
    f=img.copy();dr=ImageDraw.Draw(f);phase=i/55
    for (x,y,s,b),orientation,accent in [(l1,'row',O),(l2,'row',O),(r1,'col',G),(r2,'row',G)]:
        if orientation=='row':
            row=int(phase*9)%9
            dr.rounded_rectangle((x-3,y+row*s-3,x+11*s+b+3,y+row*s+b+3),radius=4,outline=accent,width=3)
        else:
            col=int(phase*12)%12
            dr.rounded_rectangle((x+col*s-3,y-3,x+col*s+b+3,y+8*s+b+3),radius=4,outline=accent,width=3)
    frames.append(f)
pal=frames[12].quantize(colors=210,method=Image.Quantize.MEDIANCUT)
frames=[x.quantize(palette=pal,dither=Image.Dither.NONE) for x in frames]
frames[0].save(a.out,save_all=True,append_images=frames[1:],duration=90,loop=0,optimize=True,disposal=1)
frames[21].convert('RGB').save('/tmp/kvquant-hero-preview.png')
print(a.out)
