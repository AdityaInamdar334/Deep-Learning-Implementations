"""Original animated memory-pool schematic. Requires NumPy, Pillow and DejaVu."""
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import math
from pathlib import Path
import argparse
p=argparse.ArgumentParser()
p.add_argument("--out",type=Path,default=Path("PagedAttention-Fragmentation-Hero.gif"))
a=p.parse_args()
W,H=1440,810
F=Path('/usr/share/fonts/truetype/dejavu')
def ft(n,b=False,mono=False):return ImageFont.truetype(str(F/('DejaVuSansMono.ttf' if mono else ('DejaVuSans-Bold.ttf' if b else 'DejaVuSans.ttf'))),n)
f13=ft(13,mono=True);f15=ft(15,mono=True);f16=ft(16);f18=ft(18);f24=ft(24,True);f29=ft(29,True);f33=ft(33,True);f40=ft(40,True);f53=ft(53,True);f61=ft(61,True)
C=(237,246,251);M=(169,187,204);O=(255,165,119);G=(82,232,205);B=(110,170,223);L=(42,64,81)
def txt(d,x,y,s,f,c):d.text((x,y),s,font=f,fill=c)
def center(d,x,y,s,f,c):
    l,t,r,b=d.textbbox((0,0),s,font=f);txt(d,x-(r-l)/2,y,s,f,c)
def box(d,xy,c,edge=None,r=12,w=1):d.rounded_rectangle(xy,r,fill=c,outline=edge,width=w)
xx,yy=np.meshgrid(np.linspace(0,1,W),np.linspace(0,1,H))
rad=np.exp(-((xx-.81)**2+(yy-.45)**2)/.3)
img=Image.fromarray(np.stack([9+4*rad,13+14*rad,22+19*rad],axis=-1).astype(np.uint8))
d=ImageDraw.Draw(img)
txt(d,68,42,'LLM MEMORY MANAGEMENT / PAGEDATTENTION',f16,G)
txt(d,64,86,'24 MiB free. A request for',f61,C)
txt(d,64,158,'18 MiB still fails.',f61,C)
txt(d,69,231,'Analytical Qwen2.5-0.5B KV payload · 4,096 token slots · 16-token allocation blocks',f16,M)
X=92;step=28;bw=24
def panel(y,late):
    box(d,(68,y,1372,y+153),(13,25,38),L,r=14)
    accent=G if late else O
    txt(d,91,y+13,'PAGED ALLOCATION' if late else 'CONTIGUOUS ALLOCATION',f24,accent)
    square_y=y+54
    # 32 groups of eight allocation blocks each (128 token positions per cell).
    cells=[]
    for i in range(32):
        x=X+i*step; e=(8<=i<16 or 24<=i<28)
        if i<8 or 16<=i<24:
            fill=(31,60,89);edge=(84,138,185)
        elif e and late:
            fill=(18,74,68);edge=(84,211,184)
        else:
            fill=(19,29,40);edge=(76,97,117)
        box(d,(x,square_y,x+bw,square_y+33),fill,edge,r=4)
        if late and e:cells.append((x,square_y,x+bw,square_y+33))
    label_y=y+101
    groups=[(0,8,'A · 1,024',B),(8,16,'E · 1,024' if late else 'FREE · 1,024',G if late else M),
            (16,24,'C · 1,024',B)]
    groups += [(24,28,'E · 512',G),(28,32,'FREE · 512',M)] if late else [(24,32,'FREE · 1,024',M)]
    for lo,hi,s,c in groups:
        center(d,X+(lo+hi-1)*step/2+bw/2,label_y,s,f13,c)
    d.line((1011,y+18,1011,y+135),fill=L,width=1)
    txt(d,1030,y+14,'REQUEST E: 1,536 POSITIONS',f13,M)
    txt(d,1030,y+40,'ADMITTED' if late else 'REJECTED',f33,accent)
    txt(d,1030,y+89,'96 free blocks allocated' if late else 'Largest hole: 1,024 slots',f15,M)
    txt(d,1030,y+115,'512 slots remain free' if late else 'Aggregate free: 2,048 slots',f15,M)
    return cells
panel(271,False)
cells=panel(442,True)
box(d,(68,617,1372,761),(12,28,41),(51,89,99),r=13)
txt(d,90,634,'LONG REQUESTS ADMITTED  /  20,000 SYNTHETIC ARRIVALS',f15,M)
txt(d,90,670,'26.16%',f40,O);txt(d,91,725,'First-fit',f16,M)
txt(d,354,682,'→',f29,M)
txt(d,434,670,'42.32%',f40,G);txt(d,436,725,'Paged',f16,M)
txt(d,807,652,'ZERO',f40,G)
txt(d,808,704,'External-fragmentation rejections',f18,C)
txt(d,70,779,'Allocation simulation and analytical memory sizes, not measured VRAM or inference throughput. Each cell represents 128 slots.',f13,(131,152,170))
frames=[]
for i in range(55):
    f=img.copy();dr=ImageDraw.Draw(f)
    phase=i/55
    idx=int(phase*len(cells))%len(cells)
    for j in range(3):
        x,y,x2,y2=cells[(idx+j)%len(cells)]
        dr.rounded_rectangle((x,y,x2,y2),radius=4,fill=(68,183,163),outline=G)
    # First-fit scan: highlight isolated hole groups without implying success.
    left=8 if phase<.5 else 24
    x0=X+left*step
    dr.rounded_rectangle((x0-3,271+51,x0+7*step+bw+3,271+90),radius=5,outline=O,width=2)
    frames.append(f)
pal=frames[15].quantize(colors=210,method=Image.Quantize.MEDIANCUT)
frames=[f.quantize(palette=pal,dither=Image.Dither.NONE) for f in frames]
frames[0].save(a.out,save_all=True,append_images=frames[1:],duration=90,loop=0,optimize=True,disposal=1)
frames[22].convert('RGB').save('/tmp/paged-hero-preview.png')
print(a.out)
