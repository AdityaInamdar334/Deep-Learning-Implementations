"""Render an original silent, animated schematic with measured synthetic results."""
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import math,sys
W,H=1440,810
fontdir=Path("/usr/share/fonts/truetype/dejavu")
def font(size,bold=False,mono=False):
    name="DejaVuSansMono" if mono else "DejaVuSans"
    return ImageFont.truetype(str(fontdir/(name+("-Bold" if bold else "")+".ttf")),size)
def t(d,xy,s,size=24,color="#e6eef8",bold=False,mono=False,anchor=None):
    d.text(xy,s,font=font(size,bold,mono),fill=color,anchor=anchor)
def rr(d,b,fill,outline=None,r=16,width=1):
    d.rounded_rectangle(b,radius=r,fill=fill,outline=outline,width=width)
def bar(d,x,y,w,h,pct,color):
    rr(d,(x,y,x+w,y+h),"#273448",r=h//2)
    if pct>0:
        ww=max(3,round(w*pct))
        rr(d,(x,y,x+ww,y+h),color,r=min(h//2,ww//2))
BG="#0b1220"; PANEL="#111e2f"; LINE="#2b3b50"; SUB="#a9b8ca"
CYAN="#65dfd3"; GOLD="#f9c76d"; RED="#ff8a84"; GRAY="#42516a"; WHITE="#eef4ff"
def frame(i):
    im=Image.new("RGB",(W,H),BG);d=ImageDraw.Draw(im)
    for y in range(0,H,32):
        d.line((0,y,W,y),fill="#101b2a")
    for x in range(0,W,32):
        d.line((x,0,x,H),fill="#101b2a")
    t(d,(48,27),"KV CACHE / EVICTION",19,CYAN,True,True)
    t(d,(48,61),"2,048 tokens. Only 128 cache slots.",48,WHITE,True)
    t(d,(50,128),"The same budget, very different attention outcomes.",24,SUB)
    rr(d,(48,178,708,675),PANEL,LINE,r=24,width=2)
    rr(d,(732,178,1392,675),PANEL,LINE,r=24,width=2)
    t(d,(76,200),"01   NORMALIZATION",22,CYAN,True,True)
    t(d,(760,200),"02   HISTORICAL LOOKUP",22,GOLD,True,True)
    t(d,(76,245),"Four initial attention sinks",30,WHITE,True)
    t(d,(760,245),"Can selection predict the future?",27,WHITE,True)
    t(d,(76,290),"Full context  ·  schematic",18,SUB)
    t(d,(760,290),"64 selected old + 64 recent positions",18,SUB)
    # Original schematic: 44 evenly placed token glyphs, not proportional.
    xs=[80+j*13.9 for j in range(43)]
    pulse=(1+math.sin(i*2*math.pi/50))/2
    for j,x in enumerate(xs):
        c=GOLD if j<4 else CYAN if j>=35 else GRAY
        rr(d,(int(x),326,int(x+10),354),c,r=3)
    d.rounded_rectangle((76,320,137,359),radius=6,outline=(int(104+145*pulse),int(87+112*pulse),int(50+59*pulse)),width=2)
    t(d,(80,365),"initial 4",16,GOLD,True)
    t(d,(680,365),"recent",16,CYAN,True,anchor="ra")
    d.line((80,405,680,405),fill=LINE,width=2)
    # Arrows animate in the middle; data labels remain in every frame.
    t(d,(76,426),"Recent only",21,WHITE,True)
    t(d,(680,426),"541.26%",32,RED,True,anchor="ra")
    t(d,(76,461),"mean relative output error",17,SUB)
    bar(d,76,488,604,12,1,RED)
    t(d,(76,525),"First 4 + recent 124",21,WHITE,True)
    t(d,(680,525),"0.091%",32,CYAN,True,anchor="ra")
    t(d,(76,560),"mean relative output error",17,SUB)
    bar(d,76,587,604,12,.002,CYAN)
    t(d,(76,623),"Identical 128-position budgets",18,SUB,True)

    # Two key lookup outcomes for same frozen observation policy.
    for j in range(24):
        x=760+j*25
        c=GOLD if j in [1,4,6,9,11,14,16,18] else CYAN if j>=20 else GRAY
        rr(d,(x,326,x+18,354),c,r=4)
    # Show query cursor cycling over a historical key then a forgotten one.
    active=4 if i<25 else 12
    x=760+active*25+9
    d.line((x,313,x,325),fill=WHITE,width=3)
    d.polygon([(x-5,313),(x+5,313),(x,320)],fill=WHITE)
    t(d,(760,365),"selected history",16,GOLD,True)
    t(d,(1364,365),"recent",16,CYAN,True,anchor="ra")
    d.line((760,405,1364,405),fill=LINE,width=2)
    t(d,(760,426),"Recurrent old targets",21,WHITE,True)
    t(d,(1364,426),"100%",32,GOLD,True,anchor="ra")
    t(d,(760,461),"top-1 synthetic retrieval",17,SUB)
    bar(d,760,488,604,12,1,GOLD)
    t(d,(760,525),"Unseen old targets",21,WHITE,True)
    t(d,(1364,525),"0.21%",32,RED,True,anchor="ra")
    t(d,(760,560),"top-1 synthetic retrieval",17,SUB)
    bar(d,760,587,604,12,.0021,RED)
    t(d,(760,623),"Same frozen observation-based policy",18,SUB,True)
    rr(d,(48,704,1392,772),"#152438",LINE,r=15)
    t(d,(72,720),"16× fewer retained positions",25,WHITE,True)
    t(d,(1368,728),"Synthetic, single-head experiments · 10 seeds",19,SUB,anchor="ra")
    return im
if __name__=="__main__":
    out=Path(sys.argv[1] if len(sys.argv)>1 else "KV-Eviction-Which-Tokens-Hero.gif")
    frames=[frame(i).quantize(colors=96,method=Image.Quantize.MEDIANCUT) for i in range(50)]
    frames[0].save(out,save_all=True,append_images=frames[1:],duration=100,loop=0,optimize=True,disposal=1)
    frame(10).save(out.with_suffix(".preview.png"))
