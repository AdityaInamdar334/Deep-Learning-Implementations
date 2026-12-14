import json, random
from pathlib import Path
from reportlab.pdfgen import canvas
from PIL import Image, ImageFilter
import fitz
root=Path('dataset'); root.mkdir(exist_ok=True)
records=[]
for i in range(10):
    rng=random.Random(i)
    amounts=[rng.randint(10,999) for _ in range(4)]
    lines=[f'Invoice reference INV-{1000+i}', 'Service Amount']+[f'{name} {a}.00' for name,a in zip(['Storage','Compute','Support','Network'],amounts)]+[f'Total {sum(amounts)}.00']
    p=root/f'{i:02d}_digital.pdf'; c=canvas.Canvas(str(p),pagesize=(612,792)); c.setFont('Helvetica',14)
    for j,line in enumerate(lines):
        y=730-j*34
        if 1<=j<=5:
            a,b=line.rsplit(' ',1); c.drawString(65,y,a); c.drawString(350,y,b); c.line(55,y-8,490,y-8)
        else: c.drawString(65,y,line)
    c.save()
    for kind in ['digital','scan','degraded']:
        target=root/f'{i:02d}_{kind}.pdf'
        if kind!='digital':
            with fitz.open(p) as doc: pix=doc[0].get_pixmap(dpi=180 if kind=='scan' else 85)
            im=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
            if kind=='degraded': im=im.rotate(1.5,fillcolor='white').filter(ImageFilter.GaussianBlur(.65))
            im.save(target,'PDF',resolution=180 if kind=='scan' else 85)
        records.append(dict(file=str(target),kind=kind,reference='\n'.join(lines),fields=[lines[0],*lines[2:]],pages=1))
Path('manifest.json').write_text(json.dumps(records,indent=2))
