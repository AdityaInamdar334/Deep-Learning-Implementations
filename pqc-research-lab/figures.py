import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import StrMethodFormatter
P=Path(__file__).resolve().parent; F=P/'figures'; F.mkdir(exist_ok=True)
r=json.loads((P/'results.json').read_text())
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160,'savefig.dpi':180})
def save(fig,name): fig.savefig(F/name,bbox_inches='tight',facecolor='white'); plt.close(fig)
fig,ax=plt.subplots(figsize=(9,4.3)); names=['RSA-3072 (PSS)','ML-DSA-44','ML-DSA-65','ML-DSA-87','SLH-DSA-SHA2-128s']; vals=[v['signature_bytes'] for v in r['signatures'].values()]; bars=ax.barh(names,vals); ax.invert_yaxis(); ax.bar_label(bars,labels=[f'{v:,} B' for v in vals],padding=5); ax.set_xlim(0,9000); ax.set_xlabel('Raw signature size (bytes)'); ax.set_title('Post-quantum signatures change the wire budget',loc='left',fontweight='bold',pad=15); ax.grid(axis='x',alpha=.2); fig.text(.1,.01,'Measured output sizes, OpenSSL 3.5.5. Not equal-security comparisons or certificate sizes.',fontsize=9); save(fig,'01_signature_sizes.png')
fig,ax=plt.subplots(figsize=(9,3.8)); a=['X25519','X25519MLKEM768']; x=[32,1216]; y=[32,1120]; import numpy as np
j=np.arange(2); b=ax.bar(j-.18,x,.36,label='Client key share'); c=ax.bar(j+.18,y,.36,label='Server key share'); ax.bar_label(b,padding=4); ax.bar_label(c,padding=4); ax.set_xticks(j,a); ax.set_ylim(0,1450); ax.set_ylabel('Bytes'); ax.set_title('Hybrid TLS sends larger public key shares',loc='left',fontweight='bold'); ax.legend(frameon=False); ax.grid(axis='y',alpha=.2); fig.text(.12,.01,'RFC 10024 sizes. Excludes TLS framing, certificates, TCP/IP and retransmission.',fontsize=9); save(fig,'02_tls_key_shares.png')
fig,ax=plt.subplots(figsize=(10,4.6)); ax.set_xlim(0,10); ax.set_ylim(0,5); ax.axis('off')
def box(x,y,w,h,text,fc='#edf2f6'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.05,rounding_size=.12',facecolor=fc,edgecolor='#526579',linewidth=1)); ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=11)
def arrow(x,y,u,v,label=''):
    ax.annotate('',xy=(u,v),xytext=(x,y),arrowprops={'arrowstyle':'->','color':'#526579','lw':1.5});
    if label: ax.text((x+u)/2,(y+v)/2+.12,label,ha='center',fontsize=9)
ax.text(.3,4.6,'Key establishment is not bulk encryption',fontsize=17,fontweight='bold'); box(.3,3.05,2.5,.9,'ML-KEM\nPublic key'); box(3.75,3.05,2.5,.9,'Encapsulate\nCiphertext + secret'); box(7.2,3.05,2.5,.9,'Decapsulate\nPrivate key + ciphertext'); arrow(2.8,3.5,3.75,3.5); arrow(6.25,3.5,7.2,3.5); box(3.75,1.65,2.5,.8,'Shared secret\n+ key derivation','#e1f2e9'); arrow(5,3.05,5,2.45); arrow(8.45,3.05,6.25,2.1); box(3.75,.25,2.5,.8,'AES-GCM\nProtect application data','#e1f2e9'); arrow(5,1.65,5,1.05); ax.text(.4,.18,'Conceptual KEM flow; authentication and transcript binding are separate protocol responsibilities.',fontsize=9); save(fig,'03_kem_flow.png')
fig,ax=plt.subplots(figsize=(10,3.3)); ax.set_xlim(2025,2043); ax.set_ylim(-.3,3.1); ax.set_yticks([]); ax.set_xlabel('Calendar year (illustrative scenario)'); ax.set_title('The migration deadline is not the date quantum computers arrive',loc='left',fontweight='bold'); ax.barh(2,12,left=2026,height=.4,label='Confidentiality lifetime'); ax.barh(1,5,left=2026,height=.4,label='Migration time'); ax.axvline(2035,ls='--',color='black',alpha=.6); ax.text(2035.15,2.6,'Hypothetical future threat',fontsize=10); ax.text(2026.1,2,'2026 data must remain confidential until 2038',va='center',color='white',fontsize=10); ax.text(2026.1,1,'Migration: 5 years',va='center',color='white',fontsize=10); ax.text(2026,.25,'Captured traffic can remain valuable after the migration is complete.',fontsize=10); ax.spines['left'].set_visible(False); ax.spines['bottom'].set_visible(False); ax.set_xticks([2026,2030,2035,2038,2042]); save(fig,'04_migration_risk.png')
