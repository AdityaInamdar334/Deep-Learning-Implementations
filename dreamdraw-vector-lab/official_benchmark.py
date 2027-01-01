"""Optional real DreamDraw CLI benchmark. Run in the official repo environment."""
import argparse,csv,gzip,itertools,random,subprocess,sys,time
from pathlib import Path
from xml.etree import ElementTree as ET

PROMPTS={
 'object':'a red teapot',
 'animal':'a blue bird perched on a branch',
 'scene':'a cabin near a lake with pine trees',
 'relation':'a yellow cup beside a blue bowl',
 'geometry':'three equal circles in a horizontal row',
 'thin':'a pair of sewing scissors',
}
def inspect(path):
    raw=path.read_bytes(); root=ET.fromstring(raw)
    if root.tag.split('}')[-1] != 'svg': raise ValueError('not SVG')
    paths=sum(1 for e in root.iter() if e.tag.split('}')[-1]=='path')
    return len(raw),len(gzip.compress(raw)),paths

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--repo',type=Path,required=True); p.add_argument('--out',type=Path,default=Path('official-results'))
    p.add_argument('--device',default='cpu'); p.add_argument('--seeds',nargs='+',type=int,default=[1,2])
    p.add_argument('--steps',nargs='+',type=int,default=[30,60]);p.add_argument('--candidates',nargs='+',type=int,default=[1,4])
    p.add_argument('--revision',default=None); a=p.parse_args(); out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    jobs=list(itertools.product(PROMPTS.items(),a.seeds,a.steps,a.candidates));random.Random(42).shuffle(jobs)
    fields=['category','prompt','seed','steps','candidates','device','revision','seconds','bytes','gzip_bytes','path_count','status','file']
    with (out/'runs.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for (category,prompt),seed,steps,candidates in jobs:
            target=out/f'{category}-{seed}-{steps}-{candidates}.svg'
            cmd=[sys.executable,'-m','dreamdraw','generate',prompt,'--seed',str(seed),'--steps',str(steps),'--candidates',str(candidates),'--device',a.device,'-o',str(target)]
            if a.revision: cmd+=['--revision',a.revision]
            t=time.perf_counter(); r=subprocess.run(cmd,cwd=a.repo,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True);elapsed=time.perf_counter()-t
            target.with_suffix('.log').write_text(r.stdout)
            row=dict(category=category,prompt=prompt,seed=seed,steps=steps,candidates=candidates,device=a.device,revision=a.revision or 'default',seconds=elapsed,status='failed',file=target.name)
            if r.returncode==0:
                try:
                    row['bytes'],row['gzip_bytes'],row['path_count']=inspect(target);row['status']='valid'
                except (OSError,ET.ParseError,ValueError): row['status']='invalid_svg'
            w.writerow(row); f.flush();print(row,flush=True)
if __name__=='__main__': main()
