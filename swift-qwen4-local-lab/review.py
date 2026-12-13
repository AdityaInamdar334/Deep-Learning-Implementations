"""Export candidates for human review; never execute model output."""
import argparse,json,re
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('result'); a=p.parse_args(); src=Path(a.result); data=json.loads(src.read_text()); dest=src.with_suffix(''); dest.mkdir(exist_ok=True)
for r in data['rows']:
    if 'answer' not in r: continue
    m=re.search(r'```(?:python|py)?\s*\n(.*?)```',r['answer'],re.S)
    code=m.group(1) if m else r['answer']; path=dest/f"{r['task']}_{r['repeat']}.py"; path.write_text(code+'\n\n'+'\n'.join(r['tests'])+'\n'); print(path)
print('Review all code before isolated execution. Record pass/fail manually.')
