import json,statistics as s
from pathlib import Path
for p in sorted(Path('results').glob('*/metrics.jsonl')):
    rows=[json.loads(x) for x in p.read_text().splitlines()]; print('\n',p.parent.name)
    for kind in sorted({r['kind'] for r in rows}):
        allrows=[r for r in rows if r['kind']==kind]; good=[r for r in allrows if r['status']=='ok']; print(kind,'success',len(good),'/',len(allrows))
        if good:
            for key in ['seconds','cer','field_recall','peak_sampled_process_rss_mb','peak_sampled_device_vram_mib']:
                vals=[r[key] for r in good if r.get(key) is not None]; print(key,round(s.median(vals),4) if vals else 'N/A')
