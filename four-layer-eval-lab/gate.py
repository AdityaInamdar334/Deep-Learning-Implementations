import json, sys
from pathlib import Path
r=json.loads((Path(__file__).parent/'results.json').read_text()); print(r['gate']); sys.exit(0 if r['gate']=='pass' else 1)
