"""Mutation demonstration: checks whether tests reject deliberately defective variants."""
from pathlib import Path
import tempfile, subprocess, sys, shutil, json
root = Path(__file__).resolve().parent
source = (root/'engine.py').read_text()
mutations = {
    'detach_before_notify': ("for callback in self.on_destroy:\n                        callback(self, i)", "self.entities[i].parent = None\n                    for callback in self.on_destroy:\n                        callback(self, i)"),
    'play_aliases_editor': ('self.session = deepcopy(self.world)', 'self.session = self.world'),
    'skip_undo_history': ('self.undo_stack.append((i, old))', 'pass'),
    'unbounded_step': ('not 1 <= count <= 600', 'not 1 <= count'),
    'drop_deferred_requests': ('return len(self.pending)', 'self.pending.clear()\n            return 0'),
}
results = {}
for name,(old,new) in mutations.items():
    assert source.count(old)==1, name
    with tempfile.TemporaryDirectory() as d:
        p=Path(d); (p/'engine.py').write_text(source.replace(old,new)); shutil.copy(root/'test_engine.py',p)
        r=subprocess.run([sys.executable,'-m','unittest','-v'],cwd=p,capture_output=True,text=True,timeout=10)
        failed=[line for line in r.stderr.splitlines() if line.startswith(('FAIL:','ERROR:'))]
        results[name]={'rejected':bool(failed) and r.returncode!=0,'failures':failed}
        print(name, results[name])
(root/'mutation_results.json').write_text(json.dumps(results,indent=2)+'\n')
assert all(v['rejected'] for v in results.values())
