"""Integration test with a deterministic stub; no LLM or benchmark outcomes."""
import tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import run
from tasks import build, call, js

class Stub:
    def __init__(self,*args,**kwargs):
        self.commit="stub";self.trainable=0;self.targets=[]
    def generate(self,msg,max_new=None):
        return ("Use the exact API names." if max_new else js(call("none")),
                dict(prompt_tokens=1,generated_tokens=1,seconds=0))
    def update(self,examples):
        return dict(examples=len(examples),steps=len(examples),tokens=0,seconds=0,mean_loss=0 if examples else None)
    def save(self,path):pass
    def peak(self):return None

class RunnerTest(unittest.TestCase):
    def test_all_arms(self):
        with tempfile.TemporaryDirectory() as path:
            args=SimpleNamespace(output=path,seed=42,device="cpu",update_every=2,eval_every=4,replay=1,practice=4)
            data=build(42,4,2)
            with patch.object(run,"HF",Stub),patch.object(run.importlib.metadata,"version",return_value="stub"):
                for arm in run.ARMS:
                    run.run_arm("lfm",arm,args,data)
                    d=Path(path)/f"lfm-{arm}-seed42"
                    self.assertTrue((d/"metadata.json").is_file())
                    self.assertTrue((d/"per_task.csv").is_file())
            import json
            judge=json.loads((Path(path)/"lfm-lora_judge-seed42"/"updates.json").read_text())
            self.assertEqual(sum(j["steps"] for j in judge),0)
            teach=json.loads((Path(path)/"lfm-lora_teach-seed42"/"updates.json").read_text())
            self.assertGreater(sum(j["steps"] for j in teach),0)
if __name__=="__main__":unittest.main()
