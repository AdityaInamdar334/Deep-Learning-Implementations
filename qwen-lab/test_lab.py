import io,json,tempfile,unittest,contextlib
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import tasks,engine,lab

class Tests(unittest.TestCase):
    def test_scoring(self):
        for i in range(100):
            for t in tasks.custom(i):
                self.assertTrue(tasks.score(t,t['answer']))
                self.assertFalse(tasks.score(t,'wrong'))
        t=dict(id='math/1',answer='-1200')
        self.assertTrue(tasks.score(t,'Done\n#### -1,200'))
        self.assertFalse(tasks.score(t,'1200'))

    def test_stream(self):
        events=[{'choices':[{'delta':{'reasoning_content':'abc'}}]},
                {'choices':[{'delta':{'content':'A'},'finish_reason':'stop'}]},
                {'choices':[],'usage':{'completion_tokens':3}}]
        raw=''.join('data: '+json.dumps(e)+'\n' for e in events)
        with patch.object(engine,'post',return_value=io.BytesIO(raw.encode())):
            r=engine.generate('url','test',42,10,True)
            self.assertEqual((r['answer'],r['tokens'],r['reason_chunks']),('A',3,1))

    def test_resume(self):
        class MockGPU:
            info={'gpu':'fake'}
            def __init__(self,index): pass
            def measure(self,fn):
                return dict(fn(),peak_c=None,peak_mib=3000,watts=None,joules=None)
        answers={t['prompt']:t['answer'] for t in tasks.custom(0)}
        def response(url,prompt,seed,limit,think):
            return dict(answer=answers[prompt],finish='length' if think else 'stop',_reason='',seconds=1,first_s=.1,visible_s=.2,tokens=12,decode_tps=14)
        with tempfile.TemporaryDirectory() as tmp,patch.object(engine,'Monitor',MockGPU),patch.object(engine,'fetch',return_value='fake'),patch.object(engine,'server',side_effect=lambda *args:contextlib.nullcontext('mock')),patch.object(engine,'generate',side_effect=response) as gen,patch.object(lab.shutil,'which',return_value='/bin/echo'),patch.object(lab,'save',side_effect=lambda p,x:None if p.name=='sources.json' else save(p,x)):
            out=Path(tmp)
            opts=SimpleNamespace(profile='smoke',gpu=0,ctx=8192,limit=2048)
            lab.run(opts,out)
            lab.run(opts,out)
            self.assertEqual(gen.call_count,8)
            self.assertTrue((out/'share.zip').exists())
            self.assertEqual(sum(json.loads(p.read_text())['correct'] for p in (out/'records').glob('*.json')),4)

save=lab.save
if __name__=='__main__': unittest.main()
