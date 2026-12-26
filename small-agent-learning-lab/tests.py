import unittest
from tasks import *
class HarnessTests(unittest.TestCase):
    def test_oracle(self):
        data=build(42,24,12)
        for group in data.values():
            for t in group:
                r=run_task(t,teacher_backend(t))
                self.assertEqual(r['success'],1,t.id)
                self.assertEqual(r['overcall'],0)
    def test_nonoverlap(self):
        data=build()
        ids=[r.items[0]['id'] for group in data.values() for r in group]
        self.assertEqual(len(ids),len(set(ids)))
        self.assertEqual(data,build())
        self.assertNotEqual(data,build(43))
    def test_bad_calls(self):
        self.assertIsNone(parse('{"tool":"set_count","args":{"id":"x","count":true}}'))
        self.assertIsNone(parse('{"tool":"set_count","tool":"none","args":{}}'))
        self.assertIsNone(parse('{"tool":"none","args":{}} extra'))
        self.assertIsNone(parse('{"tool":"unknown","args":{}}'))
        self.assertIsNone(parse('{"tool":"none","args":[] }'))
        self.assertIsNotNone(parse('{"tool":"none","args":{}}'))
    def test_failure_and_overcall(self):
        t=build()['practice'][0]
        no=lambda _: (js(call("none")),dict(prompt_tokens=0,generated_tokens=0,seconds=0))
        self.assertEqual(run_task(t,no)['success'],0)
        a=build()['abstain'][0]
        wrong=lambda _: (js(call('set_count',id='bad',count=3)),dict(prompt_tokens=0,generated_tokens=0,seconds=0))
        self.assertEqual(run_task(a,wrong)['overcall'],1)
        self.assertEqual(run_task(a,wrong)['success'],0)
    def test_retrieve(self):
        self.assertEqual(retrieve([("set count now","COUNT"),("look up item","FIND")],"set count",k=1),"COUNT")
        self.assertEqual(retrieve([("count","x"*50)],"count",budget=1),"")
if __name__=="__main__": unittest.main()
