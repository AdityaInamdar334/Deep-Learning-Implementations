import unittest
from experiment import *

class TestExperiment(unittest.TestCase):
    def test_ledger(self):
        l=Ledger(10)
        self.assertTrue(l.charge('execution',8))
        self.assertFalse(l.charge('deliberation',1))
        self.assertTrue(l.charge('response',2,reserve=0))
        self.assertEqual(l.remaining,0)

    def test_reserve(self):
        l=Ledger(20)
        expensive=Plan((0,0),(10,10,10),(.3,.6,.9),False)
        self.assertFalse(can_expand(l,[expensive],0,True))
        self.assertTrue(can_expand(l,[expensive],0,False))

    def test_gate(self):
        self.assertFalse(repair_requested(.70,.62,False,False,True))
        self.assertTrue(repair_requested(.70,.40,False,False,True))
        self.assertTrue(repair_requested(.70,.70,True,False,True))
        self.assertTrue(repair_requested(.70,.70,False,True,True))

    def test_reproducible_and_cap(self):
        for cap in (2,10,25,40,60):
            for p in POLICIES:
                a=run(9,42,cap,p,.35)
                self.assertEqual(a,run(9,42,cap,p,.35))
                self.assertLessEqual(a['spent'],cap)
                self.assertEqual(a['response'],RESPONSE)
                self.assertEqual(a['spent'],a['deliberation']+a['execution']+a['response'])

    def test_preserve_prefix(self):
        for task in range(40):
            for policy in POLICIES:
                r=run(task,42,60,policy,.35)
                stages=[STEPS.index(x[1]) for x in r['trace'] if x[0]=='act']
                self.assertEqual(stages,sorted(stages))
                self.assertEqual(r['success'],int(r['stages_completed']==3))

if __name__=='__main__':unittest.main()
