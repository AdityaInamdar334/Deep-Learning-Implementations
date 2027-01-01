import unittest
from simulate import Job, simulate, workload, metrics, priority, step_ms

class Tests(unittest.TestCase):
    def test_single(self):
        jobs,_=simulate([(0,32)],"shared")
        self.assertAlmostEqual(jobs[0].first,25+4*step_ms(1)+12)
        self.assertEqual(jobs[0].done,32)
        self.assertEqual(jobs[0].stall,0)
    def test_split(self):
        shared,_=simulate([(0,32)],"shared")
        split,_=simulate([(0,32)],"split")
        self.assertEqual(shared[0].first,split[0].first)
        self.assertEqual(split[0].done,32)
        self.assertEqual(split[0].stall,0)
    def test_handoff_exposes_stall(self):
        jobs,_=simulate([(0,32)],"split",handoff=200)
        self.assertGreater(jobs[0].stall,0)
    def test_batch_cap(self):
        _,sizes=simulate([(0,32)]*20,"shared",cap=4)
        self.assertLessEqual(max(sizes),4)
    def test_reproducible(self):
        self.assertEqual(workload(8,1,42),workload(8,1,42))
        t=workload(8,1,42)
        self.assertEqual(simulate(t,"split"),simulate(t,"split"))
    def test_stall_budget(self):
        a=Job(0,0,4,done=4,first=100,stall=10)
        b=Job(1,0,4,done=4,first=200,stall=9)
        m=metrics([a,b],[2]); self.assertEqual(m["passed"],1)
    def test_ttfa_budget(self):
        a=Job(0,0,4,done=4,first=120,stall=0)
        b=Job(1,0,4,done=4,first=121,stall=0)
        self.assertEqual(metrics([a,b],[2],120)["passed"],1)
    def test_priority(self):
        a=Job(0,0,32,first=100,delivered=8)
        b=Job(1,0,32,first=100,delivered=4)
        c=Job(2,10,32)
        self.assertEqual(sorted([a,b,c],key=priority),[c,b,a])
    def test_invalid(self):
        with self.assertRaises(ValueError):simulate([(0,32)],"surprise")
        with self.assertRaises(ValueError):simulate([(0,32)],"split",gpus=1)

if __name__=="__main__":unittest.main()
