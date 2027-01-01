import random
import unittest
from undo import Op, state, replay, unique, record, decide, target
from experiment import example, run

class TestUndo(unittest.TestCase):
    def data(self,family,clarify=True):
        s,e=example(family,random.Random(42))
        obs,menus,_,_=record(e,s,clarify=clarify)
        return obs,menus,target(obs,e,0)
    def test_relative_needs_evidence(self):
        s,m,t=self.data("relative",False)
        self.assertIsNone(decide(s,m,0,"final"))
        s,m,t=self.data("relative",True)
        self.assertEqual(decide(s,m,0,"final"),t)
    def test_overwrite(self):
        s,m,t=self.data("overwritten")
        self.assertIsNotNone(t)
        self.assertIsNone(decide(s,m,0,"each_step"))
        self.assertEqual(decide(s,m,0,"final"),t)
    def test_equivalent(self):
        s,m,t=self.data("equivalent")
        self.assertIsNone(decide(s,m,0,"unique_operation"))
        self.assertEqual(decide(s,m,0,"final"),t)
    def test_failure_absorbing(self):
        self.assertIsNone(Op("set","A",3).apply(None))
        s,m,t=self.data("undefined")
        self.assertIsNone(t)
        self.assertIsNone(decide(s,m,0,"final"))
    def test_ambiguous(self):
        s,m,t=self.data("ambiguous")
        self.assertIsNone(t)
        self.assertIsNone(decide(s,m,0,"final"))
    def test_silent_cap(self):
        s,m,t=self.data("silent_cap")
        self.assertEqual(decide(s,m,0,"final"),t)
        self.assertNotEqual(decide(s,m,0,"literal"),t)
    def test_budget(self):
        self.assertIsNone(replay(state(A=1),[(Op("set","A",2),Op("set","A",3))],limit=1))
    def test_empty(self):
        self.assertIsNone(unique(replay(state(A=1),[()])))
    def test_omission_can_err(self):
        s,e=example("copy",random.Random(42))
        obs,m,_,_=record(e,s,clarify=False,omit=("copy",))
        self.assertNotEqual(decide(obs,m,0,"final"),target(obs,e,0))
    def test_no_full_coverage_errors(self):
        rows=run(seed=42,per_family=3)
        self.assertFalse(any(r["status"]=="wrong" for r in rows if r["policy"]=="final agreement + reply"))

if __name__=="__main__": unittest.main()
