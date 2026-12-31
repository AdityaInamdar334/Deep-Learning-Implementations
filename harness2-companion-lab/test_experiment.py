import unittest
from experiment import *
class Tests(unittest.TestCase):
    def test_baseline_and_correct_edit(self):
        for phase,domain,rows,expected,ids,order in make_tasks(42):
            self.assertFalse(grade(execute(rows),expected,ids))
            correct=[e for e in EDITS if grade(execute(rows,frozenset((e,))),expected,ids)]
            self.assertEqual(len(correct),1)
    def test_persist_and_invalidate(self):
        _,domain,rows,_,_,_=make_tasks(42)[0]
        lib={}
        out,edit,adopted,calls=refine(rows,domain,EDITS,"persistent",lib)
        self.assertTrue(adopted);self.assertEqual(lib[domain],edit)
        self.assertEqual(calls,3)
        shifted=next(t for t in make_tasks(42) if t[0]=="shifted" and t[1]==domain)
        out,edit,adopted,calls=refine(shifted[2],domain,EDITS,"persistent",lib)
        self.assertFalse(adopted);self.assertNotIn(domain,lib)
    def test_no_memory_policy(self):
        lib={}
        _,domain,rows,*_=make_tasks(1)[0]
        refine(rows,domain,EDITS,"task_only",lib)
        self.assertEqual(lib,{})
    def test_router_oracle(self):
        rr,_=trial(8)
        self.assertTrue(all(r["correct"] for r in rr if r["policy"]=="trace_router"))
    def test_repeatable(self):
        self.assertEqual(trial(3),trial(3))
if __name__=="__main__":unittest.main()
