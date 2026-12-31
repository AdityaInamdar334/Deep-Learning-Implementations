import unittest
from lab import *

class TestBoundedValidator(unittest.TestCase):
    def test_cardinality(self):
        self.assertEqual(len(candidates()),24)
    def test_all_exact_candidates_pass_full_domain(self):
        for t in TASKS:
            self.assertIsNone(first_mismatch(Candidate(t,None),32))
    def test_one_step_beyond_caps(self):
        for t in TASKS:
            for cap in CAPS:
                c=Candidate(t,cap)
                self.assertIsNone(first_mismatch(c,cap))
                self.assertEqual(first_mismatch(c,cap+1)[0],cap+1)
    def test_small_domain_false_pass(self):
        rows,_=run()
        self.assertEqual(rows[0]["accepted"],24)
        self.assertEqual(rows[0]["incorrect_among_accepted"],20)
    def test_full_domain_rejects_faults(self):
        rows,_=run()
        self.assertEqual(rows[-1]["accepted"],4)
        self.assertEqual(rows[-1]["incorrect_among_accepted"],0)
    def test_approvals_never_increase(self):
        rows,_=run()
        counts=[r["accepted"] for r in rows]
        self.assertEqual(counts,sorted(counts,reverse=True))
    def test_counterexample_outputs(self):
        t=TASKS[0]
        self.assertEqual(first_mismatch(Candidate(t,2),8),(3,6,3))
if __name__=="__main__": unittest.main()
