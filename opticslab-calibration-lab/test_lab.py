import unittest
from lab import *

class Tests(unittest.TestCase):
    def test_budget(self):
        i=Instrument(1); i.mean("dark",BUDGET)
        with self.assertRaises(RuntimeError): i.measure("dark")
    def test_reproducible(self):
        self.assertEqual(run(30),run(30))
    def test_same_hidden_state(self):
        a,b=Instrument(42),Instrument(42)
        self.assertEqual(a._truth,b._truth)
        self.assertEqual(a.measure("sample"),b.measure("sample"))
    def test_wide_interval_fails(self):
        self.assertFalse(grade(Report(.5,.5,0),.5)["passed"])
    def test_miscalibrated_fails(self):
        self.assertFalse(grade(Report(.5,.001,1),.51)["passed"])
    def test_calibrated_beats_raw(self):
        by={r["policy"]:r for r in run(100)}
        self.assertGreater(by["calibrated"]["pass_pct"], by["raw"]["pass_pct"])
        self.assertEqual(by["calibrated"]["mean_abs_error"], by["overconfident_calibrated"]["mean_abs_error"])
        self.assertGreater(by["calibrated"]["pass_pct"], by["overconfident_calibrated"]["pass_pct"])
if __name__=="__main__": unittest.main()
