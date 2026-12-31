import unittest
from simulate import simulate, trace, summarize

class TestSimulation(unittest.TestCase):
    def test_budget_and_promotion(self):
        rows=simulate(list(trace()))
        for r in rows:
            for key in ("fixed_resident","adaptive_resident"):
                self.assertLessEqual(r[key]+r["kv"]+r["activation"]+.6,8+1e-9)
            self.assertGreaterEqual(r["promotion"],0)
            self.assertGreaterEqual(r["fixed_idle"],-1e-9)
        self.assertLess(summarize(rows)["all"]["adaptive_GiB"],summarize(rows)["all"]["static_GiB"])
    def test_no_pressure(self):
        rows=simulate(list(trace()),budget=64)
        self.assertEqual(summarize(rows)["all"]["adaptive_GiB"],0)
        self.assertEqual(summarize(rows)["all"]["static_GiB"],0)
    def test_infeasible(self):
        with self.assertRaises(ValueError): simulate(list(trace()),budget=2)
    def test_transition_cost(self):
        rows=simulate([dict(kv=4,activation=.3,compute_ms=30),
                       dict(kv=1,activation=.3,compute_ms=30)])
        self.assertAlmostEqual(rows[1]["promotion"],3.)
        self.assertAlmostEqual(rows[0]["adaptive_transfer"], rows[1]["adaptive_transfer"])
if __name__=="__main__":
    unittest.main()
