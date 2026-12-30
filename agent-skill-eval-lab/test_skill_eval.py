import unittest
from skill_eval import build_cases, run_policy, evaluate, verify

class Tests(unittest.TestCase):
    def setUp(self):
        self.cases = build_cases()
        self.s, self.rows = evaluate(self.cases)
    def test_balanced(self):
        self.assertEqual(len(self.cases), 48)
        self.assertEqual(len(self.rows), 192)
        self.assertEqual(len({x["id"] for x in self.cases}), 48)
    def test_same_aggregate_hides_regressions(self):
        self.assertEqual(self.s["baseline"]["passed"], 24)
        self.assertEqual(self.s["stale_skill"]["passed"], 24)
        self.assertEqual(self.s["stale_skill"]["gains"], 12)
        self.assertEqual(self.s["stale_skill"]["regressions"], 12)
    def test_supported_versions(self):
        for case in self.cases:
            actual, trace, error = run_policy(case["source"], "version_aware")
            self.assertIsNone(error)
            self.assertTrue(verify(actual, case["expected"]))
    def test_cost_regression(self):
        self.assertEqual(self.s["version_aware"]["passed"], self.s["verbose_skill"]["passed"])
        self.assertGreater(self.s["verbose_skill"]["mean_operations"], self.s["version_aware"]["mean_operations"])
    def test_independent_oracle_rejects_mutation(self):
        c = self.cases[0]
        out, _, _ = run_policy(c["source"], "version_aware")
        out["orders"][0]["amount_cents"] += 1
        self.assertFalse(verify(out, c["expected"]))

if __name__ == "__main__":
    unittest.main()
