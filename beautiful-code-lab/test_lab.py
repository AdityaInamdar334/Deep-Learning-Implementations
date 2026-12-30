import unittest
from run_lab import evaluate, storage_layer_checks

class ArchitectureTests(unittest.TestCase):
    def setUp(self):
        self.rows, self.summary = evaluate()

    def test_all_valid_cases(self):
        self.assertTrue(all(s["valid_written"] == 3 for s in self.summary.values()))

    def test_total_cases(self):
        self.assertEqual(len(self.rows), 54)
        self.assertTrue(all(s["cases"] == 18 for s in self.summary.values()))

    def test_scattered_known_defects(self):
        self.assertEqual(self.summary["scattered"]["invalid_persisted"], 5)

    def test_one_write_boundary(self):
        self.assertEqual(self.summary["scattered"]["insert_sites"], 3)
        self.assertEqual(self.summary["centralized"]["insert_sites"], 1)

    def test_centralized_invariants(self):
        for name in ("centralized", "centralized_with_constraints"):
            self.assertEqual(self.summary[name]["invalid_persisted"], 0)
            self.assertEqual(self.summary[name]["passed"], 18)

    def test_storage_constraints_are_partial(self):
        rows = {(r["db_constraints"], r["case"]): r["persisted"]
                for r in storage_layer_checks()}
        self.assertTrue(rows[False, "negative_amount"])
        self.assertFalse(rows[True, "negative_amount"])
        self.assertFalse(rows[True, "over_limit"])
        self.assertFalse(rows[True, "bad_currency"])
        self.assertTrue(rows[True, "wrong_tenant"])
        self.assertTrue(rows[True, "boolean_amount"])

if __name__ == "__main__":
    unittest.main()
