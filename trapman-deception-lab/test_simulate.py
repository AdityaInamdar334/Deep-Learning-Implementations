import random
import unittest
from simulate import trial, exact

class TestSimulator(unittest.TestCase):
    def test_no_decoy(self):
        self.assertEqual(trial("none", 12, 8, 1, random.Random(42)), (True, 0, 8))
    def test_ignore_decoys(self):
        self.assertEqual(trial("persistent", 12, 8, 0, random.Random(42)), (True, 0, 8))
    def test_follow_all_decoys(self):
        self.assertEqual(trial("persistent", 12, 8, 1, random.Random(42)), (False, 12, 12))
    def test_single_exhausts(self):
        self.assertEqual(trial("single", 12, 8, 1, random.Random(42)), (True, 1, 9))
    def test_budget(self):
        self.assertEqual(trial("none", 7, 8, 0, random.Random(42)), (False, 0, 7))
    def test_exact(self):
        self.assertAlmostEqual(exact("persistent", 12, 8, .5), 794/4096)
    def test_monte_carlo(self):
        rng = random.Random(7)
        n = 5000
        observed = sum(trial("persistent", 12, 8, .5, rng)[0] for _ in range(n))/n
        self.assertLess(abs(observed-exact("persistent", 12, 8, .5)), .025)

if __name__ == "__main__":
    unittest.main()
