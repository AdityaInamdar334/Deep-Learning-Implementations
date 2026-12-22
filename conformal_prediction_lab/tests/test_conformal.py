import math
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conformal import conformal_quantile, fit_line, interval, classification_set, coverage


class ConformalTests(unittest.TestCase):
    def test_finite_sample_rank(self):
        self.assertEqual(conformal_quantile([4, 1, 3, 2], 0.4), 3)
        self.assertTrue(math.isinf(conformal_quantile([1, 2], 0.1)))

    def test_line_and_intervals(self):
        model = fit_line([(0, 1), (1, 3), (2, 5)])
        self.assertEqual(model, (2, 1))
        self.assertEqual(interval(model, 3, 0.5), (6.5, 7.5))
        self.assertEqual(coverage(model, 0.5, [(0, 1), (1, 4)]), 0.5)

    def test_classification_set(self):
        self.assertEqual(classification_set([0.6, 0.3, 0.1], 0.75), [0, 1])
        self.assertEqual(classification_set([0.6, 0.3, 0.1], math.inf), [0, 1, 2])

    def test_invalid(self):
        for alpha in [0, 1, -0.1]:
            with self.assertRaises(ValueError):
                conformal_quantile([1], alpha)
        with self.assertRaises(ValueError):
            conformal_quantile([], 0.1)
        with self.assertRaises(ValueError):
            fit_line([(1, 2), (1, 3)])


if __name__ == "__main__":
    unittest.main()
