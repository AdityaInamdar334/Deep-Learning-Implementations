import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from accumulation import (make_data, mean_gradient, accumulated_gradient,
                          clip_norm, update, loss)


class AccumulationTests(unittest.TestCase):
    def test_uneven_batches_match_full_gradient(self):
        data = make_data()
        weights = [0.2, -0.1, 0]
        full = mean_gradient(weights, data)
        batches = [data[:8], data[8:20], data[20:]]
        got = accumulated_gradient(weights, batches)
        for a, b in zip(full, got):
            self.assertAlmostEqual(a, b, places=12)
        naive = accumulated_gradient(weights, batches, weighted=False)
        self.assertGreater(max(abs(a-b) for a, b in zip(full, naive)), 1e-4)

    def test_finite_difference(self):
        data, weights, eps = make_data(), [0.2, -0.1, 0], 1e-6
        grad = mean_gradient(weights, data)
        for i in range(len(weights)):
            plus, minus = weights.copy(), weights.copy()
            plus[i] += eps
            minus[i] -= eps
            self.assertAlmostEqual(grad[i], (loss(plus, data)-loss(minus, data))/(2*eps), places=7)

    def test_clip_then_update(self):
        self.assertEqual(clip_norm([3, 4], 1), [0.6000000000000001, 0.8])
        self.assertEqual(update([1, 2], [2, 4], 0.5), [0, 0])
        self.assertEqual(clip_norm([0, 0], 1), [0, 0])

    def test_empty_rejected(self):
        with self.assertRaises(ValueError):
            mean_gradient([0], [])
        with self.assertRaises(ValueError):
            accumulated_gradient([0], [[], []])


if __name__ == "__main__":
    unittest.main()
