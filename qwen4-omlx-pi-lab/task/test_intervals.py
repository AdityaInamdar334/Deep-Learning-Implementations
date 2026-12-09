import unittest

from intervals import merge_intervals


class MergeIntervalsTests(unittest.TestCase):
    def test_shuffled_overlap_preserves_input(self):
        original = [(8, 10), (3, 6), (1, 4)]
        self.assertEqual(merge_intervals(original), [(1, 6), (8, 10)])
        self.assertEqual(original, [(8, 10), (3, 6), (1, 4)])

    def test_shared_endpoint(self):
        self.assertEqual(merge_intervals([(1, 3), (3, 5)]), [(1, 5)])

    def test_transitive_merge_and_zero_width(self):
        self.assertEqual(merge_intervals([(1, 1), (2, 3), (1, 2)]), [(1, 3)])

    def test_distinct_adjacent_endpoints(self):
        self.assertEqual(merge_intervals([(1, 3), (4, 6)]), [(1, 3), (4, 6)])

    def test_empty(self):
        self.assertEqual(merge_intervals([]), [])


if __name__ == "__main__":
    unittest.main()
