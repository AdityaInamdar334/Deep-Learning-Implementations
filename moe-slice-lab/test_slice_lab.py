import unittest
from collections import Counter
from slice_lab import *

class TestSliceLab(unittest.TestCase):
    def test_routing_is_unique(self):
        for s, es in make_trace(2, 32, .9):
            self.assertEqual(len(es), TOP_K)
            self.assertEqual(len(set(es)), TOP_K)
            self.assertTrue(all(0 <= e < N_EXPERTS for e in es))
    def test_schedule_preserves_trace(self):
        tr = make_trace(5, 32, .9)
        batches = schedule(tr, 16, True)
        self.assertEqual(Counter(tr), Counter(r for b in batches for r in b))
        self.assertTrue(all(len({s for s,_ in b}) == 1 for b in batches))
        self.assertTrue(all(len(b) == 16 for b in batches))
    def test_cache_capacity(self):
        g, local = build_caches(make_trace(3, 128, .9), 16)
        self.assertEqual(len(g), 16)
        self.assertTrue(all(len(c) == 16 for c in local.values()))
    def test_hand_calculated_union(self):
        r = evaluate([[("x",(0,1)),("x",(1,2))]], {0,1})
        self.assertEqual(r["distinct_experts_per_batch"], 3)
        self.assertEqual(r["offloaded_reads_per_batch"], 1)
        self.assertEqual(r["activation_hit_rate"], .75)
    def test_full_cache_has_no_miss(self):
        self.assertTrue(all(r["offloaded_reads_per_batch"] == 0 for r in run(1,.9,16,64,64)))
    def test_perfect_locality_and_cache(self):
        r = run(1,1.0,16,16,512)
        self.assertEqual(r[-1]["offloaded_reads_per_batch"], 0)
        self.assertGreater(r[0]["offloaded_reads_per_batch"], 0)

if __name__ == "__main__":
    unittest.main()
