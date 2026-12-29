import unittest
from lab import Allocator, crafted, trace, replay, toy_attention


class Tests(unittest.TestCase):
    def test_fragmentation(self):
        r=crafted()
        for name in ("first_fit","best_fit"):
            self.assertEqual(r[name]["before"]["free_blocks"],128)
            self.assertEqual(r[name]["before"]["largest_hole_blocks"],64)
            self.assertEqual(r[name]["incoming"]["reason"],"external_fragmentation")
        self.assertTrue(r["paged"]["incoming"]["admitted"])
        self.assertEqual(r["paged"]["after"]["free_blocks"],32)

    def test_page_mapping(self):
        r=crafted()["paged"]["incoming"]["pages"]
        self.assertEqual(len(r),96)
        self.assertEqual(r[:64],list(range(64,128)))
        self.assertEqual(r[64:],list(range(192,224)))

    def test_internal_padding(self):
        for name in ("first_fit","best_fit","paged"):
            a=Allocator(64,16,name); a.allocate("A",17)
            self.assertEqual(a.internal_waste(),15)
            self.assertEqual(a.stats()["reserved_blocks"],2)
            a.free("A");self.assertEqual(a.stats()["free_blocks"],4)

    def test_coalescing(self):
        a=Allocator(64,16,"first_fit")
        a.allocate("A",16);a.allocate("B",32);a.allocate("C",16)
        a.free("A");a.free("B")
        self.assertEqual(a.holes(),[(0,3)])
        self.assertTrue(a.allocate("E",48)["admitted"])

    def test_capacity(self):
        a=Allocator(64,16,"paged");a.allocate(0,48)
        self.assertEqual(a.allocate(1,17)["reason"],"capacity")

    def test_attention_equivalence(self):
        self.assertEqual(toy_attention()["max_abs_error"],0.0)

    def test_trace_reproducibility(self):
        self.assertEqual(trace(42,10),trace(42,10))

    def test_replay_conservation(self):
        jobs=trace(42,1000)
        for policy in ("first_fit","best_fit","paged"):
            m=replay(jobs,4096,16,policy)
            self.assertEqual(m["admitted"]+m["capacity_rejections"]+m["fragmentation_rejections"],1000)
        self.assertEqual(replay(jobs,4096,16,"paged")["fragmentation_rejections"],0)


if __name__=="__main__":
    unittest.main()
