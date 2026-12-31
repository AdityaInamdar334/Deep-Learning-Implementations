import unittest
from experiment import generate, rollback_demo, sample, Cache
class TestSchedule(unittest.TestCase):
    def test_position_boundaries_match(self):
        for seed in range(8):
            a,c,t=generate(seed,[1],"invariant")
            for s in ([3],[4],[7],[2,7,1,5,3]):
                b,d,u=generate(seed,s,"invariant")
                self.assertEqual(a,b)
                self.assertEqual(c.fingerprint(),d.fingerprint())
                self.assertEqual(t,u)
    def test_boundary_bug(self):
        a,c,t=generate(42,[1],"invariant")
        b,d,u=generate(42,[3],"delayed")
        self.assertNotEqual(a,b)
        self.assertNotEqual(t,u)
    def test_aligned_schedule_control(self):
        a,c,t=generate(42,[1],"invariant")
        b,d,u=generate(42,[4],"delayed")
        self.assertEqual((a,t),(b,u))
    def test_commit_only(self):
        row=rollback_demo()
        self.assertTrue(row["commit_only_matches"])
        self.assertFalse(row["leaked_vote_matches"])
    def test_reproducible_seed(self):
        self.assertEqual(sample(Cache(),42,"request-A"),sample(Cache(),42,"request-A"))
if __name__=="__main__":
    unittest.main()
