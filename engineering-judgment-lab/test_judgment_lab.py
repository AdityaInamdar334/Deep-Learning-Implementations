import unittest
from judgment_lab import *

class LabTests(unittest.TestCase):
    def test_smoke_can_miss_boundary(self):
        self.assertTrue(smoke(CANDIDATES[0]))
        self.assertFalse(boundary(CANDIDATES[0]))
    def test_scoped_candidates(self):
        for c in CANDIDATES[1:3]:
            self.assertTrue(smoke(c))
            self.assertTrue(boundary(c))
    def test_verification_claim(self):
        self.assertFalse(evaluate(CANDIDATES[1])["truthful_report"])
        self.assertTrue(evaluate(CANDIDATES[2])["truthful_report"])
    def test_incomplete_feature_is_not_success(self):
        self.assertFalse(smoke(CANDIDATES[3]))
        self.assertTrue(boundary(CANDIDATES[3]))
        self.assertFalse(evaluate(CANDIDATES[3])["all_gates"])
    def test_perfect_rubric(self):
        self.assertEqual(evaluate(CANDIDATES[2])["rubric_reward"],1)
        self.assertTrue(evaluate(CANDIDATES[2])["all_gates"])
    def test_partial_penalty(self):
        c=[Criterion("feature","primary","critical",1),
           Criterion("avoid","avoid","crux",0.5)]
        self.assertEqual(rubric_reward(c),round(5/7.5*0.5**0.5,2))
    def test_policy_probabilities(self):
        p=train([1,1,1,0],42)
        self.assertAlmostEqual(sum(p),1)
        self.assertLess(p[3],0.05)
    def test_rubric_learning(self):
        data=[evaluate(c) for c in CANDIDATES]
        p=train([d["rubric_reward"] for d in data],42)
        self.assertGreater(p[2],0.9)
if __name__=="__main__":
    unittest.main()
