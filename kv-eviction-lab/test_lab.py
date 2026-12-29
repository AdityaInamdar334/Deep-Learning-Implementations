import unittest
import numpy as np
from lab import softmax,probs,fixed_sets,sink_experiment,retrieval_experiment


class Tests(unittest.TestCase):
    def test_stable_softmax(self):
        np.testing.assert_allclose(softmax(np.array([[1000.,1000.]])),[[.5,.5]])

    def test_budget(self):
        for idx in fixed_sets(2048,128).values():
            self.assertEqual(len(set(idx)),128)
            self.assertTrue(np.all(np.diff(idx)>0))

    def test_sink_count(self):
        self.assertEqual(fixed_sets(2048,128)["sink_recent"][:4].tolist(),[0,1,2,3])

    def test_sink_full_and_retention(self):
        r={x["policy"]:x for x in sink_experiment(42)}
        self.assertEqual(r["full"]["output_relative_l2"],0.)
        self.assertGreater(r["recent"]["output_relative_l2"],1.)
        self.assertLess(r["sink_recent"]["output_relative_l2"],.02)

    def test_renormalization(self):
        q=np.array([[1.,2.]])
        k=np.array([[.2,.4],[.9,-.3],[-.1,.8]])
        p=probs(q,k);idx=[0,2]
        np.testing.assert_allclose(probs(q,k[idx]),p[:,idx]/p[:,idx].sum(axis=1,keepdims=True))

    def test_retrieval_budgets(self):
        for r in retrieval_experiment(42,512,64,32,12):
            self.assertEqual(r["stored_positions"],512 if r["policy"]=="full" else 64)
            self.assertLessEqual(r["top1_target_fraction"],r["target_retained_fraction"])

    def test_observed_history(self):
        rows={(r["category"],r["policy"]):r for r in retrieval_experiment(42)}
        self.assertEqual(rows["recurrent_old","recent"]["target_retained_fraction"],0.)
        self.assertGreater(rows["recurrent_old","observed_recent"]["top1_target_fraction"],.9)
        self.assertEqual(rows["recent","observed_recent"]["top1_target_fraction"],1.)


if __name__=="__main__":
    unittest.main()
