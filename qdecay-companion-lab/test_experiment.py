import unittest
import numpy as np
from experiment import make_queries, metrics, fit

class TestDecay(unittest.TestCase):
    def test_zero_recovers_content_only(self):
        scores=np.array([[0.3,0.1,1.0]])
        result=metrics(scores,np.array([2]),0.)
        expected=np.exp(1.)/np.exp(scores).sum()
        self.assertAlmostEqual(result["target_mass"],expected)
    def test_fixed_decay_can_flip(self):
        scores=np.array([[1.,0.,0.,2.]])
        self.assertEqual(metrics(scores,np.array([3]),0.)["accuracy"],1.)
        self.assertEqual(metrics(scores,np.array([3]),1.)["accuracy"],0.)
    def test_fitted_query_coefficients(self):
        shared, controller=fit()
        self.assertEqual(controller["remote"],0.)
        self.assertGreater(controller["local"],0.)
        self.assertGreaterEqual(shared,0.)
    def test_no_eviction(self):
        scores,target=make_queries(128,8,"remote",42)
        before=scores.copy()
        metrics(scores,target,1.)
        metrics(scores,target,0.)
        np.testing.assert_array_equal(scores,before)
    def test_mass_not_same_as_accuracy(self):
        scores=np.array([[1.,0.9,0.9]])
        result=metrics(scores,np.array([0]),0.)
        self.assertEqual(result["accuracy"],1.)
        self.assertLess(result["target_mass"],0.5)
    def test_nonnegative(self):
        with self.assertRaises(ValueError):
            metrics(np.zeros((1,3)),np.array([0]),-1.)
if __name__=="__main__":unittest.main()
