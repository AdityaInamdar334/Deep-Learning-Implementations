import unittest
import numpy as np
from controller import demand_trace,adaptive,evaluate
class Tests(unittest.TestCase):
    def test_static(self):
        d=demand_trace(); self.assertEqual(evaluate(d,np.full(len(d),100-d.max()))['contention_rate'],0)
    def test_causal(self):
        d=np.array([40.,80.,20.]); np.testing.assert_equal(adaptive(d,1,10),[0,50,10])
    def test_capacity(self):
        self.assertEqual(evaluate(np.array([80.]),np.array([50.]))['mean_background'],20)
    def test_reproducibility(self):
        np.testing.assert_equal(demand_trace(),demand_trace())
if __name__=='__main__': unittest.main()
