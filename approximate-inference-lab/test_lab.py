import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab import gaussian_vi,binary_posterior,mean_field,product_mass,em,ista
class Tests(unittest.TestCase):
    def test_gaussian(self):
        C,Q,k=gaussian_vi(.99); self.assertAlmostEqual(Q[0,0],.0199); self.assertGreater(k,0)
    def test_binary(self):
        h,p,z,j=binary_posterior(np.array([1.]),np.ones((1,2)),np.zeros(2),.2); self.assertAlmostEqual(p.sum(),1); np.testing.assert_allclose(p@h,[.5,.5])
    def test_meanfield(self):
        h,p,z,j=binary_posterior(np.array([1.]),np.ones((1,2)),np.zeros(2),.2); r=mean_field(np.array([1.]),np.ones((1,2)),np.zeros(2),.2,np.array([.9,.1])); q=product_mass(h,r); self.assertAlmostEqual(q.sum(),1); self.assertLessEqual(q@j-np.sum(q*np.log(q)),z+1e-10)
    def test_em(self):
        rng=np.random.default_rng(9); x=np.r_[rng.normal(-2,1,100),rng.normal(3,1,100)]; *_,hist=em(x); self.assertTrue(np.all(np.diff(hist)>=-1e-8))
    def test_ista(self):
        h,hist=ista(np.array([2.,.01]),np.eye(2),.1); np.testing.assert_allclose(h,[1.9,0]); self.assertTrue(np.all(np.diff(hist)<=1e-10))
if __name__=='__main__': unittest.main()
