import unittest
import numpy as np
from lab import gram,cka,procrustes,cluster_trial
class Tests(unittest.TestCase):
    def test_rotation(self):
        rng=np.random.default_rng(2); x=rng.normal(size=(40,8)); q,_=np.linalg.qr(rng.normal(size=(8,8)))
        self.assertAlmostEqual(cka(gram(x),gram(3*x@q+1)),1)
    def test_procrustes(self):
        rng=np.random.default_rng(1); x=rng.normal(size=(40,8)); q,_=np.linalg.qr(rng.normal(size=(8,8))); y=x@q+1
        r,mx,my=procrustes(x,y); self.assertTrue(np.allclose((x-mx)@r+my,y))
    def test_shared_details(self):
        self.assertTrue(np.allclose(cluster_trial(42,True),1))
if __name__=='__main__': unittest.main()
