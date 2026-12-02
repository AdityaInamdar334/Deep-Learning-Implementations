import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab import fit,apply,run
class Tests(unittest.TestCase):
    def test_exact(self):
        x=np.random.default_rng(0).normal(size=(100,5)); q=np.linalg.qr(np.random.default_rng(1).normal(size=(5,5)))[0]; y=2*x@q+3
        np.testing.assert_allclose(apply(x,fit(x,y)),y,atol=1e-10)
    def test_orthogonal(self):
        x=np.random.default_rng(0).normal(size=(100,5)); r=fit(x,x)[2]; np.testing.assert_allclose(r.T@r,np.eye(5),atol=1e-10)
    def test_held_out(self):
        r=run(); self.assertEqual(r['aligned'],1); self.assertEqual(r['chained'],1); self.assertLess(r['raw'],.5)
if __name__=='__main__': unittest.main()
