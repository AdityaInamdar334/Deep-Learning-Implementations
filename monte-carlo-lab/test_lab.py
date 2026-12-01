import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.stats import norm
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab import logtarget, importance, mh, temper, gibbs, hmc, ess
class Tests(unittest.TestCase):
    def test_symmetry(self): self.assertAlmostEqual(logtarget(6),logtarget(-6))
    def test_importance(self): self.assertLess(abs(importance(np.random.default_rng(1),100000)[0]/norm.sf(4)-1),.05)
    def test_mh(self): self.assertEqual(mh(np.random.default_rng(1),100)[0].shape,(100,))
    def test_temper(self): self.assertEqual(temper(np.random.default_rng(1),100)[0].shape,(100,))
    def test_gaussian(self): self.assertEqual(gibbs(np.random.default_rng(1),.9,100).shape,(100,2)); self.assertEqual(hmc(np.random.default_rng(1),.9,100)[0].shape,(100,2))
    def test_ess(self): self.assertEqual(ess(np.ones(100)),0)
if __name__=='__main__': unittest.main()
