import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab import N, STATES, S, logz, gibbs, ais, bridge
class TestLab(unittest.TestCase):
    def test_zero(self): self.assertAlmostEqual(logz(0),N*np.log(2))
    def test_transfer_matrix(self):
        b=1.2
        self.assertAlmostEqual(logz(b),np.log((2*np.cosh(b))**N+(2*np.sinh(b))**N))
    def test_gibbs(self):
        x=gibbs(STATES[:32],.8,np.random.default_rng(5)); self.assertTrue(np.isin(x,[-1,1]).all())
    def test_ais_zero(self): self.assertAlmostEqual(ais(0,32,8,np.random.default_rng(3)),logz(0))
    def test_bridge_zero(self): self.assertAlmostEqual(bridge(0,STATES[:32],STATES[-32:]),logz(0))
    def test_gradient(self):
        b=.7; d=(logz(b+1e-5)-logz(b-1e-5))/2e-5
        self.assertAlmostEqual(d,np.dot(S,np.exp(b*S-logz(b))),places=7)
if __name__=='__main__': unittest.main()
