import sys, unittest, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab import *
class Tests(unittest.TestCase):
 def test_normalized(self):self.assertAlmostEqual(exact_paths().sum(),1)
 def test_identical(self):
  for i in range(100):self.assertEqual(round_step(0,4,np.random.default_rng(i),P,P)[1],4)
 def test_disjoint(self):
  p=np.tile([1.,0,0],(3,1));q=np.tile([0.,1,0],(3,1));self.assertEqual(round_step(0,4,np.random.default_rng(1),p,q),([0],0))
 def test_length(self):self.assertEqual(len(sequence(0,17,6,np.random.default_rng(2))),17)
 def test_zero(self):self.assertEqual(len(round_step(0,0,np.random.default_rng(2))[0]),1)
 def test_cost(self):self.assertEqual(choose(0),0)
 def test_probability_identity(self):
  np.testing.assert_allclose(np.minimum(P,Q)+np.maximum(P-Q,0),P)
if __name__=='__main__':unittest.main()
