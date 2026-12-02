import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cost_model import System,api_rate,cascade
class Test(unittest.TestCase):
 def test_energy(self): self.assertAlmostEqual(System().variable,.0413680555556)
 def test_break(self):
  s=System(); x=s.breakeven(10); self.assertAlmostEqual(s.unit(x),10)
 def test_infeasible(self): self.assertIsNone(System().breakeven(.05))
 def test_capacity(self):
  with self.assertRaises(ValueError): System().monthly(10000)
 def test_cache(self): self.assertAlmostEqual(api_rate(5,1,2,.5,.1),6.1)
 def test_cascade(self): self.assertAlmostEqual(cascade(.001,.01,.7,.98,.95)['success'],.971)
if __name__=='__main__': unittest.main()
