import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab import chain,collider,mixture,states,ising
class Tests(unittest.TestCase):
    def test_states(self): self.assertEqual(len(states(6)),64)
    def test_chain(self): self.assertAlmostEqual(chain(5,{0:1})[1],.5+.5*.8**4)
    def test_collider(self):
        r=collider(); self.assertGreater(r['alarm'],r['prior']); self.assertAlmostEqual(r['alarm_other_cause'],r['prior'])
    def test_mixture(self):
        r=mixture(); self.assertGreater(r['p_both'],r['p_one']**2)
    def test_gibbs(self): self.assertLess(ising(.3)['tv'],.25)
if __name__=='__main__': unittest.main()
