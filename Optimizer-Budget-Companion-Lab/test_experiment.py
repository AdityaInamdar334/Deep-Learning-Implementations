import unittest
import numpy as np
from experiment import (matched_decay, retention, lr_schedule, muon_direction, run)
class Tests(unittest.TestCase):
    def test_match(self):
        self.assertAlmostEqual(matched_decay(.001,.1,.04),.0025)
        a=lr_schedule(.001,2000)*.1
        b=lr_schedule(.04,2000)*.0025
        np.testing.assert_allclose(a,b,rtol=1e-14)
    def test_retention(self):
        rates=lr_schedule(.04,2400)
        w=1.
        for lr in rates:
            w*=1-lr*.1
        self.assertAlmostEqual(w,retention(rates,.1),places=14)
    def test_direction(self):
        for shape in [(4,8),(8,4),(4,4)]:
            out=muon_direction(np.ones(shape),np.zeros(shape))
            self.assertEqual(out.shape,shape)
            self.assertTrue(np.isfinite(out).all())
    def test_run(self):
        a=run("AdamW",101,100)
        self.assertEqual(a,run("AdamW",101,100))
        self.assertLess(a[-1]["mse"],a[0]["mse"])
if __name__=="__main__":
    unittest.main()
