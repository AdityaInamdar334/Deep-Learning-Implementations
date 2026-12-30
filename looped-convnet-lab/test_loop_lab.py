import unittest
import numpy as np
from loop_lab import *

class TestLab(unittest.TestCase):
    def test_impulse_reach(self):
        for n in range(7):
            self.assertEqual(impulse_support(n)[0],(2*n+1)**2)
    def test_shared_grad(self):
        rng=np.random.default_rng(7);x,y=data(6,12)
        p=rng.uniform(.2,.4,(2,3,3));p[-1,0,0]=1
        _,g=loss_grad(x,y,p,(0,0,0))
        for idx in [(0,0,0),(0,1,1),(0,2,2),(1,0,0),(1,0,1)]:
            q=p.copy();q[idx]+=1e-5
            a=loss_grad(x,y,q,(0,0,0))[0]
            q[idx]-=2e-5
            b=loss_grad(x,y,q,(0,0,0))[0]
            self.assertAlmostEqual(g[idx],(a-b)/2e-5,places=6)
    def test_single_cannot_see_signal(self):
        x,y=data(64,1);p=np.ones((2,3,3));p[-1,0,1]=0
        z,_,_=forward(x,p,(0,))
        self.assertTrue(np.all(z==0))
    def test_equal_forward_when_weights_equal(self):
        x,_=data(20,4);p=np.full((2,3,3),.4);q=np.full((4,3,3),.4)
        np.testing.assert_allclose(forward(x,p,(0,0,0))[0],forward(x,q,(0,1,2))[0])
    def test_stage_counts(self):
        c=stage_costs()
        self.assertEqual(sum(x["distinct"] for x in c),10)
        self.assertEqual(sum(x["executions"] for x in c),18)
        self.assertGreater(sum(x["independent_parameters"] for x in c),sum(x["shared_parameters"] for x in c))
if __name__=="__main__":unittest.main()
