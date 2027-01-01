import unittest
import numpy as np
from lab import *
class Tests(unittest.TestCase):
    def test_complete_prefix(self):
        target=make_curve(np.random.default_rng(1),'fine');ctrl,edits=encode(target)
        for i in range(len(edits)+1):
            self.assertEqual(decode(ctrl,edits[:i]).shape,target.shape)
    def test_endpoints(self):
        target=make_curve(np.random.default_rng(1),'fine');ctrl,edits=encode(target)
        for i in range(len(edits)+1):
            np.testing.assert_allclose(decode(ctrl,edits[:i])[[0,-1]],target[[0,-1]],atol=1e-12)
    def test_monotone_error(self):
        for seed in range(10):
            target=make_curve(np.random.default_rng(seed),'detour');ctrl,edits=encode(target)
            mse=[metrics(target,decode(ctrl,edits[:i]))['rmse'] for i in range(len(edits)+1)]
            self.assertTrue(all(a>=b-1e-10 for a,b in zip(mse,mse[1:])))
    def test_steps(self):
        target=make_curve(np.random.default_rng(1),'fine');ctrl,edits=encode(target)
        y=decode(ctrl,edits);np.testing.assert_allclose(y[0]+np.cumsum(np.diff(y,axis=0),axis=0),y[1:],atol=1e-12)
    def test_deterministic(self):
        t=make_curve(np.random.default_rng(11),'smooth')
        a,e=encode(t);b,f=encode(t);np.testing.assert_allclose(decode(a,e),decode(b,f))
if __name__=='__main__':unittest.main()
