import unittest
import numpy as np
from experiment import make_views,invariant_projection,run

class InvarianceTests(unittest.TestCase):
    def test_orthonormal(self):
        a,b=make_views(np.random.default_rng(10),2000,[0,1,2,3])
        w,_=invariant_projection(a,b)
        np.testing.assert_allclose(w.T@w,np.eye(4),atol=1e-10)
    def test_feature_suppression(self):
        a,b=make_views(np.random.default_rng(10),2000,[0,1,2,3])
        w,_=invariant_projection(a,b)
        self.assertLess(np.sum(w[4]**2),.001)
    def test_control(self):
        a,b=make_views(np.random.default_rng(11),2000,[0,1,4,5])
        w,_=invariant_projection(a,b)
        self.assertGreater(np.sum(w[4]**2),.999)
    def test_end_to_end(self):
        d={r['method']:r for r in run(42,4000,1000,1000)}
        self.assertGreater(d['learned_keep_detail']['detail_acc'],.95)
        self.assertLess(d['learned_drop_detail']['detail_acc'],.60)

if __name__=='__main__':unittest.main()
