import unittest
import numpy as np
from packing import pack_ternary, unpack_ternary
from ternary_quantization import ternarize
from ternary_layer import TernaryLinear
import torch
class Tests(unittest.TestCase):
    def test_packing(self):
        x=np.random.default_rng(42).choice([-1,0,1],1003)
        b,n=pack_ternary(x)
        np.testing.assert_array_equal(unpack_ternary(b,n),x)
        self.assertEqual(len(b),201)
    def test_quantization(self):
        x=np.random.default_rng(42).normal(size=(7,13))
        t,s,r=ternarize(x)
        self.assertEqual(r.shape,x.shape)
        self.assertTrue(np.isin(t,[-1,0,1]).all())
        self.assertTrue(np.isfinite(r).all())
    def test_gradient(self):
        layer=TernaryLinear(4,2)
        layer(torch.ones(3,4)).sum().backward()
        self.assertTrue(torch.isfinite(layer.weight.grad).all())
if __name__=='__main__': unittest.main()
