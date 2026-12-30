import unittest
import numpy as np
from kv_lab import (pack_nibbles,unpack_slice,cyclic_indices,identity_experiment,
                    pca_experiment,capacity,hybrid_cache_bytes)

class Tests(unittest.TestCase):
    def test_nibbles(self):
        x=np.arange(16,dtype=np.uint8).reshape(1,16)
        p=pack_nibbles(x)
        self.assertEqual(p.nbytes,8)
        np.testing.assert_array_equal(unpack_slice(p,np.arange(16)),x)
    def test_wrapping(self):
        ix=cyclic_indices(7,8)
        self.assertEqual(len(ix),48)
        self.assertEqual(len(set(ix)),48)
        self.assertTrue(np.all(ix[:8]==np.arange(8)))
        self.assertIn(8,ix[8:])
    def test_identity(self):
        r=identity_experiment(tokens=1024,layers=8)
        self.assertLess(r["logit_max_abs_error"],1e-10)
        self.assertLess(r["output_max_abs_error"],1e-10)
    def test_capacity(self):
        r=capacity()["Qwen3-4B"]
        self.assertEqual(r["bf16_bytes_per_token"],147456)
        self.assertEqual(r["raw_compression"],72)
        self.assertEqual(r["hybrid_32k_bytes"],84729856)
        self.assertEqual(hybrid_cache_bytes(100,147456),100*147456)
    def test_pca_different_data(self):
        r=pca_experiment()
        self.assertLess(r["correlated"]["pca_int4_relative_error"],r["independent"]["pca_int4_relative_error"])

if __name__=="__main__":
    unittest.main()
