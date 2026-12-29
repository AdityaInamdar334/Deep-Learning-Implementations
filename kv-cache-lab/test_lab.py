import unittest
import numpy as np
from lab import correctness, kv_bytes, softmax, attention_step


class LabTests(unittest.TestCase):
    def test_equivalence(self):
        for seed in (42, 43, 44):
            self.assertLess(correctness(seed=seed, n=32)["max_abs_error"], 1e-10)

    def test_counts(self):
        r = correctness(n=4)
        self.assertEqual(r["dense_query_key_dot_products"], 30)
        self.assertEqual(r["cached_query_key_dot_products"], 10)

    def test_qwen_payload(self):
        self.assertEqual(kv_bytes(32768,24,2,64,2),384*2**20)
        self.assertEqual(kv_bytes(32768,24,14,64,2),7*384*2**20)
        self.assertEqual(kv_bytes(4096,24,2,64,2,batch=3),144*2**20)

    def test_uniform_query(self):
        k=np.ones((3,2)); v=np.array([[1.,0.],[2.,0.],[6.,0.]])
        np.testing.assert_allclose(attention_step(np.zeros(2),k,v),[3.,0.])
        np.testing.assert_allclose(softmax(np.array([1000.,1000.])),[.5,.5])


if __name__ == "__main__":
    unittest.main()
