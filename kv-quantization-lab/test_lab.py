import unittest
import numpy as np
from lab import pack,unpack,quantize,attention,model_budget,experiment


class Tests(unittest.TestCase):
    def test_roundtrip_codes(self):
        for b in (2,4,8):
            codes=np.tile(np.arange(2**b,dtype=np.uint8),4)
            np.testing.assert_array_equal(unpack(pack(codes,b),b),codes)
            self.assertEqual(pack(codes,b).nbytes,codes.size*b//8)

    def test_known_packing(self):
        self.assertEqual(int(pack([0,1,2,3],2)[0]),228)

    def test_constant_groups(self):
        for layout in ("token","channel"):
            x=np.full((32,32),-2.0,dtype=np.float32)
            np.testing.assert_array_equal(quantize(x,2,layout).dequantize(),x)

    def test_reconstruction_bound(self):
        x=np.random.default_rng(42).normal(size=(64,32)).astype(np.float32)
        for layout in ("token","channel"):
            z=quantize(x,4,layout)
            e=np.abs(z.dequantize()-x)
            grouped=e.reshape(-1,32) if layout=="token" else e.T.reshape(-1,32)
            self.assertTrue(np.all(grouped<=z.scale/2+1e-5))

    def test_bytes(self):
        x=np.zeros((512,64),np.float32)
        for layout in ("token","channel"):
            q=quantize(x,2,layout)
            self.assertEqual(q.data.nbytes,8192)
            self.assertEqual(q.minimum.nbytes+q.scale.nbytes,8192)
            self.assertEqual(q.nbytes,16384)

    def test_model_budget(self):
        r=model_budget(32768,2)
        self.assertEqual(r["fp16_bytes"],1792*2**20)
        self.assertEqual(r["total_bytes"],448*2**20)

    def test_finite_experiment(self):
        rows=experiment(42,64,32,4,32,"axis_outliers")
        self.assertEqual(len(rows),12)
        self.assertTrue(all(np.isfinite(r["output_relative_l2"]) for r in rows))


if __name__=="__main__":
    unittest.main()
