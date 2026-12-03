import sys, unittest, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab import rsa_toy,lwe_toy,kem_round,signature_round
class Tests(unittest.TestCase):
    def test_rsa(self):
        r=rsa_toy(); self.assertEqual(r['recovered'],r['message']); self.assertEqual(r['d']*r['e']%r['phi'],1)
    def test_lwe(self):
        r=lwe_toy(); self.assertEqual([(x+y)%r['modulus'] for x,y in zip(r['clean'],r['error'])],r['noisy'])
    def test_kem(self):
        with tempfile.TemporaryDirectory() as d:
            r=kem_round('ML-KEM-768',Path(d)); self.assertEqual(r['ciphertext_bytes'],1088); self.assertEqual(r['secret_bytes'],32)
    def test_dsa(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(signature_round('ML-DSA-65',Path(d))['signature_bytes'],3309)
    def test_slh(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(signature_round('SLH-DSA-SHA2-128s',Path(d))['signature_bytes'],7856)
if __name__=='__main__': unittest.main()
