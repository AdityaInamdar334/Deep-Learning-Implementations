import sys
import unittest
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab import contrastive, augment, probe

class Tests(unittest.TestCase):
    def test_contrastive_positive(self):
        z=torch.eye(8); self.assertLess(contrastive(z,z).item(),contrastive(z,z.roll(1,0)).item())
    def test_contrastive_gradients(self):
        a=torch.randn(8,4,requires_grad=True); b=torch.randn(8,4,requires_grad=True); loss=contrastive(a,b); loss.backward(); self.assertTrue(torch.isfinite(a.grad).all())
    def test_augmentation(self):
        x=torch.rand(5,64); y=augment(x); self.assertEqual(x.shape,y.shape); self.assertTrue(((y>=0)&(y<=1)).all())
    def test_probe(self):
        x=np.array([[-2.],[-1.],[1.],[2.]]); y=np.array([0,0,1,1]); self.assertEqual(probe(x,x,y,y,np.arange(4)),1.)

if __name__=='__main__': unittest.main()
