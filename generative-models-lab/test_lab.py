import sys, unittest, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab import RealNVP,Flow,Diffusion,data,metrics
class Tests(unittest.TestCase):
 def test_inverse(self):
  m=RealNVP(); x=data(32); y,a=m.transform(x); z,b=m.transform(y,True); torch.testing.assert_close(z,x,atol=1e-5,rtol=1e-5); torch.testing.assert_close(a+b,torch.zeros_like(a),atol=1e-5,rtol=1e-5)
 def test_metric_identity(self):
  x=data(128); self.assertEqual(metrics(x,x)['sliced_w1'],0)
 def test_flow_shape(self): self.assertEqual(Flow().sample(8,4).shape,(8,2))
 def test_schedule(self): self.assertTrue(torch.all(Diffusion().abar[1:]<Diffusion().abar[:-1]))
if __name__=='__main__': unittest.main()
