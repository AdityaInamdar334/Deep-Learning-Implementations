import sys, unittest, torch, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab import Model,data,physical,params,evaluate,L
class Tests(unittest.TestCase):
    def setUp(self): torch.manual_seed(0);torch.set_num_threads(2);self.m=Model().eval();self.x=data(8,5)[:,:-1]
    def test_physical_equivalence(self):
        for skip in ([0],[2,4],[5]):
            with torch.no_grad(): torch.testing.assert_close(self.m(self.x,skip),physical(self.m,skip)(self.x))
    def test_causality(self):
        other=self.x.clone();other[:,8:]=(other[:,8:]+1)%12
        with torch.no_grad(): torch.testing.assert_close(self.m(self.x)[:,:8],self.m(other)[:,:8])
    def test_parameter_count(self): self.assertLess(params(physical(self.m,[0,1])),params(self.m));self.assertEqual(len(self.m.blocks),L)
    def test_data(self): torch.testing.assert_close(data(10,8),data(10,8));self.assertFalse(torch.equal(data(10,8),data(10,9)))
    def test_trace(self): self.assertEqual(len(self.m(self.x,trace=True)[1]),L)
    def test_perplexity(self):
        a=evaluate(self.m,data(8,9));self.assertAlmostEqual(a['ppl'],np.exp(a['nll']))
    def test_sublayer_bypass(self):
        with torch.no_grad(): self.assertFalse(torch.equal(self.m(self.x,[0],'attention'),self.m(self.x,[0],'ffn')))
if __name__=='__main__':unittest.main()
