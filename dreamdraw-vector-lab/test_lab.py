import unittest,tempfile
from pathlib import Path
import numpy as np
from lab import dataset,fit_codec,reconstruct,match,mean_sq,scene,export_svg,mask,iou
from official_benchmark import inspect
class Tests(unittest.TestCase):
    def test_match(self):
        a=np.array([[0,0],[1,1],[2,2]])
        b=a[[2,0,1]]
        self.assertEqual(mean_sq(a,match(a,b)),0)
    def test_permutation(self):
        a=scene()
        self.assertEqual(export_svg(a),export_svg(list(reversed(a))))
    def test_codec(self):
        x,_=dataset(1,200)
        mu,B=fit_codec(x)
        self.assertLess(mean_sq(x,reconstruct(x,mu,B,64)),mean_sq(x,reconstruct(x,mu,B,2)))
    def test_iou(self):
        x,_=dataset(1,4); self.assertEqual(iou(x[0],x[0]),1)
    def test_svg(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a.svg';p.write_text(export_svg(scene()))
            self.assertEqual(inspect(p)[2],len(scene()))
if __name__=='__main__':unittest.main()
