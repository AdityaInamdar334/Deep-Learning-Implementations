import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab import *
from oracle import min_cost
class Tests(unittest.TestCase):
    def test_positions(self):
        r=chunk([list('abcdefghij')],4,.25)
        self.assertEqual([(a,b) for _,a,b,_ in r],[(0,4),(3,7),(6,10)])
    def test_partial(self):
        r=chunk([list('abcdefgh')],4)
        self.assertEqual(measure(r,[0],[(0,2,6)])[:3],(0,0,.5))
        self.assertEqual(measure(r,[0,1],[(0,2,6)])[:3],(1,1,1))
    def test_duplicate(self):
        r=chunk([list('abcdefgh')],4,.5)
        self.assertEqual(measure(r,[0,0],[(0,0,4)]),(1,1,1,1))
    def test_document_identity(self):
        r=chunk([list('abcd'),list('abcd')],4)
        self.assertEqual(measure(r,[1],[(0,0,4)])[0],0)
    def test_budget(self):
        r=chunk([list('abcdefghij')],4)
        self.assertEqual(under_budget(r,[0,1,2],7),[0])
    def test_oracle(self):
        r=chunk([list('abcdefgh')],4)
        self.assertEqual(min_cost(r,[(0,2,6)],'chunks'),2)
        self.assertEqual(min_cost(r,[(0,2,6)],'words'),8)
    def test_scores(self):
        for m in ('word','char','bm25'):
            s=scores(['motor torque','battery voltage'],['motor'],m)
            self.assertGreater(s[0,0],s[0,1])
    def test_monotonic(self):
        r=chunk([list('abcdefgh')],4)
        self.assertLessEqual(measure(r,[0],[(0,2,6)])[0],measure(r,[0,1],[(0,2,6)])[0])
if __name__=='__main__': unittest.main()
