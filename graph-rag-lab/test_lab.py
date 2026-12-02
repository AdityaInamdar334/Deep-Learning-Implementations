import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab import corpus, graph, traverse, metrics
class Tests(unittest.TestCase):
    def test_gold(self):
        d,q=corpus(0); g=graph(d)
        for a,r,y in q: self.assertEqual(set(traverse(g,a,r)),y)
    def test_missing(self): self.assertEqual(traverse(graph([],0),'x',['depends on']),[])
    def test_direction(self): self.assertEqual(traverse(graph([('a','r','b')]),'b',['r']),[])
    def test_relation(self): self.assertEqual(traverse(graph([('a','r','b')]),'a',['s']),[])
    def test_metrics(self): self.assertEqual(metrics([1],{1,2}),(.5,0.))
if __name__=='__main__': unittest.main()
