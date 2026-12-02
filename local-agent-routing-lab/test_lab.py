import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab import simulate,route,train_policy
from live import valid_ids,total,tasks
class Tests(unittest.TestCase):
 def test_reproducible(self):
  for a,b in zip(simulate(1),simulate(1)):np.testing.assert_array_equal(a,b)
 def test_route(self):
  o=np.array([0,1,2]); s=np.eye(3,dtype=bool); y,c=route(o,s,[0,1,2]);self.assertTrue(y.all());self.assertEqual(c.tolist(),[1,3,3])
 def test_policy(self):
  _,o,s=simulate(123,6000);self.assertEqual(len(train_policy(o,s)),3)
 def test_ids(self):
  rows=[{'id':1,'amount':5}];self.assertEqual(total(valid_ids({'ids':[1]},rows),rows),5)
  for ids in ([1,1],[2],[True]):
   with self.assertRaises(ValueError):valid_ids({'ids':ids},rows)
 def test_gold(self):
  for t in tasks(42,20):
   expected=sum(r['amount'] for r in t['rows'] if r['team']=='A' and r['status']=='paid') if t['complex'] else t['rows'][0]['amount'];self.assertEqual(t['gold'],expected)
