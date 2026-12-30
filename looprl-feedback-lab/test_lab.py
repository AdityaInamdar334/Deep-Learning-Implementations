import unittest
from pathlib import Path
from lab import (canonical, stats, select_contexts, advantages, softmax, toy_step,
                 contrast_probability, plurality_credit, simulate, read_jsonl)

class LabTests(unittest.TestCase):
    def test_canonical(self):
        self.assertEqual(canonical("0.50"),canonical("1/2"))
    def test_selected(self):
        rows=read_jsonl(Path(__file__).with_name("example_contexts.jsonl"))
        self.assertEqual([(r["problem_id"],r["loop"]) for r in select_contexts(rows)],
                         [("A",3),("B",4),("D",1)])
    def test_all_wrong_zero_adv(self):
        self.assertEqual(advantages([0]*8),[0]*8)
    def test_all_correct_zero_adv(self):
        self.assertEqual(advantages([1]*8),[0]*8)
    def test_mixed(self):
        a=advantages([1,0,0,0])
        self.assertAlmostEqual(sum(a),0)
        self.assertGreater(a[0],0)
        self.assertLess(a[1],0)
    def test_toy_step(self):
        old=[0.0]*4
        self.assertEqual(toy_step(old,[1,2,3,1],[0]*4),old)
        self.assertGreater(softmax(toy_step(old,[0,1,2,3],[1,0,0,0]))[0],0.25)
    def test_theory(self):
        self.assertAlmostEqual(contrast_probability(0.5),254/256)
        self.assertEqual(contrast_probability(0),0)
    def test_plurality_tie(self):
        self.assertEqual(plurality_credit([0,1,2,3]),.25)
    def test_determinism(self):
        self.assertEqual(simulate("independent_diverse",100,42),
                         simulate("independent_diverse",100,42))
    def test_monte_carlo(self):
        r=simulate("independent_diverse",10000,42)
        self.assertAlmostEqual(r["candidate_accuracy"],.6,delta=.01)
        self.assertAlmostEqual(r["oracle_pass_at_k"],1-.4**8,delta=.005)
    def test_duplicate(self):
        r=dict(problem_id="A",loop=2,target="1",answers=["1"]*8)
        with self.assertRaises(ValueError):select_contexts([r,r])

if __name__=="__main__":unittest.main()
