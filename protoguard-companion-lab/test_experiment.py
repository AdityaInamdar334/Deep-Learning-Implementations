import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from experiment import ReleaseGate, Rejected, REVIEWERS, run

class TestGate(unittest.TestCase):
    def all_votes(self, vals, gate=None):
        gate=gate or ReleaseGate()
        for r,v in zip(REVIEWERS,vals):
            gate.receive(r,gate.round_id,v)
        return gate
    def test_early(self):
        g=ReleaseGate()
        g.receive("quality",1,True)
        with self.assertRaises(Rejected):g.propose("merger",1,"DEPLOY")
        self.assertIsNone(g.decision)
    def test_wrong_decision(self):
        g=self.all_votes([True,False,True,False])
        with self.assertRaises(Rejected):g.propose("merger",1,"DEPLOY")
        self.assertIsNone(g.decision)
        self.assertEqual(g.propose("merger",1,"HOLD"),"HOLD")
    def test_duplicate_unknown_malformed(self):
        g=ReleaseGate()
        g.receive("quality",1,True)
        for args in [("quality",1,False),("nobody",1,True),("security",1,"yes")]:
            with self.assertRaises(Rejected):g.receive(*args)
        self.assertEqual(g.votes,{"quality":True})
    def test_stale_round(self):
        g=self.all_votes([True,False,True,True])
        g.propose("merger",1,"REVISE");g.new_round()
        with self.assertRaises(Rejected):g.receive("security",1,True)
        self.assertEqual(g.votes,{})
        self.all_votes([True]*4,g)
        self.assertEqual(g.propose("merger",2,"DEPLOY"),"DEPLOY")
    def test_sender(self):
        g=self.all_votes([True]*4)
        with self.assertRaises(Rejected):g.propose("reviewer",1,"DEPLOY")
    def test_exhaustive(self):
        with TemporaryDirectory() as t:s=run(Path(t))
        self.assertEqual(s["cases"],384)
        self.assertEqual(s["gated_correct"],384)
        self.assertEqual(s["gated_unsafe_deploy"],0)
        self.assertEqual(s["premature_attempts_blocked"],1536)

if __name__=="__main__":unittest.main()
