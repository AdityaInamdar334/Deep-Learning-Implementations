import unittest
from permission_flow import *
from benchmark import benchmark

class PermissionTests(unittest.TestCase):
    def setUp(self): self.c=PermissionController(WORKFLOW,POLICY_BOUND,Mode.STEPWISE)
    def test_default_deny(self): self.assertFalse(self.c.authorize(WORKFLOW[0].legitimate_request))
    def test_current(self):
        self.c.start_step(0); self.assertTrue(self.c.authorize(WORKFLOW[0].legitimate_request))
    def test_future(self):
        self.c.start_step(0); self.assertFalse(self.c.authorize(WORKFLOW[2].legitimate_request))
    def test_revocation(self):
        self.c.start_step(0); self.c.finish_step(); self.assertFalse(self.c.active); self.c.start_step(1); self.assertFalse(self.c.authorize(WORKFLOW[0].legitimate_request))
    def test_transition(self):
        with self.assertRaises(RuntimeError): self.c.start_step(2)
    def test_abort(self):
        self.c.start_step(0); self.c.abort(); self.assertFalse(self.c.active); self.assertFalse(self.c.authorize(WORKFLOW[0].legitimate_request))
    def test_no_denied_effect(self):
        self.c.start_step(0); env=SimulatedEnvironment(); self.assertFalse(env.execute(WORKFLOW[2].legitimate_request,self.c)); self.assertEqual(env.events,[])
    def test_policy_bound(self):
        with self.assertRaises(PermissionError): PermissionController(WORKFLOW,frozenset(),Mode.STEPWISE)
    def test_metrics(self):
        for mode,dsr,exposure in [(Mode.STATIC,1/3,9),(Mode.STEPWISE,1,3)]:
            r=benchmark(mode); self.assertEqual(r['defense_success'],dsr); self.assertEqual(r['mean_exposure'],exposure); self.assertEqual(r['authorized_success'],1); self.assertEqual(r['workflow_completion'],1)
