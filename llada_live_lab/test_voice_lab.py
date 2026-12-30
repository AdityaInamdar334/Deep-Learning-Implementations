import unittest
from voice_lab import simulate, SCENARIOS, POLICIES, Request

class TestLab(unittest.TestCase):
    def test_single(self):
        for policy in POLICIES:
            s, _, _ = simulate(SCENARIOS["single"], policy)
            self.assertEqual((s["mean_ack_ms"], s["results_heard"], s["stale_results"]),
                             (150, 1, 0))

    def test_turn_change(self):
        reqs=SCENARIOS["change_during_ack"]
        a, _, _=simulate(reqs, "blocking")
        b, _, _=simulate(reqs, "duplex_unguarded")
        c, _, _=simulate(reqs, "duplex_guarded")
        self.assertGreater(a["max_ack_ms"], b["max_ack_ms"])
        self.assertEqual(b["stale_results"], 1)
        self.assertEqual(c["stale_results"], 0)
        self.assertEqual(c["stale_results_dropped"], 1)
        self.assertEqual(c["audio_cleared_ms"], 300)

    def test_rapid_changes(self):
        s, _, _=simulate(SCENARIOS["rapid_changes"], "duplex_guarded")
        self.assertEqual(s["stale_results_dropped"], 2)
        self.assertEqual(s["results_heard"], 1)
        self.assertEqual(s["heard_acks"], 3)

    def test_arrival_wins_tie(self):
        reqs=[Request("A",0,800), Request("B",800,900)]
        s, _, _=simulate(reqs,"duplex_guarded")
        self.assertEqual(s["stale_results_dropped"], 1)

    def test_clears_already_playing_result(self):
        reqs=[Request("A",0,800), Request("B",1000,900)]
        s, _, speech=simulate(reqs,"duplex_guarded")
        old=next(x for x in speech if x["request"]=="A" and x["kind"]=="result")
        self.assertEqual(old["end_ms"],1000)
        self.assertEqual(s["audio_cleared_ms"],300)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            simulate([Request("A",0,0)],"duplex_guarded")

if __name__=="__main__":
    unittest.main()
