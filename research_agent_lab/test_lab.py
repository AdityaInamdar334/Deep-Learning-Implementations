"""Unit tests for the Mini Research-Agent Lab."""
from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import lab  # noqa: E402


class TestResearchAgentLab(unittest.TestCase):
    def test_grid_and_distance(self):
        self.assertEqual(len(lab.GRID), 4 * 3 * 3 * 3)
        self.assertEqual(lab.distance((1, 2, 3, 4), (1, 2, 3, 4)), 0)
        self.assertEqual(lab.distance((1, 2, 3, 4), (9, 2, 8, 4)), 2)

    def test_model_and_train_smoke(self):
        torch.manual_seed(0)
        vocab = 16
        split = torch.randint(0, vocab, (256,))
        data = (split, split, split, vocab)
        args = SimpleNamespace(device="cpu", block=16, batch=4, steps=2, eval_batches=2)
        res = lab.train(lab.GRID[0], seed=42, data=data, args=args, test=True)
        self.assertIsNotNone(res["val_loss"])
        self.assertIsNotNone(res["test_loss"])
        self.assertEqual(res["tokens"], 2 * 16 * 4)

    def test_choose_local_explore_and_agent_fallback(self):
        rng = random.Random(42)
        remaining = lab.GRID.copy()
        first = remaining.pop(0)
        history = [{"config": dict(zip(lab.KEYS, first)), "val_loss": 2.5}]

        cfg_local, hyp_local, fb_local = lab.choose("local", history, remaining, rng, SimpleNamespace())
        self.assertEqual(lab.distance(cfg_local, first), 1)
        self.assertFalse(fb_local)
        self.assertIn("neighbor", hyp_local)

        bad_args = SimpleNamespace(model="none", url="http://127.0.0.1:1", seed=42)
        cfg_ag, hyp_ag, fb_ag = lab.choose("agent", history, remaining, rng, bad_args)
        self.assertIn(cfg_ag, remaining)
        self.assertTrue(fb_ag)
        self.assertTrue(hyp_ag.startswith("Fallback:"))


if __name__ == "__main__":
    unittest.main()
