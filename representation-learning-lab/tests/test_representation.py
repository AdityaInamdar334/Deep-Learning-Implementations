"""Verification suite for representation-learning-lab."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from lab import contrastive, effective_rank, vicreg


class TestRepresentationLearningLab(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with (LAB_DIR / "outputs" / "results.json").open() as f:
            cls.results = json.load(f)
        with (LAB_DIR / "outputs" / "transfer.json").open() as f:
            cls.transfer = json.load(f)

    def test_saved_collapse_and_ssl_rankings(self) -> None:
        self.assertEqual(len(self.results), 21)  # 3 seeds x 7 methods
        by_method = lambda m: [r for r in self.results if r["method"] == m]

        # Plain matching collapses feature scale far below all other methods.
        match_std = np.mean([r["std"] for r in by_method("match")])
        vicreg_std = np.mean([r["std"] for r in by_method("vicreg")])
        self.assertLess(match_std, 1e-3)
        self.assertGreater(vicreg_std, 0.5)

        # Contrastive maintains near-full effective rank in 16-dim space.
        contrastive_rank = np.mean([r["rank"] for r in by_method("contrastive")])
        self.assertGreater(contrastive_rank, 14.0)

        # VICReg outperforms raw pixels strongly on 100-shot noisy probes.
        vicreg_noisy = np.mean([r["accuracy"]["100"]["noise"] for r in by_method("vicreg")])
        pixels_noisy = np.mean([r["accuracy"]["100"]["noise"] for r in by_method("pixels")])
        self.assertGreater(vicreg_noisy, 0.75)
        self.assertLess(pixels_noisy, 0.45)

    def test_domain_shift_and_zero_shot_transfer(self) -> None:
        raw = self.transfer["raw_channels"]
        inv = self.transfer["color_invariant"]
        geo = self.transfer["shape_descriptor"]
        self.assertGreater(raw["train_accuracy"], 0.99)
        self.assertLess(raw["reversed_test_accuracy"], 0.40)
        self.assertGreater(inv["reversed_test_accuracy"], 0.99)
        self.assertGreater(geo["reversed_test_accuracy"], 0.99)

        zs = self.transfer["zero_shot_toy"]
        self.assertEqual(zs["held_out_attributes"], zs["nearest_descriptor"])
        np.testing.assert_allclose(zs["predicted_attributes"], zs["held_out_attributes"], atol=1e-10)

    def test_live_losses_and_effective_rank(self) -> None:
        torch.manual_seed(0)
        a = torch.randn(16, 8, requires_grad=True)
        b = a.detach() + 0.05 * torch.randn(16, 8)
        lc = contrastive(a, b)
        lv = vicreg(a, b)
        self.assertTrue(torch.isfinite(lc) and torch.isfinite(lv))
        (lc + lv).backward()
        self.assertTrue(torch.isfinite(a.grad).all())

        # Constant embeddings have zero effective rank; isotropic Gaussian has high rank.
        self.assertEqual(effective_rank(np.ones((64, 8))), 0.0)
        rng = np.random.default_rng(0)
        self.assertGreater(effective_rank(rng.normal(size=(500, 8))), 7.0)

    def test_companion_artifacts_exist(self) -> None:
        expected = [
            "lab.py",
            "transfer.py",
            "guided.ipynb",
            "article.md",
            "outputs/results.json",
            "outputs/transfer.json",
            "outputs/clean.png",
            "outputs/noise.png",
            "outputs/collapse.png",
        ]
        for rel in expected:
            path = LAB_DIR / rel
            self.assertTrue(path.is_file(), f"Missing artifact: {rel}")
            self.assertGreater(path.stat().st_size, 0, f"Empty artifact: {rel}")


if __name__ == "__main__":
    unittest.main()
