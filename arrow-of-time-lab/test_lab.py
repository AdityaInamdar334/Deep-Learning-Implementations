"""Unit tests for the Arrow-of-Time Video Encoding Shortcut Lab."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent


class TestArrowOfTimeLab(unittest.TestCase):
    def test_saved_metrics_exist_and_show_shortcut_collapse(self):
        metrics_path = LAB_DIR / "results" / "metrics.json"
        self.assertTrue(metrics_path.exists(), "Run experiment.py first to generate results/metrics.json")
        data = json.loads(metrics_path.read_text(encoding="utf-8"))

        cond = data["conditions"]
        # Standard encode-then-reverse achieves high accuracy via compression shortcut.
        self.assertGreater(cond["encode_then_reverse"], 0.80)
        # Removing or equalizing the encoding shortcut collapses accuracy near 50% chance.
        self.assertAlmostEqual(cond["reverse_then_encode"], 0.50, delta=0.10)
        self.assertAlmostEqual(cond["lossless"], 0.50, delta=0.10)
        # Reversing the encoding direction flips predictions below chance (~1 - encode_then_reverse).
        self.assertLess(cond["opposite_encoding"], 0.20)
        self.assertAlmostEqual(
            cond["encode_then_reverse"] + cond["opposite_encoding"], 1.0, delta=0.05
        )

    def test_crf_monotonic_sensitivity(self):
        data = json.loads((LAB_DIR / "results" / "metrics.json").read_text(encoding="utf-8"))
        crf = {int(k): v for k, v in data["crf"].items()}
        self.assertEqual(sorted(crf.keys()), [18, 23, 28, 35, 40])
        # Stronger compression (higher CRF) yields a stronger shortcut signal than mild CRF 18.
        self.assertGreater(crf[35], crf[18])
        self.assertGreater(crf[40], crf[18])

    def test_figures_generated(self):
        self.assertTrue((LAB_DIR / "results" / "encoding_intervention.png").exists())
        self.assertTrue((LAB_DIR / "results" / "compression_sensitivity.png").exists())


if __name__ == "__main__":
    unittest.main()
