"""Verification suite for autoencoder-guided-lab."""

import json
import sys
import unittest
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))


class TestAutoencoderGuidedLab(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with (LAB_DIR / "results.json").open() as f:
            cls.exp_a = json.load(f)
        with (LAB_DIR / "probe_results.json").open() as f:
            cls.exp_b = json.load(f)
        with (LAB_DIR / "guided_outputs" / "results.json").open() as f:
            cls.guided = json.load(f)

    def test_experiment_a_reconstruction_rankings(self) -> None:
        means = self.exp_a["means"]
        self.assertEqual(means["Identity"]["clean"], 0.0)
        self.assertGreater(means["Identity"]["noisy"], 0.05)
        # Denoising AE improves noisy reconstruction over standard bottleneck AE.
        self.assertLess(means["Denoising"]["noisy"], means["Bottleneck"]["noisy"])
        # Overcomplete sparse AE achieves the lowest non-identity clean MSE.
        self.assertLess(means["Sparse"]["clean"], 0.01)

    def test_experiment_b_linear_probe_noise_robustness(self) -> None:
        self.assertEqual(self.exp_b["noise"], [0, 0.15, 0.3, 0.5])
        means = self.exp_b["means"]
        # Raw pixels win on clean digits but collapse under sigma=0.5 noise.
        self.assertGreater(means["Pixels"]["accuracy"][0], 0.95)
        self.assertLess(means["Pixels"]["accuracy"][-1], 0.25)
        # PCA and Denoising AE retain substantially higher accuracy at sigma=0.5.
        self.assertGreater(means["PCA"]["accuracy"][-1], 0.60)
        self.assertGreater(means["Denoising AE"]["accuracy"][-1], 0.55)
        self.assertGreater(means["Denoising AE"]["accuracy"][-1], means["Clean AE"]["accuracy"][-1])

    def test_guided_outputs_schema(self) -> None:
        self.assertEqual(self.guided["seed"], 0)
        self.assertEqual(self.guided["noise"], [0, 0.15, 0.3, 0.5])
        expected_models = {"Pixels", "PCA", "Clean AE", "Denoising AE", "Sparse AE", "Masked AE"}
        self.assertEqual(set(self.guided["accuracy"].keys()), expected_models)
        for accs in self.guided["accuracy"].values():
            self.assertEqual(len(accs), 4)

    def test_companion_artifacts_exist(self) -> None:
        expected = [
            "lab.py",
            "probe.py",
            "guided_lab.py",
            "guided_lab.ipynb",
            "article.md",
            "results.json",
            "probe_results.json",
            "guided_outputs/results.json",
            "figures/errors.png",
            "figures/probe_accuracy.png",
            "figures/probe_mse.png",
            "figures/reconstructions.png",
            "guided_outputs/probe_accuracy.png",
            "guided_outputs/reconstructions.png",
            "guided_outputs/vae_samples.png",
        ]
        for rel in expected:
            path = LAB_DIR / rel
            self.assertTrue(path.is_file(), f"Missing artifact: {rel}")
            self.assertGreater(path.stat().st_size, 0, f"Empty artifact: {rel}")


if __name__ == "__main__":
    unittest.main()
