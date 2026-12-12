"""Unit tests for the LLM Persistent Resource Lab."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import resource_manager  # noqa: E402


class TestPersistentResourceLab(unittest.TestCase):
    def test_resource_manager_dependency_invalidation(self):
        config = {
            "model": "model-v1",
            "dtype": "float16",
            "cache_capacity": 4096,
            "attention_backend": "backend-a",
            "max_batch_size": 16,
        }
        manager = resource_manager.ResourceManager()
        cases = [
            ("Cold start", {}, 10.0, [], ["weights", "kv_cache", "kernels", "graphs"]),
            ("Identical restart", {}, 0.0, ["weights", "kv_cache", "kernels", "graphs"], []),
            ("Backend change", {"attention_backend": "backend-b"}, 5.0, ["weights", "kv_cache"], ["kernels", "graphs"]),
            ("Cache change", {"cache_capacity": 8192}, 4.0, ["weights", "kernels"], ["kv_cache", "graphs"]),
            ("Model change", {"model": "model-v2"}, 8.0, ["kernels"], ["weights", "kv_cache", "graphs"]),
        ]
        with mock.patch.object(resource_manager, "sleep", return_value=None):
            for label, changes, expected_cost, expected_reused, expected_rebuilt in cases:
                with self.subTest(case=label):
                    config.update(changes)
                    result = manager.initialize(config)
                    self.assertEqual(result["simulated_cost"], expected_cost)
                    self.assertEqual(result["reused"], expected_reused)
                    self.assertEqual(result["rebuilt"], expected_rebuilt)

    def test_dtype_change_rebuilds_everything(self):
        config = {
            "model": "model-v1",
            "dtype": "float16",
            "cache_capacity": 4096,
            "attention_backend": "backend-a",
            "max_batch_size": 16,
        }
        manager = resource_manager.ResourceManager()
        with mock.patch.object(resource_manager, "sleep", return_value=None):
            manager.initialize(config)
            config["dtype"] = "bfloat16"
            result = manager.initialize(config)
            self.assertEqual(result["simulated_cost"], 10.0)
            self.assertEqual(result["reused"], [])
            self.assertEqual(result["rebuilt"], ["weights", "kv_cache", "kernels", "graphs"])

    def test_saved_restart_results_invariants(self):
        data = json.loads((LAB_DIR / "results" / "restart.json").read_text(encoding="utf-8"))
        self.assertGreater(data["owner_setup"], 0.0)
        self.assertEqual(len(data["cold"]), 5)
        self.assertEqual(len(data["warm"]), 5)
        for cold, warm in zip(data["cold"], data["warm"]):
            self.assertTrue(np.isclose(cold["checksum"], warm["checksum"]))
        cold_init = np.median([x["initialization"] for x in data["cold"]])
        warm_init = np.median([x["initialization"] for x in data["warm"]])
        cold_total = np.median([x["total"] for x in data["cold"]])
        warm_total = np.median([x["total"] for x in data["warm"]])
        self.assertLess(warm_init, cold_init)
        self.assertLess(warm_total, cold_total)

    def test_saved_resources_results(self):
        rows = json.loads((LAB_DIR / "results" / "resources.json").read_text(encoding="utf-8"))
        self.assertEqual([r["simulated_cost"] for r in rows], [10.0, 0.0, 5.0, 4.0, 8.0])


if __name__ == "__main__":
    unittest.main()
