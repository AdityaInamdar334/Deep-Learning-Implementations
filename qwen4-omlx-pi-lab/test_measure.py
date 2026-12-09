"""Unit tests for measure.py and the starter task fixture baseline."""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import measure  # noqa: E402


class TestMeasureLab(unittest.TestCase):
    def test_local_url_validation(self):
        self.assertEqual(measure.local_url("http://127.0.0.1:8000/v1/"), "http://127.0.0.1:8000/v1")
        self.assertEqual(measure.local_url("http://localhost:8000/v1"), "http://localhost:8000/v1")
        self.assertEqual(measure.local_url("http://[::1]:8000/v1"), "http://[::1]:8000/v1")

        bad_urls = [
            "https://127.0.0.1:8000/v1",
            "http://example.com:8000/v1",
            "http://user:pass@127.0.0.1:8000/v1",
            "http://127.0.0.1:8000/v2",
            "http://127.0.0.1:8000/v1?x=1",
            "http://127.0.0.1:8000/v1#frag",
        ]
        for bad in bad_urls:
            with self.subTest(url=bad):
                with self.assertRaises(argparse.ArgumentTypeError):
                    measure.local_url(bad)

    def test_read_stream_timings_and_usage(self):
        times = iter([1.05, 1.25])
        lines = [
            b'data: {"choices":[{"delta":{"content":"   "}}]}\n',
            b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n',
            b'data: {"choices":[{"delta":{"content":" world"},"finish_reason":"stop"}],'
            b'"usage":{"prompt_tokens":512,"completion_tokens":24,'
            b'"prompt_tokens_details":{"cached_tokens":480}}}\n',
            b"data: [DONE]\n",
        ]
        result = measure.read_stream(lines, start=1.0, clock=lambda: next(times))
        self.assertEqual(result["first_visible_ms"], 50.0)
        self.assertEqual(result["wall_ms"], 250.0)
        self.assertEqual(result["prompt_tokens"], 512)
        self.assertEqual(result["completion_tokens"], 24)
        self.assertEqual(result["reported_cached_tokens"], 480)
        self.assertEqual(result["finish_reason"], "stop")

    def test_read_stream_errors_and_truncation(self):
        with self.assertRaises(RuntimeError):
            measure.read_stream([b'data: {"error":"boom"}\n'], start=0.0, clock=lambda: 0.1)
        with self.assertRaises(RuntimeError):
            measure.read_stream([b'data: {"choices":[{"delta":{"content":"hi"}}]}\n'], start=0.0, clock=lambda: 0.1)

    def test_write_pi_config_exclusive_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "models.json"
            args = SimpleNamespace(
                base_url="http://127.0.0.1:8000/v1",
                model="Qwen4-35B-A3B-4bit-text",
                context_window=16384,
                pi_config=cfg_path,
            )
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("OMLX_API_KEY", None)
                measure.write_pi_config(args)

            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            provider = data["providers"]["omlx-lab"]
            self.assertEqual(provider["baseUrl"], "http://127.0.0.1:8000/v1")
            self.assertEqual(provider["apiKey"], "local")
            self.assertFalse(provider["authHeader"])
            self.assertEqual(provider["models"][0]["id"], "Qwen4-35B-A3B-4bit-text")
            self.assertEqual(provider["models"][0]["contextWindow"], 16384)

            with self.assertRaises(FileExistsError):
                measure.write_pi_config(args)

    def test_starter_fixture_preserves_intentional_bug(self):
        task_dir = LAB_DIR / "task"
        sys.path.insert(0, str(task_dir))
        try:
            suite = unittest.defaultTestLoader.discover(str(task_dir), pattern="test_*.py")
            result = unittest.TextTestRunner(stream=io.StringIO()).run(suite)
            self.assertEqual(result.testsRun, 5)
            self.assertEqual(len(result.failures), 2)
            self.assertEqual(len(result.errors), 0)
        finally:
            sys.path.remove(str(task_dir))


if __name__ == "__main__":
    unittest.main()
