"""Exercise the client over loopback using a deterministic server fixture."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Thread
import unittest

import bench


class FixtureHandler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def send_data(self, content, kind):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        if self.path != "/props":
            self.send_error(404)
            return
        data = {"model_alias": "synthetic fixture", "default_generation_settings": {"n_ctx": 20000}}
        self.send_data(json.dumps(data).encode(), "application/json")

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            tokens = list(payload["content"].encode())
            if payload["add_special"]:
                tokens.insert(0, 999)
            self.send_data(json.dumps({"tokens": tokens}).encode(), "application/json")
        elif self.path == "/completion":
            if payload["cache_prompt"] or not payload["stream"] or not payload["ignore_eos"]:
                self.send_error(400)
                return
            prompt_n = len(payload["prompt"])
            predicted_n = payload["n_predict"]
            if self.server.failure == "cached":
                prompt_n -= 1
            if self.server.failure == "short":
                predicted_n -= 1
            events = [
                {"content": "", "stop": False},
                {"content": "synthetic text", "stop": False},
                {"stop": True, "truncated": self.server.failure == "truncated",
                 "timings": {"prompt_n": prompt_n, "predicted_n": predicted_n,
                             "prompt_ms": 50.0, "predicted_ms": 25.0}},
            ]
            stream = "".join("data: " + json.dumps(event) + "\n\n" for event in events)
            self.send_data((stream + "data: [DONE]\n\n").encode(), "text/event-stream")
        else:
            self.send_error(404)


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), FixtureHandler)
        self.server.failure = None
        self.worker = Thread(target=self.server.serve_forever, daemon=True)
        self.worker.start()
        self.port = self.server.server_port

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.worker.join()

    def test_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "results"
            script = Path(__file__).with_name("bench.py")
            subprocess.run([sys.executable, str(script), "--port", str(self.port),
                            "--lengths", "512", "2048", "--repeats", "2",
                            "--output-tokens", "32", "--setup", "SYNTHETIC FIXTURE",
                            "--out", str(out)], check=True, capture_output=True, text=True)
            with (out / "runs.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([int(row["prompt_tokens"]) for row in rows], [512, 2048, 2048, 512])
            self.assertEqual(len((out / "server-timings.jsonl").read_text().splitlines()), 4)
            self.assertIn("SYNTHETIC FIXTURE", (out / "setup.json").read_text())
            self.assertIn("2048 |", (out / "summary.md").read_text())

    def test_full_prompt_lengths_and_shared_suffix(self):
        prompts = bench.build_prompts(self.port, [512, 2048, 8192, 16384])
        self.assertEqual([len(ids) for ids in prompts.values()], [512, 2048, 8192, 16384])
        self.assertEqual(len({tuple(ids[-20:]) for ids in prompts.values()}), 1)

    def test_invalid_measurements(self):
        for mode, message in [("cached", "all 512"), ("truncated", "all 512"), ("short", "32 output")]:
            with self.subTest(mode=mode):
                self.server.failure = mode
                with self.assertRaisesRegex(ValueError, message):
                    bench.measure(self.port, [7] * 512, 32)


if __name__ == "__main__":
    unittest.main()
