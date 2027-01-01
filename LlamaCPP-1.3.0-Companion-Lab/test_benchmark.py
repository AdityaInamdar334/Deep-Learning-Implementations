"""Mock protocol tests, not real inference."""
import json, threading, unittest
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from benchmark import complete,metric_value,make_prompt

class Mock(BaseHTTPRequestHandler):
    def log_message(self,*a): pass
    def do_GET(self):
        self.send_response(200);self.end_headers()
        self.wfile.write(b"llamacpp:prompt_cache_disk_loads_total 1\n")
    def do_POST(self):
        payload=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200);self.end_headers()
        if self.path=="/tokenize":
            self.wfile.write(json.dumps({"tokens":list(range(4096))}).encode());return
        assert payload["cache_prompt"] and payload["stream"]
        for obj in [dict(content="hi",stop=False),dict(content="",stop=True,timings=dict(cache_n=100,prompt_n=1,predicted_n=1,prompt_ms=5,predicted_per_second=40))]:
            self.wfile.write(("data: "+json.dumps(obj)+"\n\n").encode())
        self.wfile.write(b"data: [DONE]\n\n")
class Tests(unittest.TestCase):
    def test_metric(self):
        self.assertEqual(metric_value("x{a=\"a\"} 4\nx{a=\"b\"} 2\nx_other 9","x"),6)
    def test_missing_metric(self):self.assertIsNone(metric_value("x_other 7","x"))
    def test_protocol(self):
        h=ThreadingHTTPServer(("127.0.0.1",0),Mock)
        t=threading.Thread(target=h.serve_forever,daemon=True);t.start()
        try:
            base=f"http://127.0.0.1:{h.server_port}"
            tokens=make_prompt(base,2048);self.assertEqual(len(tokens),2048)
            r=complete(base,tokens,32,5)
            self.assertEqual(r["cache_n"],100);self.assertEqual(r["disk_load_delta"],0)
            self.assertIsNotNone(r["first_text_ms"]);self.assertEqual(r["prompt_n"],1)
        finally:h.shutdown();h.server_close();t.join()
if __name__=="__main__":unittest.main()
