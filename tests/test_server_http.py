"""HTTP 控制台的输入校验与错误状态回归测试（不调用本地模型）。"""
from __future__ import annotations

import json
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from ethgate import server


class ServerHttpValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=3)

    def request(self, path, method="GET", raw=None, headers=None):
        url = f"http://127.0.0.1:{self.port}{path}"
        req = urllib.request.Request(url, data=raw, headers=headers or {}, method=method)
        try:
            with self.opener.open(req, timeout=10) as res:
                return res.status, res.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode("utf-8", "replace")

    def test_missing_live_session_returns_404(self):
        status, text = self.request("/api/live/session/does-not-exist-qa")
        self.assertEqual(status, 404)
        data = json.loads(text)
        self.assertEqual(data.get("error"), "session not found")

    def test_malformed_json_returns_400_without_traceback(self):
        status, text = self.request(
            "/api/live/start", "POST", b"{bad",
            {"Content-Type": "application/json"},
        )
        self.assertEqual(status, 400)
        data = json.loads(text)
        self.assertIn("error", data)
        self.assertNotIn("traceback", data)

    def test_non_object_body_returns_400(self):
        status, text = self.request(
            "/api/live/start", "POST", b"[]",
            {"Content-Type": "application/json"},
        )
        self.assertEqual(status, 400)
        self.assertNotIn("traceback", json.loads(text))

    def test_gate_check_rejects_wrong_types_and_invalid_fields(self):
        for body in (
            {"mod": "not-an-object", "state": {}},
            {"mod": {}, "state": "not-an-object"},
            {"mod": {"layer": "不存在的层"}, "state": {}},
        ):
            raw = json.dumps(body).encode()
            status, text = self.request(
                "/api/gate/check", "POST", raw, {"Content-Type": "application/json"}
            )
            self.assertEqual(status, 400, body)
            self.assertNotIn("traceback", json.loads(text))

    def test_live_start_rejects_invalid_options(self):
        bad_bodies = [
            {"mode": "offline", "scenario": "speed", "gate_mode": "weird"},
            {"mode": "offline", "scenario": "speed", "generations": "abc"},
            {"mode": "offline", "scenario": "speed", "speed": -1},
            {"mode": "offline", "scenario": "speed", "pressure": "yes"},
        ]
        for body in bad_bodies:
            raw = json.dumps(body).encode()
            status, text = self.request(
                "/api/live/start", "POST", raw, {"Content-Type": "application/json"}
            )
            self.assertEqual(status, 409, body)
            self.assertNotIn("traceback", json.loads(text))

    def test_adjudicate_non_string_reason_does_not_crash(self):
        raw = json.dumps({"mod_id": "m", "decision": "拒绝", "reason": 123}).encode()
        status, text = self.request(
            "/api/adjudicate", "POST", raw, {"Content-Type": "application/json"}
        )
        self.assertEqual(status, 200)
        self.assertFalse(json.loads(text).get("ok"))


if __name__ == "__main__":
    unittest.main()
