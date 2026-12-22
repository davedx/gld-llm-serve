"""Unit and E2E tests for IP rate limiting, proxy IP headers, and built-in web UI serving (CPU-only)."""
from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from gld_serve.backends.mlx_metal import MLXMetalBackend
from gld_serve.core.bundle import load_bundle
from gld_serve.core.engine import InferenceEngine
from gld_serve.core.logger import RequestLogger
from gld_serve.core.protocol import HTTPServer
from gld_serve.core.ratelimit import IPRateLimiter

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "tiny_engram_v1"


async def _raw_http(
    port: int,
    method: str,
    path: str,
    *,
    body: dict | None = None,
    extra_headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        raw_body = b"" if body is None else json.dumps(body).encode("utf-8")
        hdrs = {
            "Host": f"127.0.0.1:{port}",
            "Content-Type": "application/json",
            "Content-Length": str(len(raw_body)),
            "Connection": "close",
        }
        if extra_headers:
            hdrs.update(extra_headers)
        req_str = f"{method} {path} HTTP/1.1\r\n" + "".join(f"{k}: {v}\r\n" for k, v in hdrs.items()) + "\r\n"
        writer.write(req_str.encode("ascii") + raw_body)
        await writer.drain()

        head = await reader.readuntil(b"\r\n\r\n")
        lines = head.decode("latin-1").split("\r\n")
        status = int(lines[0].split(" ")[1])
        headers = {}
        for ln in lines[1:]:
            if ln:
                k, _, v = ln.partition(":")
                headers[k.strip().lower()] = v.strip()
        rest = await reader.read()
        return status, headers, rest
    finally:
        writer.close()
        await writer.wait_closed()


class TestIPRateLimiterUnit(unittest.TestCase):
    def test_sliding_window_rpm_and_recovery(self):
        rl = IPRateLimiter(requests_per_minute=2, max_concurrent_per_ip=5, window_seconds=60.0)
        self.assertTrue(rl.acquire("1.2.3.4", now=100.0).allowed)
        rl.release("1.2.3.4")
        self.assertTrue(rl.acquire("1.2.3.4", now=110.0).allowed)
        rl.release("1.2.3.4")

        d = rl.acquire("1.2.3.4", now=120.0)
        self.assertFalse(d.allowed)
        self.assertEqual(d.retry_after_s, 40)
        self.assertEqual(rl.rejected_rpm, 1)

        # Different IP is unaffected
        self.assertTrue(rl.acquire("5.6.7.8", now=120.0).allowed)
        rl.release("5.6.7.8")

        # After window expires (t=161 > 100 + 60), IP is allowed again
        self.assertTrue(rl.acquire("1.2.3.4", now=161.0).allowed)
        rl.release("1.2.3.4")

    def test_concurrency_limit_and_release(self):
        rl = IPRateLimiter(requests_per_minute=100, max_concurrent_per_ip=1)
        self.assertTrue(rl.acquire("9.9.9.9", now=10.0).allowed)
        d = rl.acquire("9.9.9.9", now=10.1)
        self.assertFalse(d.allowed)
        self.assertEqual(rl.rejected_concurrency, 1)

        rl.release("9.9.9.9")
        self.assertTrue(rl.acquire("9.9.9.9", now=10.2).allowed)
        rl.release("9.9.9.9")

    def test_proxy_header_trust_boundary(self):
        hdrs = {"cf-connecting-ip": "203.0.113.5", "x-forwarded-for": "198.51.100.7, 10.0.0.1"}
        rl_untrusted = IPRateLimiter(trust_proxy=False)
        self.assertEqual(rl_untrusted.extract_ip("127.0.0.1", hdrs), "127.0.0.1")

        rl_trusted = IPRateLimiter(trust_proxy=True)
        self.assertEqual(rl_trusted.extract_ip("127.0.0.1", hdrs), "203.0.113.5")
        self.assertEqual(
            rl_trusted.extract_ip("127.0.0.1", {"x-forwarded-for": "198.51.100.7, 10.0.0.1"}),
            "198.51.100.7",
        )


class TestWebUIAndRateLimitHTTP(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        bundle = load_bundle(FIXTURE)
        backend = MLXMetalBackend(device="cpu")
        self.engine = InferenceEngine(
            bundle,
            backend,
            kv_pool_mb=8.0,
            block_size=8,
            max_slots=8,
            max_batch_tokens=64,
            max_prefill_chunk=16,
            kv_dtype="float32",
        )
        self._tmpdir = tempfile.TemporaryDirectory()
        self.log_path = Path(self._tmpdir.name) / "requests.jsonl"
        self.logger = RequestLogger(self.log_path)
        self.limiter = IPRateLimiter(requests_per_minute=2, max_concurrent_per_ip=2, trust_proxy=True)
        self.server = HTTPServer(
            self.engine,
            host="127.0.0.1",
            port=0,
            served_name="gld-350m-test",
            serve_ui=True,
            rate_limiter=self.limiter,
            max_request_tokens=4,
            request_logger=self.logger,
        )
        await self.server.start()
        self.port = self.server.bound_port

    async def asyncTearDown(self):
        await self.server.stop()
        self._tmpdir.cleanup()

    async def test_serves_web_ui_assets_with_security_headers(self):
        for path, expected_ct, snippet in (
            ("/", "text/html", b"chats are recorded for training and model improvement"),
            ("/style.css", "text/css", b"--accent: #c8501e"),
            ("/app.js", "application/javascript", b"casimir_chat_v1"),
            ("/favicon.svg", "image/svg+xml", b"<svg"),
        ):
            st, hdrs, body = await _raw_http(self.port, "GET", path)
            self.assertEqual(st, 200, f"GET {path} failed")
            self.assertIn(expected_ct, hdrs.get("content-type", ""))
            self.assertEqual(hdrs.get("x-content-type-options"), "nosniff")
            self.assertEqual(hdrs.get("x-frame-options"), "DENY")
            self.assertIn(snippet, body)

    async def test_http_rate_limit_by_ip_and_max_tokens_clamp(self):
        payload = {
            "messages": [{"role": "user", "content": "Hoi"}],
            "max_tokens": 9999,  # must be clamped to max_request_tokens=4
            "temperature": 0.0,
            "stream": False,
        }
        ip_a = {"CF-Connecting-IP": "203.0.113.10"}
        ip_b = {"CF-Connecting-IP": "203.0.113.20"}

        st1, _, b1 = await _raw_http(self.port, "POST", "/v1/chat/completions", body=payload, extra_headers=ip_a)
        self.assertEqual(st1, 200)
        self.assertLessEqual(json.loads(b1)["usage"]["completion_tokens"], 4)

        st2, _, _ = await _raw_http(self.port, "POST", "/v1/chat/completions", body=payload, extra_headers=ip_a)
        self.assertEqual(st2, 200)

        # 3rd request from ip_a within 60s -> 429 Too Many Requests with Retry-After
        st3, hdrs3, b3 = await _raw_http(self.port, "POST", "/v1/chat/completions", body=payload, extra_headers=ip_a)
        self.assertEqual(st3, 429)
        self.assertIn("retry-after", hdrs3)
        self.assertEqual(json.loads(b3)["error"]["type"], "rate_limit_error")

        # ip_b is still allowed immediately
        st4, _, _ = await _raw_http(self.port, "POST", "/v1/chat/completions", body=payload, extra_headers=ip_b)
        self.assertEqual(st4, 200)

        # Metrics reflect rejection
        st_m, _, bm = await _raw_http(self.port, "GET", "/metrics?format=prometheus")
        self.assertEqual(st_m, 200)
        self.assertIn("gld_serve_rate_limit_rejected_rpm_total 1", bm.decode("utf-8"))

        # Verify structured JSONL request log captured all 4 requests (including raw IP + 429)
        rows = [json.loads(ln) for ln in self.log_path.read_text().splitlines() if ln.strip()]
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0]["client_ip"], "203.0.113.10")
        self.assertEqual(rows[0]["status"], 200)
        self.assertEqual(rows[0]["endpoint"], "/v1/chat/completions")
        self.assertEqual(rows[0]["messages"], payload["messages"])
        self.assertIsInstance(rows[0]["response"], str)
        self.assertGreater(rows[0]["prompt_tokens"], 0)
        self.assertIsNotNone(rows[0]["ttft_ms"])
        self.assertEqual(rows[2]["status"], 429)
        self.assertEqual(rows[2]["finish_reason"], "rate_limited")
        self.assertEqual(rows[2]["client_ip"], "203.0.113.10")
        self.assertEqual(rows[3]["client_ip"], "203.0.113.20")
        self.assertEqual(rows[3]["status"], 200)

    async def test_streaming_chat_logs_full_response_and_ttft(self):
        payload = {
            "messages": [{"role": "user", "content": "De Nederlandse taal"}],
            "max_tokens": 4,
            "temperature": 0.0,
            "stream": True,
        }
        st, _, _ = await _raw_http(
            self.port, "POST", "/v1/chat/completions", body=payload,
            extra_headers={"CF-Connecting-IP": "198.51.100.42", "User-Agent": "TestClient/1.0"},
        )
        self.assertEqual(st, 200)
        rows = [json.loads(ln) for ln in self.log_path.read_text().splitlines() if ln.strip()]
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertTrue(r["stream"])
        self.assertEqual(r["client_ip"], "198.51.100.42")
        self.assertEqual(r["user_agent"], "TestClient/1.0")
        self.assertEqual(r["status"], 200)
        self.assertGreater(r["completion_tokens"], 0)
        self.assertGreater(len(r["response"]), 0)
        self.assertIsNotNone(r["ttft_ms"])
        self.assertGreaterEqual(r["latency_ms"], r["ttft_ms"])

    async def test_no_ui_mode_returns_404_at_root(self):
        srv_no_ui = HTTPServer(self.engine, host="127.0.0.1", port=0, serve_ui=False)
        await srv_no_ui.start()
        try:
            st, _, _ = await _raw_http(srv_no_ui.bound_port, "GET", "/")
            self.assertEqual(st, 404)
        finally:
            # Close socket without stopping shared self.engine
            srv_no_ui._server.close()
            await srv_no_ui._server.wait_closed()


if __name__ == "__main__":
    unittest.main()
