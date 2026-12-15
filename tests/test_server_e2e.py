"""End-to-end async HTTP/1.1 + OpenAI SSE multi-client server tests (strictly CPU)."""
from __future__ import annotations

import asyncio
import json
import unittest
from pathlib import Path

from gld_serve.backends.mlx_metal import MLXMetalBackend
from gld_serve.core.bundle import load_bundle
from gld_serve.core.engine import InferenceEngine
from gld_serve.core.protocol import HTTPServer

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "tiny_engram_v1"


async def _http_request(port: int, method: str, path: str, body: dict | None = None) -> tuple[int, dict[str, str], bytes]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        raw_body = b"" if body is None else json.dumps(body).encode("utf-8")
        req = (
            f"{method} {path} HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(raw_body)}\r\n"
            f"Connection: close\r\n"
            f"\r\n"
        ).encode("ascii") + raw_body
        writer.write(req)
        await writer.drain()

        head = await reader.readuntil(b"\r\n\r\n")
        lines = head.decode("latin-1").split("\r\n")
        status = int(lines[0].split(" ")[1])
        headers = {}
        for ln in lines[1:]:
            if ln:
                k, _, v = ln.partition(":")
                headers[k.strip().lower()] = v.strip()

        if headers.get("transfer-encoding", "").lower() == "chunked":
            chunks = bytearray()
            while True:
                size_line = await reader.readuntil(b"\r\n")
                size = int(size_line.strip(), 16)
                if size == 0:
                    await reader.readexactly(2)
                    break
                chunks.extend(await reader.readexactly(size))
                await reader.readexactly(2)
            return status, headers, bytes(chunks)

        rest = await reader.read()
        return status, headers, rest
    finally:
        writer.close()
        await writer.wait_closed()


class TestHTTPServerE2E(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        bundle = load_bundle(FIXTURE)
        backend = MLXMetalBackend(device="cpu")
        self.engine = InferenceEngine(
            bundle,
            backend,
            kv_pool_mb=8.0,
            block_size=8,
            max_slots=16,
            max_batch_tokens=128,
            max_prefill_chunk=16,
            kv_dtype="float32",
            enable_prefix_cache=True,
        )
        self.server = HTTPServer(self.engine, host="127.0.0.1", port=0, served_name="gld-test")
        await self.server.start()
        self.port = self.server.bound_port

    async def asyncTearDown(self):
        await self.server.stop()

    async def test_health_models_and_metrics(self):
        st, _, body = await _http_request(self.port, "GET", "/health")
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(body)["status"], "ok")

        st, _, body = await _http_request(self.port, "GET", "/v1/models")
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(body)["data"][0]["id"], "gld-test")

        st, _, body = await _http_request(self.port, "GET", "/metrics?format=prometheus")
        self.assertEqual(st, 200)
        self.assertIn("gld_serve_kv_blocks_total", body.decode("utf-8"))

    async def test_eight_concurrent_clients_streaming_and_non_streaming(self):
        async def call_chat(idx: int, stream: bool):
            payload = {
                "model": "gld-test",
                "messages": [
                    {"role": "system", "content": "Je bent een behulpzame assistent."},
                    {"role": "user", "content": f"De Nederlandse taal {idx}"},
                ],
                "max_tokens": 5,
                "temperature": 0.0,
                "stream": stream,
            }
            st, headers, raw = await _http_request(self.port, "POST", "/v1/chat/completions", payload)
            self.assertEqual(st, 200)
            if stream:
                self.assertIn("text/event-stream", headers["content-type"])
                lines = [ln for ln in raw.decode("utf-8").splitlines() if ln.startswith("data: ")]
                self.assertEqual(lines[-1], "data: [DONE]")
                chunks = [json.loads(ln[6:]) for ln in lines[:-1]]
                self.assertEqual(chunks[0]["choices"][0]["delta"].get("role"), "assistant")
                self.assertIsNotNone(chunks[-1]["choices"][0]["finish_reason"])
                return "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
            resp = json.loads(raw)
            self.assertEqual(resp["object"], "chat.completion")
            self.assertGreater(resp["usage"]["completion_tokens"], 0)
            return resp["choices"][0]["message"]["content"]

        tasks = [call_chat(i, stream=(i % 2 == 0)) for i in range(8)]
        outputs = await asyncio.gather(*tasks)
        self.assertEqual(len(outputs), 8)
        # Same prompt (0 vs 0): verify streaming == non-streaming exact text parity
        s_txt, ns_txt = await asyncio.gather(call_chat(99, stream=True), call_chat(99, stream=False))
        self.assertEqual(s_txt, ns_txt)

    async def test_client_disconnect_frees_slots_and_blocks(self):
        # Open a streaming request for 30 tokens and drop the socket after receiving the first chunk
        reader, writer = await asyncio.open_connection("127.0.0.1", self.port)
        body = json.dumps({
            "prompt": "De Nederlandse taal is mooi.",
            "max_tokens": 30,
            "temperature": 0.0,
            "stream": True,
        }).encode("utf-8")
        writer.write(
            f"POST /v1/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{self.port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"\r\n".encode("ascii") + body
        )
        await writer.drain()
        # Read headers + a tiny slice, then abruptly close
        await reader.readuntil(b"\r\n\r\n")
        await reader.read(32)
        writer.close()
        await writer.wait_closed()

        # Give engine loop a few ms to process cancellation and free slot
        for _ in range(50):
            m = self.engine.metrics()
            if m["active_sequences"] == 0 and m["kv"]["slots_free"] == m["kv"]["slots_total"]:
                break
            await asyncio.sleep(0.02)

        m = self.engine.metrics()
        self.assertEqual(m["active_sequences"], 0)
        self.assertEqual(m["kv"]["slots_free"], m["kv"]["slots_total"])


if __name__ == "__main__":
    unittest.main()
