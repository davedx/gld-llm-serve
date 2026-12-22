"""Zero-dependency asyncio HTTP/1.1 + OpenAI SSE + built-in static web UI server for gld-serve.

Endpoints:
  - GET  /                      (Casimir Lab chat web UI, unless serve_ui=False)
  - GET  /style.css, /app.js, /favicon.svg
  - GET  /health
  - GET  /metrics               (JSON + Prometheus text via ?format=prometheus)
  - GET  /v1/models
  - POST /v1/chat/completions   (streaming SSE + non-streaming JSON, IP rate-limited)
  - POST /v1/completions        (streaming SSE + non-streaming JSON, IP rate-limited)

Supports immediate client-disconnect cancellation (frees KV blocks as soon as a stream drops),
IP-based sliding-window + concurrency rate limiting (with Cloudflare/proxy IP header support),
and concurrent clients with zero third-party web framework deps.
"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

from gld_serve.backends.base import SamplingParams
from gld_serve.core.engine import InferenceEngine
from gld_serve.core.logger import RequestLogger, utc_now_iso
from gld_serve.core.ratelimit import IPRateLimiter

MAX_HEADER_BYTES = 64 * 1024
MAX_BODY_BYTES = 4 * 1024 * 1024

_WEB_DIR = Path(__file__).resolve().parents[1] / "web"
_STATIC_FILES: dict[str, tuple[str, str]] = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
    "/favicon.svg": ("favicon.svg", "image/svg+xml"),
}

_SECURITY_HEADERS = (
    "X-Content-Type-Options: nosniff\r\n"
    "X-Frame-Options: DENY\r\n"
    "Referrer-Policy: no-referrer\r\n"
)


class HTTPServer:
    def __init__(
        self,
        engine: InferenceEngine,
        *,
        host: str = "127.0.0.1",
        port: int = 8080,
        served_name: str | None = None,
        serve_ui: bool = True,
        rate_limiter: IPRateLimiter | None = None,
        max_request_tokens: int = 2048,
        request_logger: RequestLogger | None = None,
    ):
        self.engine = engine
        self.host = host
        self.port = port
        self.served_name = served_name or engine.bundle.name
        self.serve_ui = serve_ui
        self.rate_limiter = rate_limiter if rate_limiter is not None else IPRateLimiter(
            requests_per_minute=0, max_concurrent_per_ip=0
        )
        self.max_request_tokens = max(1, int(max_request_tokens))
        self.request_logger = request_logger
        self._server: asyncio.AbstractServer | None = None
        self._static_cache: dict[str, tuple[bytes, str]] = {}
        if self.serve_ui:
            self._load_static_assets()

    def _load_static_assets(self) -> None:
        self._static_cache.clear()
        for route, (filename, ctype) in _STATIC_FILES.items():
            p = _WEB_DIR / filename
            if p.exists():
                self._static_cache[route] = (p.read_bytes(), ctype)

    @property
    def bound_port(self) -> int:
        if self._server is None or not self._server.sockets:
            return self.port
        return int(self._server.sockets[0].getsockname()[1])

    async def start(self) -> None:
        self.engine.start()
        self._server = await asyncio.start_server(self._handle_client, self.host, self.port)

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        self.engine.stop()
        if self.request_logger is not None:
            self.request_logger.close()

    async def serve_forever(self) -> None:
        await self.start()
        assert self._server is not None
        async with self._server:
            await self._server.serve_forever()

    async def _read_request(
        self, reader: asyncio.StreamReader
    ) -> tuple[str, str, dict[str, str], bytes] | None:
        raw_head = await reader.readuntil(b"\r\n\r\n")
        if len(raw_head) > MAX_HEADER_BYTES:
            raise ValueError("HTTP headers too large")
        lines = raw_head.decode("latin-1").split("\r\n")
        req_line = lines[0].split(" ", 2)
        if len(req_line) < 2:
            raise ValueError("Malformed HTTP request line")
        method, path = req_line[0].upper(), req_line[1]
        headers: dict[str, str] = {}
        for ln in lines[1:]:
            if not ln:
                continue
            k, _, v = ln.partition(":")
            headers[k.strip().lower()] = v.strip()
        clen = int(headers.get("content-length", "0") or "0")
        if clen < 0 or clen > MAX_BODY_BYTES:
            raise ValueError(f"Invalid Content-Length: {clen}")
        body = await reader.readexactly(clen) if clen > 0 else b""
        return method, path, headers, body

    async def _send_json(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        payload: Any,
        reason: str = "OK",
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        extra = "".join(f"{k}: {v}\r\n" for k, v in (extra_headers or {}).items())
        head = (
            f"HTTP/1.1 {status} {reason}\r\n"
            f"Content-Type: application/json; charset=utf-8\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"{_SECURITY_HEADERS}"
            f"{extra}"
            f"Connection: close\r\n"
            f"\r\n"
        ).encode("ascii")
        writer.write(head + body)
        await writer.drain()

    async def _send_bytes(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        body: bytes,
        content_type: str,
        cache_control: str = "no-cache",
    ) -> None:
        head = (
            f"HTTP/1.1 {status} OK\r\n"
            f"Content-Type: {content_type}\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Cache-Control: {cache_control}\r\n"
            f"{_SECURITY_HEADERS}"
            f"Connection: close\r\n"
            f"\r\n"
        ).encode("ascii")
        writer.write(head + body)
        await writer.drain()

    async def _write_chunk(self, writer: asyncio.StreamWriter, data: bytes) -> None:
        writer.write(f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n")
        await writer.drain()

    def _metrics_payload(self) -> dict[str, Any]:
        m = self.engine.metrics()
        m["rate_limit"] = self.rate_limiter.stats()
        return m

    def _format_prometheus(self, m: dict[str, Any]) -> str:
        kv = m["kv"]
        rl = m["rate_limit"]
        lines = [
            f'gld_serve_uptime_seconds {m["uptime_s"]}',
            f'gld_serve_active_sequences {m["active_sequences"]}',
            f'gld_serve_waiting_sequences {m["waiting_sequences"]}',
            f'gld_serve_requests_total {m["total_requests"]}',
            f'gld_serve_prompt_tokens_total {m["total_prompt_tokens"]}',
            f'gld_serve_generated_tokens_total {m["total_generated_tokens"]}',
            f'gld_serve_steps_total {m["total_steps"]}',
            f'gld_serve_kv_blocks_used {kv["blocks_used"]}',
            f'gld_serve_kv_blocks_total {kv["blocks_total"]}',
            f'gld_serve_prefix_hits_total {kv["prefix_hits"]}',
            f'gld_serve_prefix_misses_total {kv["prefix_misses"]}',
            f'gld_serve_prefix_tokens_saved_total {kv["prefix_tokens_saved"]}',
            f'gld_serve_rate_limit_rejected_rpm_total {rl["rejected_rpm"]}',
            f'gld_serve_rate_limit_rejected_concurrency_total {rl["rejected_concurrency"]}',
            f'gld_serve_rate_limit_active_ips {rl["active_ips"]}',
        ]
        return "\n".join(lines) + "\n"

    def _parse_sampling(self, req: dict[str, Any]) -> SamplingParams:
        temp = req.get("temperature")
        temp_f = 0.0 if temp is None else max(0.0, min(2.0, float(temp)))
        top_p = req.get("top_p")
        top_p_f = 1.0 if top_p is None else max(0.01, min(1.0, float(top_p)))
        rep = max(0.5, min(2.0, float(req.get("repetition_penalty", 1.0) or 1.0)))
        seed = req.get("seed")
        lp = req.get("logprobs")
        n_lp = int(req.get("top_logprobs") or 1) if lp is True else int(lp or 0)
        dola_layer = req.get("dola_layer")
        dola_alpha = float(req.get("dola_alpha", 0.5))
        return SamplingParams(
            temperature=temp_f,
            top_p=top_p_f,
            repetition_penalty=rep,
            seed=None if seed is None else int(seed),
            dola_layer=None if dola_layer is None else int(dola_layer),
            dola_alpha=dola_alpha,
            n_logprobs=min(20, max(0, n_lp)),
        )

    async def _handle_generate(
        self,
        writer: asyncio.StreamWriter,
        req: dict[str, Any],
        headers: dict[str, str],
        peer_ip: str,
        *,
        is_chat: bool,
    ) -> None:
        t_start = time.perf_counter()
        endpoint = "/v1/chat/completions" if is_chat else "/v1/completions"
        client_ip = self.rate_limiter.extract_ip(peer_ip, headers)
        user_agent = headers.get("user-agent", "")
        stream = bool(req.get("stream", False))
        cartridge = str(req.get("cartridge", "base") or "base")

        def _write_log(
            *,
            request_id: str | None,
            status: int,
            response_text: str,
            finish_reason: str | None,
            prompt_tokens: int,
            completion_tokens: int,
            ttft_ms: float | None,
            params_dict: dict[str, Any] | None,
            error: str | None = None,
        ) -> None:
            if self.request_logger is None:
                return
            elapsed_s = max(1e-6, time.perf_counter() - t_start)
            rec: dict[str, Any] = {
                "ts": utc_now_iso(),
                "request_id": request_id,
                "endpoint": endpoint,
                "model": self.served_name,
                "cartridge": cartridge,
                "client_ip": client_ip,
                "user_agent": user_agent,
                "status": status,
                "stream": stream,
            }
            if is_chat:
                rec["messages"] = req.get("messages")
            else:
                rec["prompt"] = req.get("prompt", "")
            rec.update({
                "params": params_dict,
                "response": response_text,
                "finish_reason": finish_reason,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "ttft_ms": None if ttft_ms is None else round(ttft_ms, 2),
                "latency_ms": round(elapsed_s * 1000.0, 2),
                "tok_per_sec": round(completion_tokens / elapsed_s, 2) if completion_tokens > 0 else 0.0,
                "error": error,
            })
            self.request_logger.log(rec)

        decision = self.rate_limiter.acquire(client_ip)
        if not decision.allowed:
            _write_log(
                request_id=None,
                status=429,
                response_text="",
                finish_reason="rate_limited",
                prompt_tokens=0,
                completion_tokens=0,
                ttft_ms=None,
                params_dict=None,
                error=decision.reason,
            )
            await self._send_json(
                writer,
                429,
                {"error": {"message": decision.reason, "type": "rate_limit_error"}},
                "Too Many Requests",
                extra_headers={"Retry-After": str(decision.retry_after_s)},
            )
            return

        req_id: str | None = None
        collected_parts: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0
        ttft_ms: float | None = None
        params_dict: dict[str, Any] | None = None
        logged = False
        try:
            max_tokens_raw = req.get("max_tokens", req.get("max_completion_tokens"))
            default_mt = 512 if is_chat else 16
            max_tokens = default_mt if max_tokens_raw is None else int(max_tokens_raw)
            max_tokens = max(0, min(max_tokens, self.max_request_tokens))

            stop_raw = req.get("stop") or []
            stop = tuple([stop_raw] if isinstance(stop_raw, str) else [str(s) for s in stop_raw if s])
            sampling = self._parse_sampling(req)
            params_dict = {
                "temperature": sampling.temperature,
                "top_p": sampling.top_p,
                "repetition_penalty": sampling.repetition_penalty,
                "max_tokens": max_tokens,
                "stop": list(stop),
                "seed": sampling.seed,
                "dola_layer": sampling.dola_layer,
                "dola_alpha": sampling.dola_alpha,
            }

            budget = max(16, self.engine.bundle.model.max_context - max(0, max_tokens))
            if is_chat:
                messages = req.get("messages") or []
                if not isinstance(messages, list) or not messages:
                    _write_log(
                        request_id=None,
                        status=400,
                        response_text="",
                        finish_reason="error",
                        prompt_tokens=0,
                        completion_tokens=0,
                        ttft_ms=None,
                        params_dict=params_dict,
                        error="messages must be a non-empty list",
                    )
                    logged = True
                    await self._send_json(
                        writer, 400, {"error": {"message": "messages must be a non-empty list"}}, "Bad Request"
                    )
                    return
                prompt_ids = self.engine.tokenizer.format_chat(messages, budget=budget, add_generation_prompt=True)
            else:
                prompt = str(req.get("prompt", ""))
                prompt_ids = self.engine.tokenizer.encode_prompt(prompt, add_bos=True)

            prompt_tokens = len(prompt_ids)
            loop = asyncio.get_running_loop()
            req_id, ev_q = self.engine.submit_async(
                prompt_tokens=prompt_ids,
                max_tokens=max_tokens,
                sampling=sampling,
                stop_strings=stop,
                cartridge_id=cartridge,
                loop=loop,
            )
            created = int(time.time())
            obj_id = f"chatcmpl-{req_id}" if is_chat else f"cmpl-{req_id}"

            if stream:
                head = (
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream; charset=utf-8\r\n"
                    "Cache-Control: no-cache\r\n"
                    "X-Accel-Buffering: no\r\n"
                    "Transfer-Encoding: chunked\r\n"
                    f"{_SECURITY_HEADERS}"
                    "Connection: close\r\n"
                    "\r\n"
                ).encode("ascii")
                writer.write(head)
                await writer.drain()
                sent_role = False
                final_reason: str | None = None
                err_msg: str | None = None
                while True:
                    ev = await ev_q.get()
                    if ev.error:
                        err_msg = ev.error
                        final_reason = "error"
                        err_chunk = f"data: {json.dumps({'error': {'message': ev.error}})}\n\n".encode("utf-8")
                        await self._write_chunk(writer, err_chunk)
                        break
                    if ttft_ms is None and (ev.token_id is not None or ev.text_delta):
                        ttft_ms = (time.perf_counter() - t_start) * 1000.0
                    if ev.text_delta:
                        collected_parts.append(ev.text_delta)
                    if ev.completion_tokens:
                        completion_tokens = ev.completion_tokens
                    if is_chat:
                        delta: dict[str, Any] = {}
                        if not sent_role:
                            delta["role"] = "assistant"
                            sent_role = True
                        if ev.text_delta:
                            delta["content"] = ev.text_delta
                        payload: dict[str, Any] = {
                            "id": obj_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": self.served_name,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": ev.finish_reason}],
                        }
                    else:
                        payload = {
                            "id": obj_id,
                            "object": "text_completion",
                            "created": created,
                            "model": self.served_name,
                            "choices": [{"index": 0, "text": ev.text_delta, "finish_reason": ev.finish_reason}],
                        }
                    if ev.finish_reason is not None:
                        final_reason = ev.finish_reason
                        prompt_tokens = ev.prompt_tokens
                        completion_tokens = ev.completion_tokens
                        payload["usage"] = {
                            "prompt_tokens": ev.prompt_tokens,
                            "completion_tokens": ev.completion_tokens,
                            "total_tokens": ev.prompt_tokens + ev.completion_tokens,
                        }
                    await self._write_chunk(
                        writer, f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
                    )
                    if ev.finish_reason is not None:
                        await self._write_chunk(writer, b"data: [DONE]\n\n")
                        break
                writer.write(b"0\r\n\r\n")
                await writer.drain()
                _write_log(
                    request_id=req_id,
                    status=500 if err_msg else 200,
                    response_text="".join(collected_parts),
                    finish_reason=final_reason,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    ttft_ms=ttft_ms,
                    params_dict=params_dict,
                    error=err_msg,
                )
                logged = True
                return

            # Non-streaming: collect until finished
            finish_reason = "length"
            while True:
                ev = await ev_q.get()
                if ev.error:
                    _write_log(
                        request_id=req_id,
                        status=500,
                        response_text="".join(collected_parts),
                        finish_reason="error",
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        ttft_ms=ttft_ms,
                        params_dict=params_dict,
                        error=ev.error,
                    )
                    logged = True
                    await self._send_json(writer, 500, {"error": {"message": ev.error}}, "Internal Server Error")
                    return
                if ttft_ms is None and (ev.token_id is not None or ev.text_delta):
                    ttft_ms = (time.perf_counter() - t_start) * 1000.0
                if ev.text_delta:
                    collected_parts.append(ev.text_delta)
                if ev.completion_tokens:
                    completion_tokens = ev.completion_tokens
                if ev.finish_reason is not None:
                    finish_reason = ev.finish_reason
                    prompt_tokens, completion_tokens = ev.prompt_tokens, ev.completion_tokens
                    break

            text = "".join(collected_parts)
            if is_chat:
                choice = {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish_reason}
                obj = "chat.completion"
            else:
                choice = {"index": 0, "text": text, "finish_reason": finish_reason}
                obj = "text_completion"

            _write_log(
                request_id=req_id,
                status=200,
                response_text=text,
                finish_reason=finish_reason,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                ttft_ms=ttft_ms,
                params_dict=params_dict,
            )
            logged = True
            await self._send_json(
                writer,
                200,
                {
                    "id": obj_id,
                    "object": obj,
                    "created": created,
                    "model": self.served_name,
                    "choices": [choice],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    },
                },
            )
        except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
            if req_id is not None:
                self.engine.cancel(req_id)
            if not logged:
                _write_log(
                    request_id=req_id,
                    status=200 if stream else 499,
                    response_text="".join(collected_parts),
                    finish_reason="cancelled",
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    ttft_ms=ttft_ms,
                    params_dict=params_dict,
                    error="client_disconnected",
                )
            raise
        except Exception as exc:
            if not logged:
                _write_log(
                    request_id=req_id,
                    status=400,
                    response_text="".join(collected_parts),
                    finish_reason="error",
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    ttft_ms=ttft_ms,
                    params_dict=params_dict,
                    error=f"{type(exc).__name__}: {exc}",
                )
            raise
        finally:
            self.rate_limiter.release(client_ip)

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        peer = writer.get_extra_info("peername")
        peer_ip = str(peer[0]) if isinstance(peer, (tuple, list)) and peer else "unknown"
        try:
            parsed = await self._read_request(reader)
            if parsed is None:
                return
            method, raw_path, headers, body = parsed
            path, _, query = raw_path.partition("?")
            clean_path = path.rstrip("/") or "/"

            if method == "GET" and self.serve_ui and clean_path in self._static_cache:
                data, ctype = self._static_cache[clean_path]
                cc = "public, max-age=300" if clean_path != "/" else "no-cache"
                await self._send_bytes(writer, 200, data, ctype, cache_control=cc)
            elif method == "GET" and clean_path == "/health":
                await self._send_json(writer, 200, {"status": "ok", "model": self.served_name})
            elif method == "GET" and clean_path == "/metrics":
                m = self._metrics_payload()
                if "format=prometheus" in query:
                    await self._send_bytes(
                        writer, 200, self._format_prometheus(m).encode("utf-8"), "text/plain; charset=utf-8"
                    )
                else:
                    await self._send_json(writer, 200, m)
            elif method == "GET" and clean_path.endswith("/models"):
                await self._send_json(
                    writer,
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": self.served_name,
                                "object": "model",
                                "owned_by": "casimir-lab",
                                "max_context": self.engine.bundle.model.max_context,
                            }
                        ],
                    },
                )
            elif method == "POST" and clean_path.endswith("/chat/completions"):
                req = json.loads(body or b"{}")
                await self._handle_generate(writer, req, headers, peer_ip, is_chat=True)
            elif method == "POST" and clean_path.endswith("/completions"):
                req = json.loads(body or b"{}")
                await self._handle_generate(writer, req, headers, peer_ip, is_chat=False)
            else:
                await self._send_json(writer, 404, {"error": {"message": f"Not found: {method} {path}"}}, "Not Found")
        except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError):
            pass
        except Exception as exc:
            try:
                await self._send_json(writer, 400, {"error": {"message": f"{type(exc).__name__}: {exc}"}}, "Bad Request")
            except Exception:
                pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass
