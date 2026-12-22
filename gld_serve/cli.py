"""CLI entrypoint for `gld-serve`."""
from __future__ import annotations

import argparse
import asyncio
import signal
from pathlib import Path

from gld_serve.backends import create_backend
from gld_serve.core.bundle import load_bundle
from gld_serve.core.engine import InferenceEngine
from gld_serve.core.logger import RequestLogger
from gld_serve.core.protocol import HTTPServer
from gld_serve.core.ratelimit import IPRateLimiter


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="gld-serve",
        description="Lightweight multi-user inference server + web chat UI for GLD-LLM bundles",
    )
    ap.add_argument("bundle", type=Path, help="Path to a GLD bundle directory (containing manifest.json)")
    ap.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8080, help="TCP port (default: 8080)")
    ap.add_argument("--name", default=None, help="Served model name (defaults to manifest name)")
    ap.add_argument("--backend", default="auto", choices=("auto", "mlx", "cuda"), help="Hardware backend")
    ap.add_argument("--device", default="gpu", choices=("gpu", "cpu"), help="MLX execution device (default: gpu)")
    ap.add_argument("--kv-pool-mb", type=float, default=2048.0, help="Pre-allocated KV pool size in MB")
    ap.add_argument("--kv-dtype", default="bfloat16", choices=("bfloat16", "float16", "float32", "int8"),
                    help="KV cache storage dtype (default: bfloat16; int8 halves multi-user KV bandwidth)")
    ap.add_argument("--block-size", type=int, default=16, help="Tokens per KV page block (default: 16)")
    ap.add_argument("--max-slots", type=int, default=64, help="Max concurrent active sequences (default: 64)")
    ap.add_argument("--max-batch-tokens", type=int, default=512, help="Max ragged tokens per step (default: 512)")
    ap.add_argument("--max-prefill-chunk", type=int, default=256, help="Max prefill tokens per step (default: 256)")
    ap.add_argument("--no-prefix-cache", action="store_true", help="Disable prefix caching")
    ap.add_argument("--cache-limit-gb", type=float, default=8.0, help="MLX allocator cache limit in GB (prevents swap)")
    # Web UI + IP rate limiting
    ap.add_argument("--no-ui", action="store_true", help="Disable the built-in web chat UI at /")
    ap.add_argument("--rate-limit-rpm", type=int, default=20,
                    help="Max generation requests per minute per IP (default: 20; 0 disables)")
    ap.add_argument("--rate-limit-concurrency", type=int, default=2,
                    help="Max concurrent active streams per IP (default: 2; 0 disables)")
    ap.add_argument("--trust-proxy", action="store_true",
                    help="Trust CF-Connecting-IP / X-Forwarded-For headers (enable behind Cloudflare Tunnel or proxy)")
    ap.add_argument("--max-request-tokens", type=int, default=2048,
                    help="Hard upper clamp on per-request max_tokens (default: 2048)")
    ap.add_argument("--log-requests", type=Path, default=None,
                    help="Append structured JSONL query/response records to this file")
    ap.add_argument("--log-rotate-mb", type=float, default=256.0,
                    help="Rotate --log-requests file after this many MB (default: 256; 0 disables)")
    return ap


async def _serve(args: argparse.Namespace) -> None:
    bundle = load_bundle(args.bundle)
    backend = create_backend(args.backend, device=args.device, cache_limit_gb=args.cache_limit_gb)
    engine = InferenceEngine(
        bundle,
        backend,
        kv_pool_mb=args.kv_pool_mb,
        block_size=args.block_size,
        max_slots=args.max_slots,
        max_batch_tokens=args.max_batch_tokens,
        max_prefill_chunk=args.max_prefill_chunk,
        kv_dtype=args.kv_dtype,
        enable_prefix_cache=not args.no_prefix_cache,
    )
    limiter = IPRateLimiter(
        requests_per_minute=args.rate_limit_rpm,
        max_concurrent_per_ip=args.rate_limit_concurrency,
        trust_proxy=args.trust_proxy,
    )
    req_logger = (
        RequestLogger(args.log_requests, rotate_mb=args.log_rotate_mb)
        if args.log_requests is not None
        else None
    )
    server = HTTPServer(
        engine,
        host=args.host,
        port=args.port,
        served_name=args.name,
        serve_ui=not args.no_ui,
        rate_limiter=limiter,
        max_request_tokens=args.max_request_tokens,
        request_logger=req_logger,
    )
    await server.start()

    kv = engine.kv_manager.stats()
    print(
        f"gld-serve listening on http://{args.host}:{server.bound_port} "
        f"(model={server.served_name!r}, backend={backend.name}, dtype={bundle.dtype}, "
        f"kv={args.kv_dtype} {kv['blocks_total']}x{args.block_size} blocks, "
        f"engram={bundle.engram.enabled}, ui={not args.no_ui}, "
        f"rate_limit={args.rate_limit_rpm}rpm/{args.rate_limit_concurrency}conc, "
        f"trust_proxy={args.trust_proxy}, log_requests={args.log_requests})",
        flush=True,
    )

    stop_ev = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_ev.set)
        except NotImplementedError:
            pass
    await stop_ev.wait()
    await server.stop()


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    asyncio.run(_serve(args))


if __name__ == "__main__":
    main()
