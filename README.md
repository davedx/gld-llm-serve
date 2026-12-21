# gld-serve

Lightweight, high-throughput single-box inference server + built-in **Casimir Lab** web chat UI (`chat.casimirlab.nl`) for **GLD-LLM** (`gld_format_version: 1` bundles).

Zero heavy serving or frontend frameworks (no FastAPI/Uvicorn/vLLM/PyTorch/React/Node): only `numpy`, `tokenizers`, `safetensors`, stdlib `asyncio` HTTP/1.1 + SSE, vanilla HTML/CSS/JS, and a swappable 5-method hardware backend (`mlx_metal` on Apple Silicon today, `cuda` ready for Linux/NVIDIA commercialization).

## Architecture

```text
gld_serve/
├── core/                  # 100% hardware-agnostic (Mac + future NVIDIA)
│   ├── bundle.py          # Versioned GLD v1 manifest + schema validator
│   ├── tokenizer.py       # ChatML formatter (injection-safe) + streaming UTF-8 detokenizer
│   ├── kv_manager.py      # Fixed-pool paged KV allocator + LRU prefix cache w/ Canon snapshots
│   ├── cartridges.py      # Hot-swappable Engram table & CoW sparse delta registry
│   ├── scheduler.py       # Iteration-level continuous batching + chunked prefill
│   ├── engine.py          # Dedicated single-GPU worker loop + bounded queues + metrics
│   ├── ratelimit.py       # Per-IP sliding-window RPM + concurrency limiter (proxy-aware)
│   └── protocol.py        # Zero-dep asyncio HTTP/1.1 + OpenAI SSE + static UI server
├── web/                   # Built-in ChatGPT-style UI for chat.casimirlab.nl (localStorage history)
│   ├── index.html
│   ├── style.css
│   ├── app.js
│   └── favicon.svg
└── backends/
    ├── base.py            # Strict 5-method InferenceBackend protocol
    ├── mlx_metal/         # Apple Silicon MLX + custom Metal kernels (paged GQA, Canon, Engram)
    └── cuda/              # Future commercial NVIDIA CUDA backend stub
```

## Setup & Usage

```bash
cd /Volumes/ExternalSSD/gld-serve
uv sync --extra mlx

# 1. Export a checkpoint from gld-llm:
#    cd /Volumes/ExternalSSD/gld-llm
#    uv run python export/to_bundle.py runs/<run> /Volumes/ExternalSSD/gld-serve/bundles/gld-350m-v1

# 2. Serve locally (API + Web UI at http://127.0.0.1:8080/):
uv run gld-serve bundles/gld-350m-v1 \
  --name gld-350m \
  --host 127.0.0.1 --port 8080 \
  --kv-pool-mb 4096 --kv-dtype bfloat16 \
  --rate-limit-rpm 20 --rate-limit-concurrency 2
```

### Exposing at `https://chat.casimirlab.nl` (Mac Studio)

Recommended path: **Cloudflare Tunnel** (zero open router ports, automatic TLS, hides home IP, native SSE streaming, reliable `CF-Connecting-IP` header for IP rate limiting):

```bash
brew install cloudflared
cloudflared tunnel login
cloudflared tunnel create casimir-chat
cloudflared tunnel route dns casimir-chat chat.casimirlab.nl
```

Copy `deploy/cloudflared.example.yml` to `~/.cloudflared/config.yml`, fill in your tunnel UUID, then run both:

```bash
# Terminal 1: gld-serve (with --trust-proxy so IP rate limits use CF-Connecting-IP)
uv run gld-serve bundles/gld-350m-v1 --name gld-350m --host 127.0.0.1 --port 8080 \
  --kv-pool-mb 4096 --trust-proxy --rate-limit-rpm 20 --rate-limit-concurrency 2

# Terminal 2: Cloudflare Tunnel
cloudflared tunnel run casimir-chat
```

### Endpoints

- `GET /` — Built-in Casimir Lab chat UI (disable with `--no-ui`)
- `GET /health`
- `GET /metrics` (or `/metrics?format=prometheus`, includes rate-limit counters)
- `GET /v1/models`
- `POST /v1/chat/completions` (`stream: true|false`, `temperature`, `top_p`, `repetition_penalty`, `stop`, `cartridge`, `dola_layer`, `dola_alpha`)
- `POST /v1/completions`

## Testing (CPU-safe, zero GPU usage)

```bash
uv run python -m unittest discover -s tests -v
uv run ruff check gld_serve tests
```
