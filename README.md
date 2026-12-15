# gld-serve

Lightweight, high-throughput single-box inference server for **GLD-LLM** (`gld_format_version: 1` bundles).

Zero heavy serving frameworks (no FastAPI/Uvicorn/vLLM/PyTorch): only `numpy`, `tokenizers`, `safetensors`, stdlib `asyncio` HTTP/1.1 + SSE, and a swappable 5-method hardware backend (`mlx_metal` on Apple Silicon today, `cuda` ready for Linux/NVIDIA commercialization).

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
│   └── protocol.py        # Zero-dep asyncio HTTP/1.1 + OpenAI SSE server
└── backends/
    ├── base.py            # Strict 5-method InferenceBackend protocol
    ├── mlx_metal/         # Apple Silicon MLX + custom Metal kernels (paged GQA, Canon, Engram)
    └── cuda/              # Future commercial NVIDIA CUDA backend stub
```

### GLD-LLM Features Supported Natively

- **Inference-packed fused weights (`qkvg`, `gate_up`)**: Q+K+V+attention-gate in 1 GEMM, SwiGLU gate+up in 1 GEMM.
- **`Engram` multi-head exact + canonical hashed n-gram memory**: on-device `engram_tail` for arbitrary `B > 1` ragged batches, separate `mmap`-able `engram.safetensors`, and per-request hot-swappable cartridges / copy-on-write sparse row deltas.
- **`Canon` depthwise causal convs (`canon_kernel=4`)**: fixed per-slot ring buffers + **exact `SlotSnapshot` prefix checkpoints** (critical because 24 layers × 2 convs × 3 taps spans a 144-token receptive field).
- **`value_residual` (`v_0`), hybrid RoPE/NoPE (`nope_every`), elementwise/headwise `attn_gate`, and per-request `DoLa`**.
- **Fixed paged KV pool (BF16 / FP16 / INT8)** with `mx.set_cache_limit` to prevent macOS swap bloat.

## Setup & Usage

```bash
cd /Volumes/ExternalSSD/gld-serve
uv sync --extra mlx

# Export a checkpoint from gld-llm:
#   cd /Volumes/ExternalSSD/gld-llm
#   uv run python export/to_bundle.py runs/train-350m-ret24-engram /Volumes/ExternalSSD/gld-serve/bundles/gld-350m-v1

# Serve on Apple Silicon:
uv run gld-serve bundles/gld-350m-v1 --host 127.0.0.1 --port 8080 --kv-pool-mb 4096 --kv-dtype bfloat16
```

### Endpoints

- `GET /health`
- `GET /metrics` (or `/metrics?format=prometheus`)
- `GET /v1/models`
- `POST /v1/chat/completions` (`stream: true|false`, `temperature`, `top_p`, `repetition_penalty`, `stop`, `cartridge`, `dola_layer`, `dola_alpha`)
- `POST /v1/completions`

## Testing (CPU-safe, zero GPU usage)

```bash
uv run python -m unittest discover -s tests -v
uv run ruff check gld_serve tests
```
