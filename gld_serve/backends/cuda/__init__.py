"""Placeholder NVIDIA CUDA backend implementing the `InferenceBackend` 5-method contract.

Target implementation path for commercial Linux/NVIDIA deployment:
  - Weight GEMMs (`qkvg`, `o_proj`, `gate_up`, `down_proj`, `lm_head`): cuBLASLt BF16/FP8
  - Paged GQA attention (`16Q/4KV`, `hd=64`): FlashInfer / FlashAttention-2 paged KV
  - GLD custom ops: 3 small Triton/CUDA kernels (`batched_canon_step`, `engram_hash_gather`, `paged_kv_write`)
  - Verified against the exact same `tests/fixtures/tiny_engram_v1` parity fixture as `mlx_metal`.
"""
from __future__ import annotations


class CUDABackend:
    name = "cuda"

    def __init__(self, **_kwargs):
        raise NotImplementedError(
            "The NVIDIA CUDA backend is not yet implemented. "
            "Implement the 5-method `InferenceBackend` protocol in `gld_serve/backends/base.py` "
            "and verify against `tests/fixtures/tiny_engram_v1`."
        )
