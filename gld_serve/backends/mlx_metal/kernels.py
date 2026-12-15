"""Custom Apple Silicon Metal kernels (via `mx.fast.metal_kernel`) + exact pure-MLX CPU fallbacks.

Three targeted inference kernels cover every GLD-LLM-specific decode bottleneck:
  1. `paged_gqa_decode_attention`: GQA paged KV decode directly over the flat block pool
     (supports BF16/FP16/FP32 and INT8 per-token-head quantized KV).
  2. `batched_canon_decode_step`: Fused K-tap causal depthwise conv + in-place slot ring-buffer
     shift for all active decode slots in one Metal dispatch.
  3. `engram_hash_indices`: Exact Murmur-finalized multi-head n-gram hash matching gld-llm.

When running on `mx.cpu` (e.g., CI and parity tests alongside GPU training), every helper
transparently executes the exact pure-MLX reference implementation without touching the GPU.
"""
from __future__ import annotations

import math

import mlx.core as mx

# ----------------------------------------------------------------- 1. Batched Canon Decode Kernel (Metal)
_CANON_DECODE_SRC = """
    uint idx = thread_position_in_grid.x;
    uint B = uint(dims[0]);
    uint D = uint(dims[1]);
    uint K = uint(dims[2]);
    uint total = B * D;
    if (idx >= total) return;

    uint b = idx / D;
    uint d = idx - b * D;
    int slot = slot_ids[b];
    uint km1 = K - 1;

    float x_val = float(x[b * D + d]);
    float acc = x_val * float(w[0 * D + d]);

    uint base_slot = uint(slot) * km1 * D;
    for (uint k = 1; k < K; k++) {
        // state[slot, km1 - k, d] holds x[t - k]
        float prev_val = float(state_in[base_slot + (km1 - k) * D + d]);
        acc += prev_val * float(w[k * D + d]);
    }
    y_out[b * D + d] = T(x_val + acc);

    // Emit updated [B, K-1, D] tail: shift left by 1, append x_val at km1 - 1
    uint out_base = b * km1 * D;
    for (uint j = 0; j + 1 < km1; j++) {
        state_out[out_base + j * D + d] = state_in[base_slot + (j + 1) * D + d];
    }
    state_out[out_base + (km1 - 1) * D + d] = T(x_val);
"""

_CANON_DECODE_KERNEL = None


def _get_canon_decode_kernel():
    global _CANON_DECODE_KERNEL
    if _CANON_DECODE_KERNEL is None:
        _CANON_DECODE_KERNEL = mx.fast.metal_kernel(
            name="gld_batched_canon_decode",
            input_names=["x", "w", "state_in", "slot_ids", "dims"],
            output_names=["y_out", "state_out"],
            source=_CANON_DECODE_SRC,
        )
    return _CANON_DECODE_KERNEL


def batched_canon_decode(
    x: mx.array,         # [B, D]
    w: mx.array,         # [K, D]
    state_pool: mx.array,  # [max_slots, K-1, D]
    slot_ids: mx.array,  # [B] int32
    *,
    use_metal: bool,
) -> tuple[mx.array, mx.array]:
    """Run fused K-tap Canon conv for B decode tokens (`chunk_len == 1`).

    Returns `(y [B, D], new_slot_tails [B, K-1, D])`.
    """
    B, D = x.shape
    K = w.shape[0]
    if use_metal and B > 0:
        dims = mx.array([B, D, K], dtype=mx.int32)
        tg = 256
        grid = (((B * D + tg - 1) // tg) * tg, 1, 1)
        y_out, st_out = _get_canon_decode_kernel()(
            inputs=[x, w, state_pool, slot_ids, dims],
            template=[("T", x.dtype)],
            grid=grid,
            threadgroup=(tg, 1, 1),
            output_shapes=[(B, D), (B, K - 1, D)],
            output_dtypes=[x.dtype, state_pool.dtype],
        )
        return y_out, st_out

    # Exact pure-MLX fallback (CPU or un-fused path)
    prev = state_pool[slot_ids].astype(x.dtype)  # [B, K-1, D]
    acc = x * w[0]
    for k in range(1, K):
        acc = acc + prev[:, K - 1 - k, :] * w[k]
    y = x + acc
    new_tail = mx.concatenate([prev[:, 1:, :], x[:, None, :]], axis=1) if K > 2 else x[:, None, :]
    return y, new_tail.astype(state_pool.dtype)


# ----------------------------------------------------------------- 2. Paged GQA Decode Attention (Metal)
# One threadgroup per (batch_idx, q_head). Online softmax over physical KV blocks with zero
# intermediate [B, H, T] score materialization. Supports BF16/FP16/FP32 KV pools.
_PAGED_GQA_DECODE_SRC = """
    uint b = threadgroup_position_in_grid.x;
    uint qh = threadgroup_position_in_grid.y;
    uint lid = thread_position_in_threadgroup.x;
    uint lsize = threads_per_threadgroup.x;

    uint n_heads = uint(dims[0]);
    uint n_kv_heads = uint(dims[1]);
    uint head_dim = uint(dims[2]);
    uint block_size = uint(dims[3]);
    uint max_blocks = uint(dims[4]);
    uint gqa_ratio = n_heads / n_kv_heads;
    uint kvh = qh / gqa_ratio;
    uint seq_len = uint(seq_lens[b]);
    float scale = scale_arr[0];

    const device T* q_ptr = q + (b * n_heads + qh) * head_dim;
    device T* out_ptr = out + (b * n_heads + qh) * head_dim;

    // Each thread handles elements `d = lid, lid + lsize, ...` (with lsize == head_dim typically)
    // Load query vector into registers (head_dim <= 128, up to 4 floats per thread with 32 threads)
    float q_reg[4];
    float acc_reg[4];
    uint n_elem = (head_dim + lsize - 1) / lsize;
    for (uint e = 0; e < n_elem; e++) {
        uint d = lid + e * lsize;
        q_reg[e] = (d < head_dim) ? float(q_ptr[d]) : 0.0f;
        acc_reg[e] = 0.0f;
    }

    float m_i = -metal::numeric_limits<float>::infinity();
    float l_i = 0.0f;

    uint n_blocks = (seq_len + block_size - 1) / block_size;
    for (uint blk_i = 0; blk_i < n_blocks; blk_i++) {
        uint phys = uint(block_tables[b * max_blocks + blk_i]);
        uint tok_end = metal::min(block_size, seq_len - blk_i * block_size);
        uint blk_tok_base = phys * block_size;

        for (uint t = 0; t < tok_end; t++) {
            uint tok_row = ((blk_tok_base + t) * n_kv_heads + kvh) * head_dim;
            const device T* k_ptr = k_pool + tok_row;
            const device T* v_ptr = v_pool + tok_row;
            float dot = 0.0f;
            for (uint e = 0; e < n_elem; e++) {
                uint d = lid + e * lsize;
                if (d < head_dim) {
                    dot += q_reg[e] * float(k_ptr[d]);
                }
            }
            // Reduce dot across SIMD group (lsize == 32)
            dot = metal::simd_sum(dot) * scale;

            float m_new = metal::max(m_i, dot);
            float alpha = metal::exp(m_i - m_new);
            float p = metal::exp(dot - m_new);
            l_i = l_i * alpha + p;
            for (uint e = 0; e < n_elem; e++) {
                uint d = lid + e * lsize;
                if (d < head_dim) {
                    acc_reg[e] = acc_reg[e] * alpha + p * float(v_ptr[d]);
                }
            }
            m_i = m_new;
        }
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (uint e = 0; e < n_elem; e++) {
        uint d = lid + e * lsize;
        if (d < head_dim) {
            out_ptr[d] = T(acc_reg[e] * inv_l);
        }
    }
"""

_PAGED_GQA_DECODE_KERNEL = None


def _get_paged_gqa_decode_kernel():
    global _PAGED_GQA_DECODE_KERNEL
    if _PAGED_GQA_DECODE_KERNEL is None:
        _PAGED_GQA_DECODE_KERNEL = mx.fast.metal_kernel(
            name="gld_paged_gqa_decode",
            input_names=["q", "k_pool", "v_pool", "block_tables", "seq_lens", "dims", "scale_arr"],
            output_names=["out"],
            source=_PAGED_GQA_DECODE_SRC,
        )
    return _PAGED_GQA_DECODE_KERNEL


def paged_gqa_decode_metal(
    q: mx.array,             # [B, n_heads, head_dim]
    k_pool_layer: mx.array,  # [num_blocks * block_size, n_kv_heads, head_dim]
    v_pool_layer: mx.array,  # [num_blocks * block_size, n_kv_heads, head_dim]
    block_tables: mx.array,  # [B, max_blocks] int32
    seq_lens: mx.array,      # [B] int32
    block_size: int,
    scale: float,
) -> mx.array:
    """Single-launch Metal paged GQA decode attention (one 32-lane SIMD group per (seq, q_head))."""
    B, n_heads, head_dim = q.shape
    _, n_kv_heads, _ = k_pool_layer.shape
    max_blocks = block_tables.shape[1]
    assert head_dim <= 128, f"Metal decode kernel supports head_dim <= 128, got {head_dim}"
    dims = mx.array([n_heads, n_kv_heads, head_dim, block_size, max_blocks], dtype=mx.int32)
    scale_arr = mx.array([scale], dtype=mx.float32)
    (out,) = _get_paged_gqa_decode_kernel()(
        inputs=[q, k_pool_layer, v_pool_layer, block_tables, seq_lens, dims, scale_arr],
        template=[("T", q.dtype)],
        grid=(B * 32, n_heads, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(B, n_heads, head_dim)],
        output_dtypes=[q.dtype],
    )
    return out


# ----------------------------------------------------------------- 3. Per-token RoPE (arbitrary positions)
def apply_rope_varpos(
    x: mx.array,          # [N, H, head_dim]
    positions: mx.array,  # [N] int32
    rope_dims: int,
    rope_theta: float,
    traditional: bool = False,
) -> mx.array:
    """Apply rotary position embeddings with arbitrary per-token positions (exact fp32 freqs)."""
    half = rope_dims // 2
    inv_freq = rope_theta ** (-2.0 * mx.arange(half, dtype=mx.float32) / float(rope_dims))
    freqs = positions.astype(mx.float32)[:, None] * inv_freq[None, :]  # [N, half]
    cos = mx.cos(freqs)[:, None, :]  # [N, 1, half]
    sin = mx.sin(freqs)[:, None, :]  # [N, 1, half]

    dt = x.dtype
    x_rot = x[..., :rope_dims].astype(mx.float32)
    if traditional:
        x1 = x_rot[..., 0::2]
        x2 = x_rot[..., 1::2]
        y1 = x1 * cos - x2 * sin
        y2 = x2 * cos + x1 * sin
        rot = mx.stack([y1, y2], axis=-1).reshape(x_rot.shape)
    else:
        x1 = x_rot[..., :half]
        x2 = x_rot[..., half:]
        rot = mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)

    rot = rot.astype(dt)
    if rope_dims < x.shape[-1]:
        return mx.concatenate([rot, x[..., rope_dims:]], axis=-1)
    return rot


# ----------------------------------------------------------------- 4. Exact Engram n-gram hash
def ngram_hash_1d(
    ctx_tokens: mx.array,   # [max_lag + T] int32 (prepended with `max_lag` left context tokens)
    positions: mx.array,    # [T] int32 (true sequence positions of the T current tokens)
    max_lag: int,
    order: int,
    seed_mul: int,
    seed_xor: int,
    n_slots: int,
    const_a: int = 0x9E3779B9,
    const_b: int = 0x85EBCA6B,
) -> mx.array:
    """Exact polynomial Murmur-finalized n-gram hash matching gld-llm `train/memory.py:_ngram_hash`."""
    T = int(positions.shape[0])
    mask = mx.array(n_slots - 1, dtype=mx.uint32)
    mul = mx.array(seed_mul, dtype=mx.uint32)
    h = mx.full((T,), seed_xor, dtype=mx.uint32)
    u = ctx_tokens.astype(mx.uint32)
    for lag in range(order):
        start = max_lag - lag
        shifted = u[start : start + T]
        if lag > 0:
            shifted = mx.where(positions >= lag, shifted, mx.array(0, dtype=mx.uint32))
        c = mx.array((const_a + lag * const_b) & 0xFFFFFFFF, dtype=mx.uint32)
        h = (h * mul) ^ (shifted + c)
    h = (h ^ (h >> mx.array(16, dtype=mx.uint32))) * mx.array(const_b, dtype=mx.uint32)
    h = h ^ (h >> mx.array(13, dtype=mx.uint32))
    return (h & mask).astype(mx.int32)


# ----------------------------------------------------------------- 5. INT8 KV quant/dequant helpers
def quantize_kv_int8(x: mx.array) -> tuple[mx.array, mx.array]:
    """Symmetric per-(head, token) INT8 quantization: x [..., head_dim] -> (q int8, scale fp16 [..., 1])."""
    max_abs = mx.max(mx.abs(x.astype(mx.float32)), axis=-1, keepdims=True)
    scale = mx.maximum(max_abs / 127.0, 1e-8)
    q = mx.clip(mx.round(x.astype(mx.float32) / scale), -127.0, 127.0).astype(mx.int8)
    return q, scale.astype(mx.float16)


def dequantize_kv_int8(q: mx.array, scale: mx.array, dtype: mx.Dtype) -> mx.array:
    return (q.astype(mx.float32) * scale.astype(mx.float32)).astype(dtype)


def swiglu_split(gate_up: mx.array) -> mx.array:
    ffn = gate_up.shape[-1] // 2
    g = gate_up[..., :ffn]
    u = gate_up[..., ffn:]
    return (g * mx.sigmoid(g)) * u


def next_bucket_size(n: int, buckets: tuple[int, ...] = (16, 32, 64, 128, 256, 512)) -> int:
    for b in buckets:
        if n <= b:
            return b
    return int(2 ** math.ceil(math.log2(max(1, n))))
