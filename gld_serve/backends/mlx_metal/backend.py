"""Apple Silicon MLX + Metal backend implementing the 5-method `InferenceBackend` protocol.

Supports every GLD-LLM architectural feature natively:
  - Fused `qkvg` (Q+K+V + elementwise/headwise attention output gate) & `gate_up` SwiGLU GEMMs
  - Per-layer `Canon` depthwise causal convs (`canon_attn` & `canon_mlp`) with fixed slot state
  - Layer-0 `value_residual` blended before paged KV write (zero persistent cache overhead)
  - Hybrid RoPE / NoPE (`nope_every`) with arbitrary per-token ragged positions
  - `Engram` multi-head exact + canonical hashed n-gram memory with hot-swappable cartridges
    and copy-on-write sparse row delta overlays
  - Optional per-request `DoLa` contrastive early-layer logits
  - Flat pre-allocated paged KV pool (BF16/FP16/FP32 or INT8 per-token-head quantized KV)
  - Strict CPU isolation when `device="cpu"` (`with mx.stream(mx.cpu)` — never touches the GPU)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np

from gld_serve.backends.base import SamplingParams, SlotSnapshot, StepBatch
from gld_serve.backends.mlx_metal.kernels import (
    apply_rope_varpos,
    batched_canon_decode,
    dequantize_kv_int8,
    ngram_hash_1d,
    paged_gqa_decode_metal,
    quantize_kv_int8,
    swiglu_split,
)
from gld_serve.core.bundle import GLDBundle

_STR_TO_MLX_DTYPE = {
    "bfloat16": mx.bfloat16,
    "bf16": mx.bfloat16,
    "float16": mx.float16,
    "fp16": mx.float16,
    "float32": mx.float32,
    "fp32": mx.float32,
}


@dataclass
class _LayerWeights:
    in_norm: mx.array
    post_norm: mx.array
    q_norm: mx.array
    k_norm: mx.array
    qkvg: mx.array
    o_proj: mx.array
    gate_up: mx.array
    down_proj: mx.array
    v_lambda: mx.array | None
    canon_attn: mx.array | None
    canon_mlp: mx.array | None
    use_rope: bool


class MLXMetalBackend:
    def __init__(self, *, device: str = "gpu", cache_limit_gb: float = 8.0):
        if device not in ("gpu", "cpu"):
            raise ValueError(f"Unsupported MLX device {device!r}; expected 'gpu' or 'cpu'")
        self.device_name = device
        self.name = f"mlx_{device}"
        self._stream = mx.cpu if device == "cpu" else mx.gpu
        self._use_metal = (device == "gpu")
        if device == "gpu" and cache_limit_gb > 0:
            mx.set_cache_limit(int(cache_limit_gb * (1024 ** 3)))

        self.bundle: GLDBundle | None = None
        self.dtype = mx.bfloat16
        self.embed_tokens: mx.array | None = None
        self.lm_head: mx.array | None = None
        self.final_norm: mx.array | None = None
        self.layers: list[_LayerWeights] = []

        # Engram backbone ABI weights + cartridges
        self.engram_key_proj: mx.array | None = None
        self.engram_val_proj: mx.array | None = None
        self.engram_h_norm: mx.array | None = None
        self.engram_k_norm: mx.array | None = None
        self.engram_gate_bias: mx.array | None = None
        self.canon_map: mx.array | None = None
        self._cartridge_tables: dict[str, mx.array] = {}
        self._cartridge_deltas: dict[str, dict[int, mx.array]] = {}

        # Pre-allocated paged KV pool & fixed per-slot state
        self.block_size = 16
        self.max_blocks = 0
        self.max_slots = 0
        self.kv_is_int8 = False
        self.kv_dtype = mx.bfloat16
        self.k_pool: list[mx.array] = []
        self.v_pool: list[mx.array] = []
        self.k_scale: list[mx.array] = []
        self.v_scale: list[mx.array] = []
        self.canon_attn_state: list[mx.array] = []  # per layer: [max_slots, K-1, d_model]
        self.canon_mlp_state: list[mx.array] = []   # per layer: [max_slots, K-1, d_model]
        self.engram_tail: mx.array | None = None    # [max_slots, max_lag] int32

    def load_bundle(self, bundle: GLDBundle) -> None:
        self.bundle = bundle
        self.dtype = _STR_TO_MLX_DTYPE[bundle.dtype]
        m = bundle.model

        with mx.stream(self._stream):
            raw = mx.load(str(bundle.weights_path))
            self.embed_tokens = raw["embed_tokens.weight"].astype(self.dtype)
            self.final_norm = raw["norm.weight"].astype(self.dtype)
            self.lm_head = (
                self.embed_tokens if m.tie_embeddings else raw["lm_head.weight"].astype(self.dtype)
            )
            self.layers = []
            for i in range(m.n_layers):
                p = f"layers.{i}"
                v_lam = raw.get(f"{p}.v_lambda")
                c_attn = raw.get(f"{p}.canon_attn.weight")
                c_mlp = raw.get(f"{p}.canon_mlp.weight")
                self.layers.append(
                    _LayerWeights(
                        in_norm=raw[f"{p}.in_norm.weight"].astype(self.dtype),
                        post_norm=raw[f"{p}.post_norm.weight"].astype(self.dtype),
                        q_norm=raw[f"{p}.q_norm.weight"].astype(self.dtype),
                        k_norm=raw[f"{p}.k_norm.weight"].astype(self.dtype),
                        qkvg=raw[f"{p}.qkvg.weight"].astype(self.dtype),
                        o_proj=raw[f"{p}.o_proj.weight"].astype(self.dtype),
                        gate_up=raw[f"{p}.gate_up.weight"].astype(self.dtype),
                        down_proj=raw[f"{p}.down_proj.weight"].astype(self.dtype),
                        v_lambda=None if v_lam is None else v_lam.astype(mx.float32),
                        canon_attn=None if c_attn is None else c_attn.astype(self.dtype),
                        canon_mlp=None if c_mlp is None else c_mlp.astype(self.dtype),
                        use_rope=m.layer_uses_rope(i),
                    )
                )

            if bundle.engram.enabled:
                self.engram_key_proj = raw["engram.key_proj.weight"].astype(self.dtype)
                self.engram_val_proj = raw["engram.val_proj.weight"].astype(self.dtype)
                self.engram_h_norm = raw["engram.h_norm.weight"].astype(self.dtype)
                self.engram_k_norm = raw["engram.k_norm.weight"].astype(self.dtype)
                self.engram_gate_bias = raw["engram.gate_bias"].astype(mx.float32)
                assert bundle.engram.table_path is not None
                eng_raw = mx.load(str(bundle.engram.table_path))
                self._cartridge_tables["base"] = eng_raw["table"].astype(self.dtype)
                if bundle.canon_map is not None:
                    self.canon_map = mx.array(bundle.canon_map, dtype=mx.int32)
                mx.eval(
                    self.engram_key_proj,
                    self.engram_val_proj,
                    self.engram_h_norm,
                    self.engram_k_norm,
                    self.engram_gate_bias,
                    self._cartridge_tables["base"],
                )
                if self.canon_map is not None:
                    mx.eval(self.canon_map)

            mx.eval(self.embed_tokens, self.final_norm, self.lm_head)
            for lw in self.layers:
                arrs = [lw.in_norm, lw.post_norm, lw.q_norm, lw.k_norm, lw.qkvg, lw.o_proj, lw.gate_up, lw.down_proj]
                if lw.v_lambda is not None:
                    arrs.append(lw.v_lambda)
                if lw.canon_attn is not None:
                    arrs.append(lw.canon_attn)
                if lw.canon_mlp is not None:
                    arrs.append(lw.canon_mlp)
                mx.eval(*arrs)

    def init_pools(
        self,
        *,
        max_blocks: int,
        block_size: int,
        max_slots: int,
        kv_dtype: str = "bfloat16",
    ) -> None:
        assert self.bundle is not None, "Call load_bundle() before init_pools()"
        m = self.bundle.model
        self.block_size = block_size
        self.max_blocks = max_blocks
        self.max_slots = max_slots
        self.kv_is_int8 = kv_dtype in ("int8", "q8")
        self.kv_dtype = mx.int8 if self.kv_is_int8 else _STR_TO_MLX_DTYPE[kv_dtype]

        total_kv_slots = max_blocks * block_size
        with mx.stream(self._stream):
            self.k_pool = [
                mx.zeros((total_kv_slots, m.n_kv_heads, m.head_dim), dtype=self.kv_dtype)
                for _ in range(m.n_layers)
            ]
            self.v_pool = [
                mx.zeros((total_kv_slots, m.n_kv_heads, m.head_dim), dtype=self.kv_dtype)
                for _ in range(m.n_layers)
            ]
            if self.kv_is_int8:
                self.k_scale = [
                    mx.ones((total_kv_slots, m.n_kv_heads, 1), dtype=mx.float16)
                    for _ in range(m.n_layers)
                ]
                self.v_scale = [
                    mx.ones((total_kv_slots, m.n_kv_heads, 1), dtype=mx.float16)
                    for _ in range(m.n_layers)
                ]
            else:
                self.k_scale = []
                self.v_scale = []

            if m.canon_kernel > 1:
                km1 = m.canon_kernel - 1
                self.canon_attn_state = [
                    mx.zeros((max_slots, km1, m.d_model), dtype=self.dtype) for _ in range(m.n_layers)
                ]
                self.canon_mlp_state = [
                    mx.zeros((max_slots, km1, m.d_model), dtype=self.dtype) for _ in range(m.n_layers)
                ]
                mx.eval(*self.canon_attn_state, *self.canon_mlp_state)
            else:
                self.canon_attn_state = []
                self.canon_mlp_state = []

            if self.bundle.engram.enabled and self.bundle.engram.max_lag > 0:
                self.engram_tail = mx.zeros((max_slots, self.bundle.engram.max_lag), dtype=mx.int32)
                mx.eval(self.engram_tail)
            else:
                self.engram_tail = None

            mx.eval(*self.k_pool, *self.v_pool)
            if self.kv_is_int8:
                mx.eval(*self.k_scale, *self.v_scale)

    def reset_slot(self, slot_id: int) -> None:
        assert self.bundle is not None
        m = self.bundle.model
        with mx.stream(self._stream):
            if m.canon_kernel > 1:
                zeros = mx.zeros((m.canon_kernel - 1, m.d_model), dtype=self.dtype)
                for i in range(m.n_layers):
                    self.canon_attn_state[i][slot_id] = zeros
                    self.canon_mlp_state[i][slot_id] = zeros
            if self.engram_tail is not None:
                self.engram_tail[slot_id] = mx.zeros((self.engram_tail.shape[1],), dtype=mx.int32)

    def register_cartridge(
        self,
        name: str,
        delta_rows: dict[int, np.ndarray] | None = None,
        table_path: str | None = None,
    ) -> None:
        with mx.stream(self._stream):
            if table_path is not None:
                raw = mx.load(str(table_path))
                self._cartridge_tables[name] = raw["table"].astype(self.dtype)
                mx.eval(self._cartridge_tables[name])
            elif delta_rows is not None:
                self._cartridge_deltas[name] = {
                    int(k): mx.array(v, dtype=self.dtype) for k, v in delta_rows.items()
                }
                if self._cartridge_deltas[name]:
                    mx.eval(*self._cartridge_deltas[name].values())

    def snapshot_slot(self, slot_id: int) -> SlotSnapshot:
        assert self.bundle is not None
        m = self.bundle.model
        with mx.stream(self._stream):
            canon_snap = None
            byte_size = 0
            if m.canon_kernel > 1:
                attn_s = mx.stack([self.canon_attn_state[i][slot_id] for i in range(m.n_layers)], axis=0)
                mlp_s = mx.stack([self.canon_mlp_state[i][slot_id] for i in range(m.n_layers)], axis=0)
                mx.eval(attn_s, mlp_s)
                # Copy to host numpy so snapshots never pin GPU pool memory
                canon_snap = (np.array(attn_s.astype(mx.float32)), np.array(mlp_s.astype(mx.float32)))
                byte_size += m.canon_bytes_per_slot(2)
            if self.engram_tail is not None:
                mx.eval(self.engram_tail)
                tail = np.array(self.engram_tail[slot_id], dtype=np.int32)
                byte_size += tail.nbytes
            else:
                tail = np.zeros((0,), dtype=np.int32)
        return SlotSnapshot(canon_state=canon_snap, engram_tail=tail, byte_size=byte_size)

    def restore_slot(self, slot_id: int, snapshot: SlotSnapshot) -> None:
        assert self.bundle is not None
        m = self.bundle.model
        with mx.stream(self._stream):
            if m.canon_kernel > 1 and snapshot.canon_state is not None:
                attn_np, mlp_np = snapshot.canon_state
                for i in range(m.n_layers):
                    self.canon_attn_state[i][slot_id] = mx.array(attn_np[i], dtype=self.dtype)
                    self.canon_mlp_state[i][slot_id] = mx.array(mlp_np[i], dtype=self.dtype)
            if self.engram_tail is not None and snapshot.engram_tail.size > 0:
                self.engram_tail[slot_id] = mx.array(snapshot.engram_tail, dtype=mx.int32)

    def _run_canon_ragged(
        self,
        x: mx.array,
        w: mx.array,
        state_pool: mx.array,
        batch: StepBatch,
        slot_ids_mx: mx.array,
    ) -> mx.array:
        """Apply Canon depthwise conv across a ragged batch (fast path for decode-only)."""
        if batch.is_decode_only:
            y, new_tails = batched_canon_decode(x, w, state_pool, slot_ids_mx, use_metal=self._use_metal)
            state_pool[slot_ids_mx] = new_tails
            return y

        K = int(w.shape[0])
        km1 = K - 1
        outs: list[mx.array] = []
        cursor = 0
        for b in range(len(batch.chunk_lens)):
            c = int(batch.chunk_lens[b])
            slot = int(batch.slot_ids[b])
            xb = x[cursor : cursor + c]  # [c, D]
            prev = state_pool[slot].astype(x.dtype)  # [K-1, D]
            xp = mx.concatenate([prev, xb], axis=0)  # [c + K - 1, D]
            acc = xp[km1 : km1 + c] * w[0]
            for k in range(1, K):
                acc = acc + xp[km1 - k : km1 - k + c] * w[k]
            outs.append(xb + acc)
            state_pool[slot] = xp[-km1:].astype(state_pool.dtype)
            cursor += c
        return mx.concatenate(outs, axis=0)

    def _run_engram_ragged(
        self,
        h: mx.array,
        tokens_mx: mx.array,
        positions_mx: mx.array,
        batch: StepBatch,
    ) -> mx.array:
        """Compute exact + canonical n-gram lookup, update per-slot tail, and apply gated residual."""
        assert self.bundle is not None
        ec = self.bundle.engram
        max_lag = ec.max_lag
        base_table = self._cartridge_tables["base"]

        gathered_chunks: list[mx.array] = []
        cursor = 0
        for b in range(len(batch.chunk_lens)):
            c = int(batch.chunk_lens[b])
            slot = int(batch.slot_ids[b])
            tok_slice = tokens_mx[cursor : cursor + c]
            pos_slice = positions_mx[cursor : cursor + c]

            if max_lag > 0:
                assert self.engram_tail is not None
                tail = self.engram_tail[slot]
                ctx = mx.concatenate([tail, tok_slice], axis=0)
                self.engram_tail[slot] = ctx[-max_lag:]
            else:
                ctx = tok_slice

            canon_ctx = self.canon_map[ctx] if (ec.use_canonical and self.canon_map is not None) else ctx

            head_indices: list[mx.array] = []
            head = 0
            for order in ec.orders:
                mul, xor = ec.seeds[head % len(ec.seeds)]
                idx_exact = ngram_hash_1d(
                    ctx, pos_slice, max_lag, order, mul, xor, ec.n_slots, ec.hash_const_a, ec.hash_const_b
                ) + head * ec.n_slots
                head_indices.append(idx_exact)
                head += 1
                if ec.use_canonical:
                    mul, xor = ec.seeds[head % len(ec.seeds)]
                    idx_canon = ngram_hash_1d(
                        canon_ctx, pos_slice, max_lag, order, mul, xor, ec.n_slots, ec.hash_const_a, ec.hash_const_b
                    ) + head * ec.n_slots
                    head_indices.append(idx_canon)
                    head += 1

            idx_b = mx.stack(head_indices, axis=-1)  # [c, n_heads]
            cname = batch.cartridge_ids[b]
            table = self._cartridge_tables.get(cname, base_table)
            g_b = table[idx_b]  # [c, n_heads, d_mem]

            # Apply sparse copy-on-write delta overlay if this request uses a delta cartridge
            delta_map = self._cartridge_deltas.get(cname)
            if delta_map:
                idx_np = np.array(idx_b)
                for ti in range(c):
                    for hi in range(ec.n_heads):
                        row_id = int(idx_np[ti, hi])
                        if row_id in delta_map:
                            g_b[ti, hi] = g_b[ti, hi] + delta_map[row_id]

            gathered_chunks.append(g_b)
            cursor += c

        gathered = mx.concatenate(gathered_chunks, axis=0)  # [N, n_heads, d_mem]
        N = h.shape[0]
        e = gathered.reshape(N, ec.n_heads * ec.d_mem).astype(self.dtype)
        assert self.engram_key_proj is not None and self.engram_val_proj is not None
        assert self.engram_h_norm is not None and self.engram_k_norm is not None
        assert self.engram_gate_bias is not None

        k = mx.fast.rms_norm(e @ self.engram_key_proj.T, self.engram_k_norm, self.bundle.model.norm_eps)
        q = mx.fast.rms_norm(h, self.engram_h_norm, self.bundle.model.norm_eps)
        scale = self.bundle.model.d_model ** -0.5
        logit = mx.sum(q * k, axis=-1, keepdims=True) * scale + self.engram_gate_bias.astype(self.dtype)
        g = mx.sigmoid(logit).astype(self.dtype)
        return (g * (e @ self.engram_val_proj.T)).astype(self.dtype)

    def _compute_flat_write_indices(self, batch: StepBatch) -> np.ndarray:
        """Map each ragged token to its physical flat index `phys_block * block_size + offset`."""
        flat = np.empty(batch.tokens.shape[0], dtype=np.int32)
        bs = self.block_size
        cursor = 0
        for b in range(len(batch.chunk_lens)):
            c = int(batch.chunk_lens[b])
            pos_slice = batch.positions[cursor : cursor + c]
            blk_idx = pos_slice // bs
            blk_off = pos_slice % bs
            phys = batch.block_tables[b, blk_idx]
            flat[cursor : cursor + c] = phys * bs + blk_off
            cursor += c
        return flat

    def _seq_flat_read_indices(self, block_row: np.ndarray, seq_len: int) -> mx.array:
        bs = self.block_size
        pos = np.arange(seq_len, dtype=np.int32)
        phys = block_row[pos // bs]
        return mx.array(phys * bs + (pos % bs), dtype=mx.int32)

    def _paged_attention_layer(
        self,
        layer_idx: int,
        q: mx.array,  # [N, n_heads, head_dim]
        batch: StepBatch,
        block_tables_mx: mx.array,
        seq_lens_mx: mx.array,
        read_indices_cache: list[mx.array],
    ) -> mx.array:
        """Compute paged GQA attention (Metal fast path on GPU decode, exact SDPA fallback otherwise)."""
        assert self.bundle is not None
        m = self.bundle.model
        scale = m.head_dim ** -0.5

        if self._use_metal and batch.is_decode_only and not self.kv_is_int8:
            return paged_gqa_decode_metal(
                q,
                self.k_pool[layer_idx],
                self.v_pool[layer_idx],
                block_tables_mx,
                seq_lens_mx,
                self.block_size,
                scale,
            )

        k_layer = self.k_pool[layer_idx]
        v_layer = self.v_pool[layer_idx]
        outs: list[mx.array] = []
        cursor = 0
        for b in range(len(batch.chunk_lens)):
            c = int(batch.chunk_lens[b])
            slen = int(batch.seq_lens[b])
            r_idx = read_indices_cache[b]
            k_seq = k_layer[r_idx]  # [slen, n_kv_heads, head_dim]
            v_seq = v_layer[r_idx]
            if self.kv_is_int8:
                k_seq = dequantize_kv_int8(k_seq, self.k_scale[layer_idx][r_idx], self.dtype)
                v_seq = dequantize_kv_int8(v_seq, self.v_scale[layer_idx][r_idx], self.dtype)
            elif k_seq.dtype != self.dtype:
                k_seq = k_seq.astype(self.dtype)
                v_seq = v_seq.astype(self.dtype)

            qb = q[cursor : cursor + c].transpose(1, 0, 2)[None]  # [1, nh, c, hd]
            kb = k_seq.transpose(1, 0, 2)[None]                   # [1, nkv, slen, hd]
            vb = v_seq.transpose(1, 0, 2)[None]

            mask = None
            if c > 1:
                start_pos = slen - c
                if start_pos == 0:
                    mask = "causal"
                else:
                    qi = mx.arange(start_pos, slen)[:, None]
                    mask = qi >= mx.arange(slen)[None, :]

            ob = mx.fast.scaled_dot_product_attention(qb, kb, vb, scale=scale, mask=mask)
            outs.append(ob[0].transpose(1, 0, 2))  # [c, nh, hd]
            cursor += c

        return mx.concatenate(outs, axis=0)

    def forward_logits(self, batch: StepBatch) -> Any:
        assert self.bundle is not None
        assert self.embed_tokens is not None and self.final_norm is not None and self.lm_head is not None
        m = self.bundle.model
        ec = self.bundle.engram

        # Indices of last token of each emitting sequence in the ragged batch
        emit_tok_indices: list[int] = []
        dola_needed_layers: set[int] = set()
        cursor = 0
        for b in range(len(batch.chunk_lens)):
            c = int(batch.chunk_lens[b])
            if batch.emit_mask[b]:
                emit_tok_indices.append(cursor + c - 1)
                dl = batch.dola_layers[b] if b < len(batch.dola_layers) else None
                if dl is not None:
                    dola_needed_layers.add(int(dl))
            cursor += c

        flat_write_np = self._compute_flat_write_indices(batch)

        with mx.stream(self._stream):
            tokens_mx = mx.array(batch.tokens, dtype=mx.int32)
            positions_mx = mx.array(batch.positions, dtype=mx.int32)
            slot_ids_mx = mx.array(batch.slot_ids, dtype=mx.int32)
            block_tables_mx = mx.array(batch.block_tables, dtype=mx.int32)
            seq_lens_mx = mx.array(batch.seq_lens, dtype=mx.int32)
            flat_write_mx = mx.array(flat_write_np, dtype=mx.int32)
            emit_idx_mx = mx.array(emit_tok_indices, dtype=mx.int32) if emit_tok_indices else None

            # Precompute read index lists once across all layers when using SDPA path
            read_indices_cache: list[mx.array] = []
            if not (self._use_metal and batch.is_decode_only and not self.kv_is_int8):
                for b in range(len(batch.chunk_lens)):
                    read_indices_cache.append(self._seq_flat_read_indices(batch.block_tables[b], int(batch.seq_lens[b])))

            h = self.embed_tokens[tokens_mx].astype(self.dtype)  # [N, d_model]
            v0: mx.array | None = None
            early_hidden: dict[int, mx.array] = {}

            q_dim, kv_dim = m.q_dim, m.kv_dim
            split_pts = [q_dim, q_dim + kv_dim]
            if m.g_dim > 0:
                split_pts.append(q_dim + 2 * kv_dim)

            for i, lw in enumerate(self.layers):
                h_in = mx.fast.rms_norm(h, lw.in_norm, m.norm_eps)
                if lw.canon_attn is not None:
                    h_in = self._run_canon_ragged(h_in, lw.canon_attn, self.canon_attn_state[i], batch, slot_ids_mx)

                qkvg = h_in @ lw.qkvg.T
                parts = mx.split(qkvg, split_pts, axis=-1)
                q = parts[0].reshape(-1, m.n_heads, m.head_dim)
                k = parts[1].reshape(-1, m.n_kv_heads, m.head_dim)
                v = parts[2].reshape(-1, m.n_kv_heads, m.head_dim)
                g_gate = parts[3] if m.g_dim > 0 else None

                v_raw = v
                if m.value_residual and i > 0 and v0 is not None and lw.v_lambda is not None:
                    lam = mx.sigmoid(lw.v_lambda).astype(self.dtype).reshape(1, m.n_kv_heads, 1)
                    v = (1.0 - lam) * v + lam * v0
                if i == 0 and m.value_residual:
                    v0 = v_raw

                q = mx.fast.rms_norm(q, lw.q_norm, m.norm_eps)
                k = mx.fast.rms_norm(k, lw.k_norm, m.norm_eps)
                if lw.use_rope:
                    q = apply_rope_varpos(q, positions_mx, m.rope_dims, m.rope_theta, m.rope_traditional)
                    k = apply_rope_varpos(k, positions_mx, m.rope_dims, m.rope_theta, m.rope_traditional)

                # Scatter newly computed (k, v) into flat paged KV pool
                if self.kv_is_int8:
                    kq, ks = quantize_kv_int8(k)
                    vq, vs = quantize_kv_int8(v)
                    self.k_pool[i][flat_write_mx] = kq
                    self.v_pool[i][flat_write_mx] = vq
                    self.k_scale[i][flat_write_mx] = ks
                    self.v_scale[i][flat_write_mx] = vs
                else:
                    self.k_pool[i][flat_write_mx] = k.astype(self.kv_dtype)
                    self.v_pool[i][flat_write_mx] = v.astype(self.kv_dtype)

                attn_out = self._paged_attention_layer(i, q, batch, block_tables_mx, seq_lens_mx, read_indices_cache)
                if m.attn_gate == "elementwise" and g_gate is not None:
                    attn_flat = attn_out.reshape(-1, q_dim) * mx.sigmoid(g_gate)
                elif m.attn_gate == "headwise" and g_gate is not None:
                    attn_flat = (attn_out * mx.sigmoid(g_gate)[..., None]).reshape(-1, q_dim)
                else:
                    attn_flat = attn_out.reshape(-1, q_dim)
                h = h + attn_flat @ lw.o_proj.T

                h_mlp = mx.fast.rms_norm(h, lw.post_norm, m.norm_eps)
                if lw.canon_mlp is not None:
                    h_mlp = self._run_canon_ragged(h_mlp, lw.canon_mlp, self.canon_mlp_state[i], batch, slot_ids_mx)
                h = h + swiglu_split(h_mlp @ lw.gate_up.T) @ lw.down_proj.T

                if ec.enabled and i == ec.after_layer:
                    h = h + self._run_engram_ragged(h, tokens_mx, positions_mx, batch)

                if emit_idx_mx is not None and i in dola_needed_layers:
                    early_hidden[i] = h[emit_idx_mx]

            if emit_idx_mx is None:
                # Non-emitting prefill chunk: evaluate state asynchronously without CPU sync
                state_arrays = [*self.k_pool, *self.v_pool, *self.canon_attn_state, *self.canon_mlp_state]
                if self.engram_tail is not None:
                    state_arrays.append(self.engram_tail)
                mx.async_eval(*state_arrays)
                return None

            h_emit = mx.fast.rms_norm(h[emit_idx_mx], self.final_norm, m.norm_eps)
            logits = h_emit @ self.lm_head.T  # [B_emit, vocab_size]

            if early_hidden:
                early_logits = {
                    layer_i: mx.fast.rms_norm(eh, self.final_norm, m.norm_eps) @ self.lm_head.T
                    for layer_i, eh in early_hidden.items()
                }
                return (logits, early_logits)
            return logits

    def sample_step(
        self,
        logits: Any,
        params: list[SamplingParams],
        *,
        recent_tokens: list[list[int]] | None = None,
        grammar_masks: list[np.ndarray | None] | None = None,
    ) -> tuple[Any, Any]:
        with mx.stream(self._stream):
            early_map: dict[int, mx.array] = {}
            if isinstance(logits, tuple):
                final_logits, early_map = logits
            else:
                final_logits = logits

            final_f32 = final_logits.astype(mx.float32)
            B = final_f32.shape[0]
            sampled: list[mx.array] = []
            logprobs_out: list[mx.array] | None = [] if any(p.n_logprobs > 0 for p in params) else None

            for i in range(B):
                p = params[i]
                row = final_f32[i]

                if p.dola_layer is not None and p.dola_layer in early_map:
                    amateur = early_map[p.dola_layer][i].astype(mx.float32)
                    row = (1.0 + p.dola_alpha) * row - p.dola_alpha * amateur

                if p.repetition_penalty != 1.0 and recent_tokens and recent_tokens[i]:
                    uniq = mx.array(sorted(set(recent_tokens[i])), dtype=mx.int32)
                    vals = row[uniq]
                    pen = float(p.repetition_penalty)
                    vals = mx.where(vals > 0, vals / pen, vals * pen)
                    row = row.at[uniq].multiply(0.0).at[uniq].add(vals)

                if grammar_masks is not None and grammar_masks[i] is not None:
                    mask_mx = mx.array(grammar_masks[i], dtype=mx.bool_)
                    row = mx.where(mask_mx, row, mx.array(-1e9, dtype=mx.float32))

                lp = row - mx.logsumexp(row, axis=-1, keepdims=True)
                if logprobs_out is not None:
                    logprobs_out.append(lp)

                if p.temperature <= 0.0:
                    tok = mx.argmax(lp, axis=-1)
                else:
                    if p.seed is not None:
                        mx.random.seed(int(p.seed))
                    scaled = lp / float(p.temperature)
                    if 0.0 < p.top_p < 1.0:
                        probs = mx.softmax(scaled, axis=-1)
                        order = mx.argsort(-probs, axis=-1)
                        sp = probs[order]
                        keep = (mx.cumsum(sp, axis=-1) - sp) < float(p.top_p)
                        sp = mx.where(keep, sp, 0.0)
                        sp = mx.maximum(sp, 1e-30)
                        tok = order[mx.random.categorical(mx.log(sp))]
                    else:
                        tok = mx.random.categorical(scaled)
                sampled.append(tok.astype(mx.int32))

            tok_vec = mx.stack(sampled, axis=0)
            lp_mat = mx.stack(logprobs_out, axis=0) if logprobs_out is not None else None

            # Trigger async evaluation of sampled tokens + mutated KV/Canon/Engram state immediately
            to_eval = [tok_vec, *self.k_pool, *self.v_pool, *self.canon_attn_state, *self.canon_mlp_state]
            if self.engram_tail is not None:
                to_eval.append(self.engram_tail)
            if lp_mat is not None:
                to_eval.append(lp_mat)
            mx.async_eval(*to_eval)
            return tok_vec, lp_mat

    def realize_tokens(
        self,
        tokens_handle: Any,
        logprobs_handle: Any,
        params: list[SamplingParams],
    ) -> tuple[list[int], list[float] | None, list[list[tuple[int, float]]] | None]:
        with mx.stream(self._stream):
            mx.eval(tokens_handle)
            next_ids = [int(x) for x in np.array(tokens_handle).tolist()]
            if logprobs_handle is None:
                return next_ids, None, None

            mx.eval(logprobs_handle)
            lp_np = np.array(logprobs_handle, dtype=np.float32)
            tok_lps: list[float] = []
            top_lps: list[list[tuple[int, float]]] = []
            for i, p in enumerate(params):
                tok_lps.append(float(lp_np[i, next_ids[i]]))
                k = min(max(0, p.n_logprobs), lp_np.shape[1])
                if k > 0:
                    idx = np.argpartition(-lp_np[i], k - 1)[:k]
                    order = idx[np.argsort(-lp_np[i, idx])]
                    top_lps.append([(int(j), float(lp_np[i, j])) for j in order])
                else:
                    top_lps.append([])
            return next_ids, tok_lps, top_lps

    def memory_stats(self) -> dict[str, float]:
        if self.device_name == "cpu":
            return {"device": 0.0, "active_mb": 0.0, "peak_mb": 0.0, "cache_mb": 0.0}
        return {
            "active_mb": round(mx.get_active_memory() / (1024 ** 2), 2),
            "peak_mb": round(mx.get_peak_memory() / (1024 ** 2), 2),
            "cache_mb": round(mx.get_cache_memory() / (1024 ** 2), 2),
        }
