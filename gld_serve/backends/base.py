"""Strict hardware-backend contract for gld-serve.

Everything in `gld_serve.core` talks to hardware ONLY through `InferenceBackend` and the
plain dataclasses below. No core module imports MLX, PyTorch, or CUDA.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


@dataclass(frozen=True)
class SamplingParams:
    temperature: float = 0.0
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    seed: int | None = None
    dola_layer: int | None = None
    dola_alpha: float = 0.5
    n_logprobs: int = 0


@dataclass
class StepBatch:
    """Flattened ragged batch for one iteration (decode tokens + optional prefill chunks).

    All active sequences share one contiguous token axis `N = sum(seq_chunk_lens)`.
    Only the last token of each *emitting* sequence (decode steps and final prefill chunks)
    is projected through `lm_head`.
    """
    tokens: np.ndarray            # [N] int32
    positions: np.ndarray         # [N] int32 (per-sequence position of each token)
    slot_ids: np.ndarray          # [B] int32 (active engine slot per sequence in this step)
    seq_lens: np.ndarray          # [B] int32 (total KV length AFTER writing this chunk)
    chunk_lens: np.ndarray        # [B] int32 (number of tokens for each sequence in `tokens`)
    block_tables: np.ndarray      # [B, max_blocks_per_seq] int32 (physical KV block IDs)
    emit_mask: np.ndarray         # [B] bool (True if this sequence produces logits this step)
    cartridge_ids: list[str]      # [B] cartridge name per sequence ("base" by default)
    is_decode_only: bool          # True when all chunk_lens == 1 (fast decode path)
    dola_layers: list[int | None] = field(default_factory=list)


@dataclass
class StepOutputs:
    """Outputs for the `B_emit` sequences whose `emit_mask` was True in `StepBatch`."""
    emitted_slot_ids: list[int]
    next_tokens: list[int]
    logprobs_top: list[list[tuple[int, float]]] | None = None  # optional per-seq top-(id, logp)
    token_logprobs: list[float] | None = None


@dataclass
class SlotSnapshot:
    """Backend-owned opaque snapshot of a slot's tiny recurrent sidecar (`canon_state` + `engram_tail`)."""
    canon_state: Any
    engram_tail: np.ndarray       # [max_order - 1] int32
    byte_size: int


class InferenceBackend(Protocol):
    """The 5-method hardware boundary (implemented by `mlx_metal`, and later `cuda`)."""

    name: str

    def load_bundle(self, bundle: Any) -> None:
        """Load packed model weights, base Engram cartridge, and canonical token map."""
        ...

    def init_pools(
        self,
        *,
        max_blocks: int,
        block_size: int,
        max_slots: int,
        kv_dtype: str = "bfloat16",
    ) -> None:
        """Pre-allocate flat paged KV pool and fixed per-slot recurrent state (`canon_state`, `engram_tail`)."""
        ...

    def reset_slot(self, slot_id: int) -> None:
        """Zero out recurrent state (`canon_state`, `engram_tail`) for a freshly assigned slot."""
        ...

    def forward_logits(self, batch: StepBatch) -> Any:
        """Run one ragged iteration, updating KV blocks and slot state in place.

        Returns backend-native logits array `[B_emit, vocab_size]` (or tuple with DoLa early logits).
        """
        ...

    def sample_step(
        self,
        logits: Any,
        params: list[SamplingParams],
        *,
        recent_tokens: list[list[int]] | None = None,
        grammar_masks: list[np.ndarray | None] | None = None,
    ) -> tuple[Any, Any]:
        """Run batched sampling on device. Returns `(next_token_ids_handle, optional_logprobs_handle)`
        so the engine can overlap step `t+1` with CPU readback of step `t`."""
        ...

    def realize_tokens(self, tokens_handle: Any, logprobs_handle: Any, params: list[SamplingParams]) -> tuple[
        list[int], list[float] | None, list[list[tuple[int, float]]] | None
    ]:
        """Synchronize and pull sampled token IDs (and optional top-k logprobs) to host."""
        ...

    def snapshot_slot(self, slot_id: int) -> SlotSnapshot:
        """Capture `canon_state` + `engram_tail` for turn-boundary prefix caching."""
        ...

    def restore_slot(self, slot_id: int, snapshot: SlotSnapshot) -> None:
        """Restore `canon_state` + `engram_tail` into `slot_id` on a prefix-cache hit."""
        ...

    def register_cartridge(self, name: str, delta_rows: dict[int, np.ndarray] | None = None,
                           table_path: str | None = None) -> None:
        """Mount a domain/tenant Engram cartridge or sparse CoW delta overlay against the frozen backbone."""
        ...

    def memory_stats(self) -> dict[str, float]:
        """Return live device memory telemetry (MB)."""
        ...
