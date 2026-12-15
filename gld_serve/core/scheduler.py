"""Iteration-level continuous batching scheduler with chunked prefill and prefix checkpointing."""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from gld_serve.backends.base import SamplingParams, SlotSnapshot, StepBatch
from gld_serve.core.kv_manager import BlockPoolManager


@dataclass
class SequenceState:
    request_id: str
    prompt_tokens: list[int]
    max_tokens: int
    sampling: SamplingParams
    stop_strings: tuple[str, ...] = ()
    eos_token_ids: set[int] = field(default_factory=set)
    cartridge_id: str = "base"
    created_at: float = field(default_factory=time.monotonic)

    # Assigned on admission
    slot_id: int | None = None
    block_ids: list[int] = field(default_factory=list)
    prefill_pos: int = 0          # number of prompt tokens already processed into KV
    kv_len: int = 0               # total tokens currently in KV cache
    generated_tokens: list[int] = field(default_factory=list)
    pending_snapshot_restore: SlotSnapshot | None = None
    checkpoint_target_len: int = 0  # block-aligned prompt length to snapshot after prefill chunk
    cancelled: bool = False
    finished: bool = False
    finish_reason: str | None = None

    @property
    def is_prefilling(self) -> bool:
        return self.prefill_pos < len(self.prompt_tokens)


@dataclass
class ScheduledIteration:
    batch: StepBatch
    sequences: list[SequenceState]           # all sequences in `batch` (in order)
    emitting_sequences: list[SequenceState]  # subset where `emit_mask` is True
    checkpoint_after: list[tuple[SequenceState, int]]  # (seq, token_len) to snapshot post-forward
    restore_before: list[tuple[int, SlotSnapshot]]     # (slot_id, snap) to restore pre-forward
    reset_before: list[int]                            # slot_ids to zero pre-forward


class Scheduler:
    """Schedules decode + chunked-prefill iterations within strict token and KV block budgets."""

    def __init__(
        self,
        kv_manager: BlockPoolManager,
        *,
        max_context: int,
        max_batch_tokens: int = 512,
        max_prefill_chunk: int = 256,
        max_active_seqs: int = 64,
    ):
        self.kv = kv_manager
        self.max_context = max_context
        self.max_batch_tokens = max_batch_tokens
        self.max_prefill_chunk = max_prefill_chunk
        self.max_active_seqs = min(max_active_seqs, kv_manager.max_slots)

        self.waiting: deque[SequenceState] = deque()
        self.running: list[SequenceState] = []
        self._by_id: dict[str, SequenceState] = {}

    @property
    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def add_request(self, seq: SequenceState) -> None:
        if not seq.prompt_tokens:
            raise ValueError("SequenceState.prompt_tokens must be non-empty")
        if len(seq.prompt_tokens) > self.max_context:
            # Left-trim preserving BOS if present
            keep = self.max_context
            bos = seq.prompt_tokens[0]
            seq.prompt_tokens = [bos] + seq.prompt_tokens[-(keep - 1):] if keep > 1 else seq.prompt_tokens[-keep:]
        self.waiting.append(seq)
        self._by_id[seq.request_id] = seq

    def cancel_request(self, request_id: str) -> SequenceState | None:
        seq = self._by_id.get(request_id)
        if seq is None:
            return None
        seq.cancelled = True
        seq.finished = True
        seq.finish_reason = "cancelled"
        if seq in self.waiting:
            self.waiting.remove(seq)
            self._by_id.pop(request_id, None)
        elif seq in self.running:
            self.release_sequence(seq)
        return seq

    def release_sequence(self, seq: SequenceState) -> None:
        if seq in self.running:
            self.running.remove(seq)
        if seq.block_ids:
            self.kv.free_blocks(seq.block_ids)
            seq.block_ids = []
        if seq.slot_id is not None:
            self.kv.free_slot(seq.slot_id)
            seq.slot_id = None
        self._by_id.pop(seq.request_id, None)

    def _ensure_blocks_for(self, seq: SequenceState, target_len: int) -> bool:
        needed = math.ceil(target_len / self.kv.block_size)
        missing = needed - len(seq.block_ids)
        if missing <= 0:
            return True
        new_blocks = self.kv.allocate_blocks(missing)
        if new_blocks is None:
            return False
        seq.block_ids.extend(new_blocks)
        return True

    def _admit_waiting(self, restore_before: list[tuple[int, SlotSnapshot]], reset_before: list[int]) -> None:
        while self.waiting and len(self.running) < self.max_active_seqs:
            seq = self.waiting[0]
            if seq.cancelled:
                self.waiting.popleft()
                self._by_id.pop(seq.request_id, None)
                continue

            if self.kv.num_free_slots == 0:
                break

            # Estimate blocks needed for the first prefill chunk (at least 1 block)
            prompt_len = len(seq.prompt_tokens)
            first_chunk_blocks = math.ceil(min(prompt_len, self.max_prefill_chunk) / self.kv.block_size)
            if self.kv.available_blocks_with_eviction() < first_chunk_blocks:
                break

            slot_id = self.kv.allocate_slot()
            assert slot_id is not None
            matched_blocks, matched_len, snap = self.kv.match_prefix(seq.prompt_tokens, seq.cartridge_id)

            # Allocate blocks for first un-cached chunk
            rem = prompt_len - matched_len
            first_len = matched_len + min(rem, self.max_prefill_chunk)
            extra_blocks_needed = math.ceil(first_len / self.kv.block_size) - len(matched_blocks)
            extra_blocks = self.kv.allocate_blocks(max(0, extra_blocks_needed))
            if extra_blocks is None:
                if matched_blocks:
                    self.kv.free_blocks(matched_blocks)
                self.kv.free_slot(slot_id)
                break

            self.waiting.popleft()
            seq.slot_id = slot_id
            seq.block_ids = matched_blocks + extra_blocks
            seq.prefill_pos = matched_len
            seq.kv_len = matched_len

            if snap is not None:
                restore_before.append((slot_id, snap))
            else:
                reset_before.append(slot_id)

            # Align one checkpoint at the largest full block of the prompt if > matched_len
            full_prompt_aligned = (prompt_len // self.kv.block_size) * self.kv.block_size
            if self.kv.enable_prefix_cache and full_prompt_aligned > matched_len:
                seq.checkpoint_target_len = full_prompt_aligned
            else:
                seq.checkpoint_target_len = 0

            self.running.append(seq)

    def schedule_next(self) -> ScheduledIteration | None:
        """Build the next unified ragged batch (all active decodes + budgeted prefill chunks)."""
        restore_before: list[tuple[int, SlotSnapshot]] = []
        reset_before: list[int] = []
        self._admit_waiting(restore_before, reset_before)

        if not self.running:
            return None

        # Priority 1: decoding sequences (1 token each — keeps streaming latency flat)
        decoding = [s for s in self.running if not s.is_prefilling and not s.finished]
        prefilling = [s for s in self.running if s.is_prefilling and not s.finished]

        selected: list[tuple[SequenceState, list[int], int, bool, int]] = []
        # Each tuple: (seq, chunk_tokens, start_pos, emit, checkpoint_len_or_0)
        token_budget = self.max_batch_tokens

        for seq in decoding:
            if token_budget <= 0:
                break
            next_pos = seq.kv_len
            if next_pos >= self.max_context:
                seq.finished = True
                seq.finish_reason = "length"
                continue
            if not self._ensure_blocks_for(seq, next_pos + 1):
                # Pool saturated: skip this decode for one step (will resume as blocks free)
                continue
            last_tok = seq.generated_tokens[-1]
            selected.append((seq, [last_tok], next_pos, True, 0))
            token_budget -= 1

        # Priority 2: prefill chunks within remaining token budget
        prefill_budget = min(token_budget, self.max_prefill_chunk) if selected else self.max_batch_tokens
        for seq in prefilling:
            if prefill_budget <= 0:
                break
            start = seq.prefill_pos
            prompt_len = len(seq.prompt_tokens)
            rem = prompt_len - start
            chunk = min(rem, prefill_budget, self.max_prefill_chunk)

            # If we want to snapshot a full-block prefix checkpoint and this chunk would cross it,
            # end the chunk cleanly at `checkpoint_target_len` so the snapshot is bit-exact!
            cp_len = 0
            if seq.checkpoint_target_len > start and start + chunk >= seq.checkpoint_target_len:
                chunk = seq.checkpoint_target_len - start
                cp_len = seq.checkpoint_target_len

            target_len = start + chunk
            if not self._ensure_blocks_for(seq, target_len):
                continue

            chunk_toks = seq.prompt_tokens[start:target_len]
            emit = (target_len == prompt_len)
            selected.append((seq, chunk_toks, start, emit, cp_len))
            prefill_budget -= chunk

        if not selected:
            return None

        # Assemble flattened ragged arrays
        all_tokens: list[int] = []
        all_positions: list[int] = []
        slot_ids: list[int] = []
        seq_lens: list[int] = []
        chunk_lens: list[int] = []
        emit_mask: list[bool] = []
        cartridge_ids: list[str] = []
        dola_layers: list[int | None] = []
        seqs: list[SequenceState] = []
        emitting: list[SequenceState] = []
        checkpoint_after: list[tuple[SequenceState, int]] = []

        max_blocks = max(len(seq.block_ids) for seq, *_ in selected)
        block_tables = np.zeros((len(selected), max_blocks), dtype=np.int32)

        for idx, (seq, chunk_toks, start_pos, emit, cp_len) in enumerate(selected):
            n = len(chunk_toks)
            all_tokens.extend(chunk_toks)
            all_positions.extend(range(start_pos, start_pos + n))
            assert seq.slot_id is not None
            slot_ids.append(seq.slot_id)
            new_len = start_pos + n
            seq_lens.append(new_len)
            chunk_lens.append(n)
            emit_mask.append(emit)
            cartridge_ids.append(seq.cartridge_id)
            dola_layers.append(seq.sampling.dola_layer)
            block_tables[idx, : len(seq.block_ids)] = seq.block_ids

            # Advance sequence cursors (KV will hold `new_len` tokens once forward runs)
            if seq.is_prefilling:
                seq.prefill_pos = new_len
            seq.kv_len = new_len

            seqs.append(seq)
            if emit:
                emitting.append(seq)
            if cp_len > 0:
                seq.checkpoint_target_len = 0
                checkpoint_after.append((seq, cp_len))

        batch = StepBatch(
            tokens=np.asarray(all_tokens, dtype=np.int32),
            positions=np.asarray(all_positions, dtype=np.int32),
            slot_ids=np.asarray(slot_ids, dtype=np.int32),
            seq_lens=np.asarray(seq_lens, dtype=np.int32),
            chunk_lens=np.asarray(chunk_lens, dtype=np.int32),
            block_tables=block_tables,
            emit_mask=np.asarray(emit_mask, dtype=np.bool_),
            cartridge_ids=cartridge_ids,
            is_decode_only=all(c == 1 for c in chunk_lens),
            dola_layers=dola_layers,
        )
        return ScheduledIteration(
            batch=batch,
            sequences=seqs,
            emitting_sequences=emitting,
            checkpoint_after=checkpoint_after,
            restore_before=restore_before,
            reset_before=reset_before,
        )
