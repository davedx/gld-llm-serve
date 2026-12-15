"""Fixed-pool paged KV block allocator + GLD-aware prefix cache with Canon/Engram snapshots.

Key GLD-LLM design invariant:
  Because `Canon` depthwise causal convs (`canon_kernel=4`) run twice per layer across all
  layers, their causal receptive field spans `2 * n_layers * (K - 1)` tokens (144 tokens at 24L).
  Therefore a cached KV prefix block chain can ONLY be resumed bit-identically if paired with
  the exact `SlotSnapshot` (`canon_state` + `engram_tail`) captured at that block boundary.

All cached prefixes end on exact `block_size` boundaries (`token_len % block_size == 0`) so
shared blocks are strictly immutable (zero partial-block aliasing, zero CoW block copies).
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import dataclass

from gld_serve.backends.base import SlotSnapshot


def _hash_block(parent_digest: bytes, tokens: tuple[int, ...], cartridge_id: str) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    h.update(parent_digest)
    h.update(cartridge_id.encode("utf-8"))
    h.update(b":")
    for t in tokens:
        h.update(int(t).to_bytes(4, "little", signed=False))
    return h.digest()


@dataclass
class PrefixCheckpoint:
    digest: bytes
    block_ids: tuple[int, ...]
    token_len: int
    cartridge_id: str
    snapshot: SlotSnapshot


class BlockPoolManager:
    """Manages fixed physical KV blocks, active slot allocation, and LRU prefix checkpoints."""

    def __init__(
        self,
        *,
        num_blocks: int,
        block_size: int,
        max_slots: int,
        enable_prefix_cache: bool = True,
        max_prefix_checkpoints: int = 512,
    ):
        if num_blocks <= 0 or block_size <= 0 or max_slots <= 0:
            raise ValueError("num_blocks, block_size, and max_slots must be positive")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.max_slots = max_slots
        self.enable_prefix_cache = enable_prefix_cache
        self.max_prefix_checkpoints = max_prefix_checkpoints

        self._refcounts = [0] * num_blocks
        self._free_blocks: list[int] = list(range(num_blocks - 1, -1, -1))
        self._free_slots: list[int] = list(range(max_slots - 1, -1, -1))

        # LRU map: digest -> PrefixCheckpoint (holds +1 refcount on each block in `block_ids`)
        self._checkpoints: OrderedDict[bytes, PrefixCheckpoint] = OrderedDict()

        # Telemetry
        self.prefix_hits: int = 0
        self.prefix_misses: int = 0
        self.prefix_tokens_saved: int = 0

    @property
    def num_free_blocks(self) -> int:
        return len(self._free_blocks)

    @property
    def num_free_slots(self) -> int:
        return len(self._free_slots)

    @property
    def num_cached_checkpoints(self) -> int:
        return len(self._checkpoints)

    def available_blocks_with_eviction(self) -> int:
        """Count free blocks plus blocks currently held ONLY by evictable prefix checkpoints."""
        if not self._checkpoints:
            return len(self._free_blocks)
        cache_refs: dict[int, int] = {}
        for cp in self._checkpoints.values():
            for bid in cp.block_ids:
                cache_refs[bid] = cache_refs.get(bid, 0) + 1
        reclaimable = sum(1 for bid, crefs in cache_refs.items() if self._refcounts[bid] == crefs)
        return len(self._free_blocks) + reclaimable

    def allocate_slot(self) -> int | None:
        if not self._free_slots:
            return None
        return self._free_slots.pop()

    def free_slot(self, slot_id: int) -> None:
        self._free_slots.append(slot_id)

    def _evict_one_checkpoint(self) -> bool:
        if not self._checkpoints:
            return False
        _, cp = self._checkpoints.popitem(last=False)
        self.free_blocks(cp.block_ids)
        return True

    def allocate_blocks(self, n: int) -> list[int] | None:
        if n == 0:
            return []
        while len(self._free_blocks) < n:
            if not self._evict_one_checkpoint():
                return None
        out = [self._free_blocks.pop() for _ in range(n)]
        for bid in out:
            self._refcounts[bid] = 1
        return out

    def retain_blocks(self, block_ids: tuple[int, ...] | list[int]) -> None:
        for bid in block_ids:
            assert self._refcounts[bid] > 0, f"Cannot retain unallocated block {bid}"
            self._refcounts[bid] += 1

    def free_blocks(self, block_ids: tuple[int, ...] | list[int]) -> None:
        for bid in block_ids:
            self._refcounts[bid] -= 1
            if self._refcounts[bid] == 0:
                self._free_blocks.append(bid)
            elif self._refcounts[bid] < 0:
                raise RuntimeError(f"Negative refcount on block {bid}")

    def compute_block_digests(self, tokens: list[int], cartridge_id: str) -> list[bytes]:
        """Compute rolling hashes for each full `block_size` prefix of `tokens`."""
        n_full = len(tokens) // self.block_size
        digests: list[bytes] = []
        parent = b"\x00" * 16
        for b in range(n_full):
            chunk = tuple(tokens[b * self.block_size : (b + 1) * self.block_size])
            parent = _hash_block(parent, chunk, cartridge_id)
            digests.append(parent)
        return digests

    def match_prefix(
        self, tokens: list[int], cartridge_id: str
    ) -> tuple[list[int], int, SlotSnapshot | None]:
        """Find the longest cached prefix checkpoint leaving at least 1 token to run.

        Returns `(retained_block_ids, matched_token_len, snapshot_or_None)`.
        """
        if not self.enable_prefix_cache or len(tokens) <= self.block_size:
            self.prefix_misses += 1
            return [], 0, None

        # Must leave >= 1 token un-cached so forward_logits produces first-token logits.
        max_full_blocks = (len(tokens) - 1) // self.block_size
        if max_full_blocks <= 0:
            self.prefix_misses += 1
            return [], 0, None

        digests = self.compute_block_digests(tokens[: max_full_blocks * self.block_size], cartridge_id)
        for digest in reversed(digests):
            cp = self._checkpoints.get(digest)
            if cp is not None:
                self._checkpoints.move_to_end(digest)
                self.retain_blocks(cp.block_ids)
                self.prefix_hits += 1
                self.prefix_tokens_saved += cp.token_len
                return list(cp.block_ids), cp.token_len, cp.snapshot

        self.prefix_misses += 1
        return [], 0, None

    def store_checkpoint(
        self,
        *,
        tokens: list[int],
        block_ids: list[int],
        token_len: int,
        cartridge_id: str,
        snapshot: SlotSnapshot,
    ) -> bool:
        """Register an immutable block-aligned prefix checkpoint with its `SlotSnapshot`."""
        if not self.enable_prefix_cache:
            return False
        if token_len <= 0 or token_len % self.block_size != 0:
            return False
        n_blocks = token_len // self.block_size
        if len(block_ids) < n_blocks or len(tokens) < token_len:
            return False

        digests = self.compute_block_digests(tokens[:token_len], cartridge_id)
        digest = digests[-1]
        if digest in self._checkpoints:
            self._checkpoints.move_to_end(digest)
            return True

        while len(self._checkpoints) >= self.max_prefix_checkpoints:
            self._evict_one_checkpoint()

        shared_blocks = tuple(block_ids[:n_blocks])
        self.retain_blocks(shared_blocks)
        self._checkpoints[digest] = PrefixCheckpoint(
            digest=digest,
            block_ids=shared_blocks,
            token_len=token_len,
            cartridge_id=cartridge_id,
            snapshot=snapshot,
        )
        return True

    def stats(self) -> dict[str, int]:
        return {
            "blocks_total": self.num_blocks,
            "blocks_free": self.num_free_blocks,
            "blocks_used": self.num_blocks - self.num_free_blocks,
            "slots_total": self.max_slots,
            "slots_free": self.num_free_slots,
            "prefix_checkpoints": self.num_cached_checkpoints,
            "prefix_hits": self.prefix_hits,
            "prefix_misses": self.prefix_misses,
            "prefix_tokens_saved": self.prefix_tokens_saved,
        }
