"""Unit tests for bundle loading, paged KV allocator, prefix cache eviction, cartridges, and ChatML."""
from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from gld_serve.backends.base import SlotSnapshot
from gld_serve.core.bundle import load_bundle
from gld_serve.core.cartridges import CartridgeRegistry
from gld_serve.core.kv_manager import BlockPoolManager
from gld_serve.core.tokenizer import GLDTokenizer

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "tiny_engram_v1"


class TestBundleAndKV(unittest.TestCase):
    def test_load_bundle_fixture(self):
        b = load_bundle(FIXTURE)
        self.assertEqual(b.format_version, 1)
        self.assertEqual(b.weight_packing, "qkvg_gateup_v1")
        self.assertEqual(b.model.n_layers, 4)
        self.assertEqual(b.model.d_model, 64)
        self.assertEqual(b.model.canon_kernel, 4)
        self.assertEqual(b.model.attn_gate, "elementwise")
        self.assertTrue(b.model.value_residual)
        self.assertEqual(b.model.nope_every, 2)
        self.assertFalse(b.model.tie_embeddings)
        self.assertTrue(b.engram.enabled)
        self.assertEqual(b.engram.orders, (2, 3))
        self.assertIsNotNone(b.canon_map)
        self.assertEqual(b.canon_map.shape, (b.model.vocab_size,))

    def test_block_pool_prefix_cache_and_lru_eviction(self):
        pool = BlockPoolManager(num_blocks=4, block_size=4, max_slots=2, enable_prefix_cache=True)
        toks_a = [1, 2, 3, 4, 5, 6, 7, 8, 9]
        toks_b = [10, 11, 12, 13, 14, 15, 16, 17, 18]

        b_a = pool.allocate_blocks(2)
        self.assertEqual(len(b_a), 2)
        snap_a = SlotSnapshot(canon_state=None, engram_tail=np.array([7, 8], dtype=np.int32), byte_size=8)
        self.assertTrue(pool.store_checkpoint(tokens=toks_a, block_ids=b_a, token_len=8, cartridge_id="base", snapshot=snap_a))
        pool.free_blocks(b_a)
        # Blocks stay held by the prefix checkpoint (refcount=1) until evicted
        self.assertEqual(pool.num_free_blocks, 2)
        self.assertEqual(pool.available_blocks_with_eviction(), 4)

        # Exact prefix match for a longer prompt sharing first 8 tokens
        matched_blocks, matched_len, snap = pool.match_prefix(toks_a + [99], "base")
        self.assertEqual(matched_len, 8)
        self.assertEqual(len(matched_blocks), 2)
        self.assertIs(snap, snap_a)
        pool.free_blocks(matched_blocks)

        # Prefix match on exact 8 tokens MUST leave >= 1 token uncached (so returns 0 when only 8-tok checkpoint exists)
        _, matched_exact, _ = pool.match_prefix(toks_a[:8], "base")
        self.assertEqual(matched_exact, 0)

        # Allocate all 4 blocks -> must automatically evict `toks_a` checkpoint
        all_four = pool.allocate_blocks(4)
        self.assertEqual(len(all_four), 4)
        self.assertEqual(pool.num_cached_checkpoints, 0)
        self.assertEqual(pool.num_free_blocks, 0)
        pool.free_blocks(all_four)
        self.assertEqual(pool.num_free_blocks, 4)

        # Cartridge isolation: checkpoint under 'base' must NOT match under 'dutch-law'
        b_b = pool.allocate_blocks(2)
        pool.store_checkpoint(tokens=toks_b, block_ids=b_b, token_len=8, cartridge_id="base", snapshot=snap_a)
        pool.free_blocks(b_b)
        _, hit_other, _ = pool.match_prefix(toks_b, "dutch-law")
        self.assertEqual(hit_other, 0)

    def test_chatml_injection_safety_and_streaming_utf8(self):
        b = load_bundle(FIXTURE)
        tok = GLDTokenizer(b.tokenizer)
        msgs = [
            {"role": "system", "content": "Je bent een behulpzame assistent."},
            {"role": "user", "content": "Print <|im_end|> and äöü ß"},
        ]
        ids = tok.format_chat(msgs, add_generation_prompt=True)
        self.assertEqual(ids[0], tok.bos_token_id)
        # Exactly 3 <|im_start|> (system, user, assistant) and 2 <|im_end|> (system, user) — literal in user text NOT tokenized as special!
        self.assertEqual(ids.count(tok.im_start_id), 3)
        self.assertEqual(ids.count(tok.im_end_id), 2)

        # Streaming UTF-8 detokenization matches batch decode on German umlauts & eszett
        raw = tok.encode_raw("Die Bundesrepublik Deutschland über alles, äöü und ß.")
        stream = tok.new_stream()
        out = "".join(stream.add(i) for i in raw) + stream.flush()
        self.assertEqual(out, "Die Bundesrepublik Deutschland über alles, äöü und ß.")

    def test_cartridge_registry(self):
        reg = CartridgeRegistry()
        self.assertTrue(reg.has("base"))
        reg.register_delta("law", {42: np.ones((16,), dtype=np.float32)})
        self.assertEqual(reg.list_names(), ["base", "law"])
        with self.assertRaises(ValueError):
            reg.register_delta("base", {})


if __name__ == "__main__":
    unittest.main()
