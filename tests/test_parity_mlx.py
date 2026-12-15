"""Golden numerical parity tests for `MLXMetalBackend` against `gld-llm` reference fixtures.

Runs strictly on CPU (`device="cpu"` -> `with mx.stream(mx.cpu)`), touching zero GPU resources.
Verifies:
  1. Exact fp32 logit parity vs `gld-llm/train/model.py` + `train/loop_runtime.py` (prefill + decode)
  2. Chunked prefill (chunk=3 crossing Canon K=4 and Engram 2/3-gram) == full prefill
  3. Concurrent ragged multi-user batching == isolated single-request decoding
  4. Prefix caching with `Canon` + `Engram` `SlotSnapshot` == fresh uncached prefill
  5. DoLa early-layer logit parity (`layer 1` post-Engram)
  6. INT8 quantized KV cache accuracy
  7. Hot-swappable CoW Engram delta cartridge isolation (0.0 collateral drift on base)
"""
from __future__ import annotations

import json
import threading
import unittest
from pathlib import Path

import mlx.core as mx
import numpy as np

from gld_serve.backends.base import SamplingParams, StepBatch
from gld_serve.backends.mlx_metal import MLXMetalBackend
from gld_serve.core.bundle import load_bundle
from gld_serve.core.engine import InferenceEngine

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "tiny_engram_v1"


class TestMLXParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = load_bundle(FIXTURE)
        cls.ref_meta = json.loads((FIXTURE / "parity_reference.json").read_text())
        with mx.stream(mx.cpu):
            raw_ref = mx.load(str(FIXTURE / "parity_reference.safetensors"))
            cls.ref_logits_a = np.array(raw_ref["logits_a"], dtype=np.float32)
            cls.ref_logits_b = np.array(raw_ref["logits_b"], dtype=np.float32)
            cls.ref_logits_c = np.array(raw_ref["logits_c"], dtype=np.float32)
            cls.ref_dola_l1_a = np.array(raw_ref["dola_early_l1_a"], dtype=np.float32)

    def _run_direct_rollout(
        self,
        backend: MLXMetalBackend,
        prompt: list[int],
        n_decode: int,
        block_size: int = 8,
        chunk_size: int | None = None,
    ) -> tuple[list[int], np.ndarray]:
        """Step the backend directly and capture exact per-step logits."""
        backend.reset_slot(0)
        n_blocks = (len(prompt) + n_decode + block_size) // block_size
        bt = np.arange(n_blocks, dtype=np.int32)[None, :]
        step_logits: list[np.ndarray] = []

        # Prefill (optionally chunked)
        cs = len(prompt) if chunk_size is None else chunk_size
        pos = 0
        logits = None
        while pos < len(prompt):
            end = min(len(prompt), pos + cs)
            emit = (end == len(prompt))
            chunk = prompt[pos:end]
            batch = StepBatch(
                tokens=np.asarray(chunk, dtype=np.int32),
                positions=np.arange(pos, end, dtype=np.int32),
                slot_ids=np.asarray([0], dtype=np.int32),
                seq_lens=np.asarray([end], dtype=np.int32),
                chunk_lens=np.asarray([len(chunk)], dtype=np.int32),
                block_tables=bt,
                emit_mask=np.asarray([emit], dtype=np.bool_),
                cartridge_ids=["base"],
                is_decode_only=(len(chunk) == 1),
            )
            logits = backend.forward_logits(batch)
            pos = end

        with mx.stream(mx.cpu):
            mx.eval(logits)
            l0 = np.array(logits[0].astype(mx.float32))
        step_logits.append(l0)
        nxt = int(np.argmax(l0))
        gen = [nxt]

        for _ in range(n_decode - 1):
            batch = StepBatch(
                tokens=np.asarray([nxt], dtype=np.int32),
                positions=np.asarray([pos], dtype=np.int32),
                slot_ids=np.asarray([0], dtype=np.int32),
                seq_lens=np.asarray([pos + 1], dtype=np.int32),
                chunk_lens=np.asarray([1], dtype=np.int32),
                block_tables=bt,
                emit_mask=np.asarray([True], dtype=np.bool_),
                cartridge_ids=["base"],
                is_decode_only=True,
            )
            logits = backend.forward_logits(batch)
            with mx.stream(mx.cpu):
                mx.eval(logits)
                li = np.array(logits[0].astype(mx.float32))
            step_logits.append(li)
            nxt = int(np.argmax(li))
            gen.append(nxt)
            pos += 1

        return gen, np.stack(step_logits, axis=0)

    def test_exact_fp32_logit_parity_against_gld_llm(self):
        backend = MLXMetalBackend(device="cpu")
        backend.load_bundle(self.bundle)
        backend.init_pools(max_blocks=64, block_size=8, max_slots=4, kv_dtype="float32")

        gen_a, logits_a = self._run_direct_rollout(backend, self.ref_meta["prompt_a"], n_decode=6)
        self.assertEqual(gen_a, self.ref_meta["gen_a"])
        self.assertLess(float(np.max(np.abs(logits_a - self.ref_logits_a))), 1e-4)

        gen_b, logits_b = self._run_direct_rollout(backend, self.ref_meta["prompt_b"], n_decode=5)
        self.assertEqual(gen_b, self.ref_meta["gen_b"])
        self.assertLess(float(np.max(np.abs(logits_b - self.ref_logits_b))), 1e-4)

        gen_c, logits_c = self._run_direct_rollout(backend, self.ref_meta["prompt_c"], n_decode=4)
        self.assertEqual(gen_c, self.ref_meta["gen_c"])
        self.assertLess(float(np.max(np.abs(logits_c - self.ref_logits_c))), 1e-4)

    def test_chunked_prefill_matches_full_prefill_across_canon_and_engram(self):
        backend = MLXMetalBackend(device="cpu")
        backend.load_bundle(self.bundle)
        backend.init_pools(max_blocks=64, block_size=8, max_slots=4, kv_dtype="float32")

        # chunk_size=3 splits across Canon (K=4), Engram (orders 2,3), and block boundaries (8)
        gen_chunked, logits_chunked = self._run_direct_rollout(
            backend, self.ref_meta["prompt_a"], n_decode=6, chunk_size=3
        )
        self.assertEqual(gen_chunked, self.ref_meta["gen_a"])
        self.assertLess(float(np.max(np.abs(logits_chunked - self.ref_logits_a))), 1e-4)

    def test_concurrent_ragged_batch_and_prefix_cache_canon_parity(self):
        backend = MLXMetalBackend(device="cpu")
        engine = InferenceEngine(
            self.bundle,
            backend,
            kv_pool_mb=8.0,
            block_size=8,
            max_slots=8,
            max_batch_tokens=64,
            max_prefill_chunk=5,
            kv_dtype="float32",
            enable_prefix_cache=True,
        )
        engine.start()
        try:
            # 1. Run prompt_a first so its 16-token prefix (and 8-token shared prefix? Note prompt_a len=20 -> aligned=16)
            # Wait: prefix_ids len=10, prompt_a len=20, prompt_c len=20 -> let's first warm the 8-token prefix via prompt_a[:9]
            # then run prompt_a, prompt_b, prompt_c concurrently so prompt_a & prompt_c BOTH hit the cached 8-tok prefix!
            _, _, _ = engine.generate_sync(
                prompt_tokens=self.ref_meta["prefix_ids"],
                max_tokens=1,
                sampling=SamplingParams(temperature=0.0),
                eos_token_ids=set(),
            )
            self.assertGreaterEqual(engine.kv_manager.num_cached_checkpoints, 1)

            results: dict[str, list[int]] = {}
            errors: list[Exception] = []

            def worker(key: str, prompt: list[int], n_tok: int):
                try:
                    _, toks, _ = engine.generate_sync(
                        prompt_tokens=prompt,
                        max_tokens=n_tok,
                        sampling=SamplingParams(temperature=0.0),
                        eos_token_ids=set(),
                    )
                    results[key] = toks
                except Exception as exc:
                    errors.append(exc)

            threads = [
                threading.Thread(target=worker, args=("a", self.ref_meta["prompt_a"], 6)),
                threading.Thread(target=worker, args=("b", self.ref_meta["prompt_b"], 5)),
                threading.Thread(target=worker, args=("c", self.ref_meta["prompt_c"], 4)),
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            self.assertFalse(errors, f"Worker errors: {errors}")
            # Both prompt_a and prompt_c shared the cached 8-token prefix + Canon snapshot!
            self.assertGreaterEqual(engine.kv_manager.prefix_hits, 2)
            self.assertGreaterEqual(engine.kv_manager.prefix_tokens_saved, 16)
            self.assertEqual(results["a"], self.ref_meta["gen_a"])
            self.assertEqual(results["b"], self.ref_meta["gen_b"])
            self.assertEqual(results["c"], self.ref_meta["gen_c"])
        finally:
            engine.stop()

    def test_dola_early_layer_logits_parity(self):
        backend = MLXMetalBackend(device="cpu")
        backend.load_bundle(self.bundle)
        backend.init_pools(max_blocks=32, block_size=8, max_slots=2, kv_dtype="float32")
        backend.reset_slot(0)

        prompt = self.ref_meta["prompt_a"]
        bt = np.arange(4, dtype=np.int32)[None, :]
        batch = StepBatch(
            tokens=np.asarray(prompt, dtype=np.int32),
            positions=np.arange(len(prompt), dtype=np.int32),
            slot_ids=np.asarray([0], dtype=np.int32),
            seq_lens=np.asarray([len(prompt)], dtype=np.int32),
            chunk_lens=np.asarray([len(prompt)], dtype=np.int32),
            block_tables=bt,
            emit_mask=np.asarray([True], dtype=np.bool_),
            cartridge_ids=["base"],
            is_decode_only=False,
            dola_layers=[1],
        )
        final_logits, early_map = backend.forward_logits(batch)
        with mx.stream(mx.cpu):
            mx.eval(final_logits, early_map[1])
            early_np = np.array(early_map[1][0].astype(mx.float32))
        self.assertLess(float(np.max(np.abs(early_np - self.ref_dola_l1_a))), 1e-4)

    def test_int8_kv_cache_accuracy(self):
        backend = MLXMetalBackend(device="cpu")
        backend.load_bundle(self.bundle)
        backend.init_pools(max_blocks=64, block_size=8, max_slots=4, kv_dtype="int8")

        gen_a, logits_a = self._run_direct_rollout(backend, self.ref_meta["prompt_a"], n_decode=6)
        self.assertEqual(gen_a, self.ref_meta["gen_a"])
        self.assertLess(float(np.max(np.abs(logits_a - self.ref_logits_a))), 2e-2)

    def test_hot_swappable_cow_engram_cartridge_isolation(self):
        backend = MLXMetalBackend(device="cpu")
        backend.load_bundle(self.bundle)
        backend.init_pools(max_blocks=64, block_size=8, max_slots=4, kv_dtype="float32")

        # Patch all 512 rows in a custom delta cartridge with a large shift so logits clearly differ
        n_rows = self.bundle.engram.n_heads * self.bundle.engram.n_slots
        delta = {r: np.full((self.bundle.engram.d_mem,), 2.0, dtype=np.float32) for r in range(n_rows)}
        backend.register_cartridge("dutch-law", delta_rows=delta)

        # Run slot 0 ("base") and slot 1 ("dutch-law") in the SAME ragged batch!
        backend.reset_slot(0)
        backend.reset_slot(1)
        prompt = self.ref_meta["prompt_a"]
        L = len(prompt)
        bt = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
        batch = StepBatch(
            tokens=np.asarray(prompt + prompt, dtype=np.int32),
            positions=np.concatenate([np.arange(L, dtype=np.int32), np.arange(L, dtype=np.int32)]),
            slot_ids=np.asarray([0, 1], dtype=np.int32),
            seq_lens=np.asarray([L, L], dtype=np.int32),
            chunk_lens=np.asarray([L, L], dtype=np.int32),
            block_tables=bt,
            emit_mask=np.asarray([True, True], dtype=np.bool_),
            cartridge_ids=["base", "dutch-law"],
            is_decode_only=False,
        )
        logits = backend.forward_logits(batch)
        with mx.stream(mx.cpu):
            mx.eval(logits)
            l_base = np.array(logits[0].astype(mx.float32))
            l_law = np.array(logits[1].astype(mx.float32))

        # Slot 0 ("base") has ZERO collateral drift vs golden reference
        self.assertLess(float(np.max(np.abs(l_base - self.ref_logits_a[0]))), 1e-4)
        # Slot 1 ("dutch-law") clearly shifted
        self.assertGreater(float(np.max(np.abs(l_law - l_base))), 1e-2)


if __name__ == "__main__":
    unittest.main()
