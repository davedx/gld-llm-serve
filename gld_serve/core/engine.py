"""Dedicated single-GPU inference engine with thread-safe request queue and streaming token events."""
from __future__ import annotations

import asyncio
import queue
import threading
import time
import uuid
from dataclasses import dataclass

from gld_serve.backends.base import InferenceBackend, SamplingParams
from gld_serve.core.bundle import GLDBundle
from gld_serve.core.cartridges import CartridgeRegistry
from gld_serve.core.kv_manager import BlockPoolManager
from gld_serve.core.scheduler import Scheduler, SequenceState
from gld_serve.core.tokenizer import GLDTokenizer, StreamingDetokenizer


@dataclass
class TokenEvent:
    token_id: int | None
    text_delta: str
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    token_logprob: float | None = None
    top_logprobs: list[tuple[int, float]] | None = None
    error: str | None = None


@dataclass
class _RequestHandle:
    seq: SequenceState
    detok: StreamingDetokenizer
    loop: asyncio.AbstractEventLoop | None
    async_queue: asyncio.Queue[TokenEvent] | None
    sync_queue: queue.Queue[TokenEvent] | None
    accumulated_text: str = ""
    emitted_len: int = 0


class InferenceEngine:
    """Owns the hardware backend exclusively on one dedicated worker thread.

    Inbound requests and cancellations arrive via thread-safe queues; outbound token deltas
    stream immediately into per-request asyncio/sync queues without stalling the engine loop.
    """

    def __init__(
        self,
        bundle: GLDBundle,
        backend: InferenceBackend,
        *,
        kv_pool_mb: float = 2048.0,
        block_size: int = 16,
        max_slots: int = 64,
        max_batch_tokens: int = 512,
        max_prefill_chunk: int = 256,
        kv_dtype: str = "bfloat16",
        enable_prefix_cache: bool = True,
    ):
        self.bundle = bundle
        self.backend = backend
        self.tokenizer = GLDTokenizer(bundle.tokenizer)
        self.cartridges = CartridgeRegistry(bundle.engram.table_path)
        self.kv_dtype = kv_dtype

        self.backend.load_bundle(bundle)
        bytes_per_elem = 1 if kv_dtype in ("int8", "q8") else (4 if kv_dtype == "float32" else 2)
        bytes_per_block = max(1, bundle.model.kv_bytes_per_token(bytes_per_elem) * block_size)
        num_blocks = max(max_slots * 2, int((kv_pool_mb * 1024 * 1024) // bytes_per_block))

        self.backend.init_pools(
            max_blocks=num_blocks,
            block_size=block_size,
            max_slots=max_slots,
            kv_dtype=kv_dtype,
        )
        self.kv_manager = BlockPoolManager(
            num_blocks=num_blocks,
            block_size=block_size,
            max_slots=max_slots,
            enable_prefix_cache=enable_prefix_cache,
        )
        self.scheduler = Scheduler(
            self.kv_manager,
            max_context=bundle.model.max_context,
            max_batch_tokens=max_batch_tokens,
            max_prefill_chunk=max_prefill_chunk,
            max_active_seqs=max_slots,
        )

        self._inbound: queue.Queue[tuple[str, object]] = queue.Queue()
        self._handles: dict[str, _RequestHandle] = {}
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        # Telemetry
        self._started_at = time.monotonic()
        self.total_requests = 0
        self.total_prompt_tokens = 0
        self.total_generated_tokens = 0
        self.total_steps = 0

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run_loop, name="gld-engine", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def register_cartridge_delta(self, name: str, delta_rows: dict) -> None:
        self.cartridges.register_delta(name, delta_rows)
        self.backend.register_cartridge(name, delta_rows=delta_rows)

    def submit_async(
        self,
        *,
        prompt_tokens: list[int],
        max_tokens: int,
        sampling: SamplingParams,
        stop_strings: tuple[str, ...] = (),
        eos_token_ids: set[int] | None = None,
        cartridge_id: str = "base",
        loop: asyncio.AbstractEventLoop,
    ) -> tuple[str, asyncio.Queue[TokenEvent]]:
        if not self.cartridges.has(cartridge_id):
            raise KeyError(f"Unknown cartridge {cartridge_id!r}")
        req_id = f"req-{uuid.uuid4().hex[:12]}"
        q: asyncio.Queue[TokenEvent] = asyncio.Queue()
        seq = SequenceState(
            request_id=req_id,
            prompt_tokens=list(prompt_tokens),
            max_tokens=max(0, int(max_tokens)),
            sampling=sampling,
            stop_strings=stop_strings,
            eos_token_ids=set(self.tokenizer.eos_token_ids if eos_token_ids is None else eos_token_ids),
            cartridge_id=cartridge_id,
        )
        handle = _RequestHandle(seq=seq, detok=self.tokenizer.new_stream(), loop=loop, async_queue=q, sync_queue=None)
        self._inbound.put(("add", handle))
        self._wake.set()
        return req_id, q

    def generate_sync(
        self,
        *,
        prompt_tokens: list[int],
        max_tokens: int = 64,
        sampling: SamplingParams | None = None,
        stop_strings: tuple[str, ...] = (),
        eos_token_ids: set[int] | None = None,
        cartridge_id: str = "base",
    ) -> tuple[str, list[int], str]:
        """Convenience synchronous helper (primarily for scripts and tests)."""
        if self._thread is None or not self._thread.is_alive():
            self.start()
        req_id = f"req-{uuid.uuid4().hex[:12]}"
        sq: queue.Queue[TokenEvent] = queue.Queue()
        seq = SequenceState(
            request_id=req_id,
            prompt_tokens=list(prompt_tokens),
            max_tokens=max(0, int(max_tokens)),
            sampling=sampling or SamplingParams(),
            stop_strings=stop_strings,
            eos_token_ids=set(self.tokenizer.eos_token_ids if eos_token_ids is None else eos_token_ids),
            cartridge_id=cartridge_id,
        )
        handle = _RequestHandle(seq=seq, detok=self.tokenizer.new_stream(), loop=None, async_queue=None, sync_queue=sq)
        self._inbound.put(("add", handle))
        self._wake.set()

        text_parts: list[str] = []
        toks: list[int] = []
        finish = "length"
        while True:
            ev = sq.get()
            if ev.error:
                raise RuntimeError(ev.error)
            if ev.token_id is not None:
                toks.append(ev.token_id)
            if ev.text_delta:
                text_parts.append(ev.text_delta)
            if ev.finish_reason is not None:
                finish = ev.finish_reason
                break
        return "".join(text_parts), toks, finish

    def cancel(self, request_id: str) -> None:
        self._inbound.put(("cancel", request_id))
        self._wake.set()

    def _emit_event(self, handle: _RequestHandle, ev: TokenEvent) -> None:
        if handle.async_queue is not None and handle.loop is not None:
            if not handle.loop.is_closed():
                handle.loop.call_soon_threadsafe(handle.async_queue.put_nowait, ev)
        elif handle.sync_queue is not None:
            handle.sync_queue.put(ev)

    def _drain_inbound(self) -> None:
        while True:
            try:
                cmd, payload = self._inbound.get_nowait()
            except queue.Empty:
                break
            if cmd == "add":
                handle = payload
                assert isinstance(handle, _RequestHandle)
                self.total_requests += 1
                self.total_prompt_tokens += len(handle.seq.prompt_tokens)
                if handle.seq.max_tokens == 0:
                    self._emit_event(
                        handle,
                        TokenEvent(
                            token_id=None,
                            text_delta="",
                            finish_reason="length",
                            prompt_tokens=len(handle.seq.prompt_tokens),
                            completion_tokens=0,
                        ),
                    )
                    continue
                self._handles[handle.seq.request_id] = handle
                self.scheduler.add_request(handle.seq)
            elif cmd == "cancel":
                req_id = str(payload)
                self.scheduler.cancel_request(req_id)
                handle = self._handles.pop(req_id, None)
                if handle is not None:
                    self._emit_event(
                        handle,
                        TokenEvent(
                            token_id=None,
                            text_delta="",
                            finish_reason="cancelled",
                            prompt_tokens=len(handle.seq.prompt_tokens),
                            completion_tokens=len(handle.seq.generated_tokens),
                        ),
                    )

    def _process_emitted_token(
        self,
        seq: SequenceState,
        tok_id: int,
        tok_lp: float | None,
        top_lps: list[tuple[int, float]] | None,
    ) -> None:
        handle = self._handles.get(seq.request_id)
        if handle is None or seq.cancelled:
            return

        if tok_id in seq.eos_token_ids:
            tail = handle.detok.flush()
            seq.finished = True
            seq.finish_reason = "stop"
            self._emit_event(
                handle,
                TokenEvent(
                    token_id=None,
                    text_delta=tail,
                    finish_reason="stop",
                    prompt_tokens=len(seq.prompt_tokens),
                    completion_tokens=len(seq.generated_tokens),
                ),
            )
            self._finish_seq(seq)
            return

        seq.generated_tokens.append(tok_id)
        self.total_generated_tokens += 1
        delta = handle.detok.add(tok_id)
        handle.accumulated_text += delta

        # Stop-string check (holds back up to max_stop_len - 1 chars only when stop strings exist)
        hit_pos: int | None = None
        if seq.stop_strings:
            for s in seq.stop_strings:
                if s:
                    idx = handle.accumulated_text.find(s)
                    if idx != -1 and (hit_pos is None or idx < hit_pos):
                        hit_pos = idx

        if hit_pos is not None:
            safe_delta = handle.accumulated_text[handle.emitted_len : hit_pos]
            handle.emitted_len = hit_pos
            seq.finished = True
            seq.finish_reason = "stop"
            self._emit_event(
                handle,
                TokenEvent(
                    token_id=tok_id,
                    text_delta=safe_delta,
                    finish_reason="stop",
                    prompt_tokens=len(seq.prompt_tokens),
                    completion_tokens=len(seq.generated_tokens),
                    token_logprob=tok_lp,
                    top_logprobs=top_lps,
                ),
            )
            self._finish_seq(seq)
            return

        hit_limit = (len(seq.generated_tokens) >= seq.max_tokens) or (seq.kv_len >= self.scheduler.max_context)
        if hit_limit:
            tail = handle.detok.flush()
            handle.accumulated_text += tail
            safe_delta = handle.accumulated_text[handle.emitted_len :]
            handle.emitted_len = len(handle.accumulated_text)
            seq.finished = True
            seq.finish_reason = "length"
            self._emit_event(
                handle,
                TokenEvent(
                    token_id=tok_id,
                    text_delta=safe_delta,
                    finish_reason="length",
                    prompt_tokens=len(seq.prompt_tokens),
                    completion_tokens=len(seq.generated_tokens),
                    token_logprob=tok_lp,
                    top_logprobs=top_lps,
                ),
            )
            self._finish_seq(seq)
            return

        # Compute safe streamable delta (hold back only the shortest possible suffix matching a stop prefix)
        holdback = 0
        if seq.stop_strings:
            max_stop = max((len(s) for s in seq.stop_strings if s), default=0)
            if max_stop > 1:
                holdback = max_stop - 1
        emit_until = max(handle.emitted_len, len(handle.accumulated_text) - holdback)
        safe_delta = handle.accumulated_text[handle.emitted_len : emit_until]
        handle.emitted_len = emit_until

        self._emit_event(
            handle,
            TokenEvent(
                token_id=tok_id,
                text_delta=safe_delta,
                finish_reason=None,
                prompt_tokens=len(seq.prompt_tokens),
                completion_tokens=len(seq.generated_tokens),
                token_logprob=tok_lp,
                top_logprobs=top_lps,
            ),
        )

    def _finish_seq(self, seq: SequenceState) -> None:
        self._handles.pop(seq.request_id, None)
        self.scheduler.release_sequence(seq)

    def _run_loop(self) -> None:
        while not self._stop.is_set():
            self._drain_inbound()
            if not self.scheduler.has_work:
                self._wake.wait(timeout=0.05)
                self._wake.clear()
                continue

            step = self.scheduler.schedule_next()
            if step is None:
                # All sequences waiting on capacity or finished
                for seq in list(self.scheduler.running):
                    if seq.finished:
                        self._finish_seq(seq)
                time.sleep(0.001)
                continue

            try:
                for slot_id in step.reset_before:
                    self.backend.reset_slot(slot_id)
                for slot_id, snap in step.restore_before:
                    self.backend.restore_slot(slot_id, snap)

                logits = self.backend.forward_logits(step.batch)

                for seq, cp_len in step.checkpoint_after:
                    assert seq.slot_id is not None
                    snap = self.backend.snapshot_slot(seq.slot_id)
                    self.kv_manager.store_checkpoint(
                        tokens=seq.prompt_tokens,
                        block_ids=seq.block_ids,
                        token_len=cp_len,
                        cartridge_id=seq.cartridge_id,
                        snapshot=snap,
                    )

                if step.emitting_sequences:
                    params = [s.sampling for s in step.emitting_sequences]
                    recent = [
                        (s.prompt_tokens[-64:] + s.generated_tokens[-64:]) if s.sampling.repetition_penalty != 1.0 else []
                        for s in step.emitting_sequences
                    ]
                    tok_h, lp_h = self.backend.sample_step(logits, params, recent_tokens=recent)
                    next_ids, tok_lps, top_lps = self.backend.realize_tokens(tok_h, lp_h, params)
                    for i, seq in enumerate(step.emitting_sequences):
                        self._process_emitted_token(
                            seq,
                            next_ids[i],
                            None if tok_lps is None else tok_lps[i],
                            None if top_lps is None else top_lps[i],
                        )

                self.total_steps += 1
            except Exception as exc:
                for seq in list(step.sequences):
                    handle = self._handles.get(seq.request_id)
                    if handle is not None:
                        self._emit_event(handle, TokenEvent(token_id=None, text_delta="", error=f"{type(exc).__name__}: {exc}"))
                    self._finish_seq(seq)

    def metrics(self) -> dict[str, object]:
        kv = self.kv_manager.stats()
        return {
            "uptime_s": round(time.monotonic() - self._started_at, 2),
            "backend": self.backend.name,
            "model": self.bundle.name,
            "active_sequences": len(self.scheduler.running),
            "waiting_sequences": len(self.scheduler.waiting),
            "total_requests": self.total_requests,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_generated_tokens": self.total_generated_tokens,
            "total_steps": self.total_steps,
            "kv": kv,
            "memory": self.backend.memory_stats(),
            "cartridges": self.cartridges.list_names(),
        }
