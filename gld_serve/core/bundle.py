"""Versioned GLD Bundle (`gld_format_version: 1`) loader and strict schema validator."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SUPPORTED_FORMAT_VERSIONS = (1,)


@dataclass(frozen=True)
class ModelSpec:
    vocab_size: int
    n_layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    ffn: int
    rope_theta: float
    rope_frac: float
    rope_traditional: bool
    nope_every: int
    norm_eps: float
    attn_gate: str | None
    value_residual: bool
    canon_kernel: int
    tie_embeddings: bool
    max_context: int

    @property
    def q_dim(self) -> int:
        return self.n_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def g_dim(self) -> int:
        if self.attn_gate == "elementwise":
            return self.q_dim
        if self.attn_gate == "headwise":
            return self.n_heads
        return 0

    @property
    def rope_dims(self) -> int:
        return int(self.head_dim * self.rope_frac)

    def layer_uses_rope(self, layer_idx: int) -> bool:
        return not (self.nope_every > 0 and (layer_idx + 1) % self.nope_every == 0)

    def kv_bytes_per_token(self, bytes_per_elem: int = 2) -> int:
        return self.n_layers * 2 * self.n_kv_heads * self.head_dim * bytes_per_elem

    def canon_bytes_per_slot(self, bytes_per_elem: int = 2) -> int:
        if self.canon_kernel <= 1:
            return 0
        return self.n_layers * 2 * (self.canon_kernel - 1) * self.d_model * bytes_per_elem


@dataclass(frozen=True)
class EngramSpec:
    enabled: bool
    after_layer: int = 1
    n_slots: int = 0
    d_mem: int = 0
    orders: tuple[int, ...] = ()
    use_canonical: bool = False
    n_heads: int = 0
    seeds: tuple[tuple[int, int], ...] = ()
    hash_const_a: int = 0x9E3779B9
    hash_const_b: int = 0x85EBCA6B
    table_path: Path | None = None
    canon_map_path: Path | None = None

    @property
    def max_lag(self) -> int:
        return max(0, max(self.orders) - 1) if self.orders else 0


@dataclass(frozen=True)
class TokenizerSpec:
    path: Path
    bos_token_id: int
    eos_token_ids: tuple[int, ...]
    pad_token_id: int
    im_start_id: int | None
    im_end_id: int | None
    chat_format: str


@dataclass(frozen=True)
class GLDBundle:
    root: Path
    format_version: int
    name: str
    dtype: str
    weight_packing: str
    source_step: int | None
    model: ModelSpec
    engram: EngramSpec
    tokenizer: TokenizerSpec
    weights_path: Path
    canon_map: np.ndarray | None


def load_bundle(bundle_dir: str | Path) -> GLDBundle:
    """Load and validate a self-contained GLD serving bundle directory."""
    root = Path(bundle_dir).resolve()
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Bundle manifest not found: {manifest_path}")

    raw = json.loads(manifest_path.read_text())
    ver = int(raw.get("gld_format_version", -1))
    if ver not in SUPPORTED_FORMAT_VERSIONS:
        raise ValueError(f"Unsupported gld_format_version={ver}; supported={SUPPORTED_FORMAT_VERSIONS}")

    packing = raw.get("weight_packing")
    if packing != "qkvg_gateup_v1":
        raise ValueError(f"Unsupported weight_packing={packing!r}")

    m = raw["model"]
    n_heads = int(m["n_heads"])
    n_kv_heads = int(m["n_kv_heads"])
    d_model = int(m["d_model"])
    head_dim = int(m["head_dim"])
    if n_heads % n_kv_heads != 0:
        raise ValueError(f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})")
    if n_heads * head_dim != d_model:
        raise ValueError(f"n_heads * head_dim ({n_heads * head_dim}) != d_model ({d_model})")

    attn_gate = m.get("attn_gate")
    if attn_gate not in (None, "elementwise", "headwise"):
        raise ValueError(f"Unsupported attn_gate={attn_gate!r}")

    model_spec = ModelSpec(
        vocab_size=int(m["vocab_size"]),
        n_layers=int(m["n_layers"]),
        d_model=d_model,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        ffn=int(m["ffn"]),
        rope_theta=float(m["rope_theta"]),
        rope_frac=float(m.get("rope_frac", 1.0)),
        rope_traditional=bool(m.get("rope_traditional", False)),
        nope_every=int(m.get("nope_every", 0)),
        norm_eps=float(m.get("norm_eps", 1e-6)),
        attn_gate=attn_gate,
        value_residual=bool(m.get("value_residual", False)),
        canon_kernel=int(m.get("canon_kernel", 0)),
        tie_embeddings=bool(m.get("tie_embeddings", True)),
        max_context=int(m.get("max_context", 2048)),
    )

    e = raw.get("engram") or {"enabled": False}
    canon_map: np.ndarray | None = None
    if e.get("enabled", False):
        n_slots = int(e["n_slots"])
        if n_slots <= 0 or (n_slots & (n_slots - 1)) != 0:
            raise ValueError(f"Engram n_slots must be a power of 2, got {n_slots}")
        table_path = root / e["table_file"]
        if not table_path.exists():
            raise FileNotFoundError(f"Engram table file not found: {table_path}")
        use_canon = bool(e.get("use_canonical", False))
        cmap_path: Path | None = None
        if use_canon:
            cmap_path = root / e["canon_map_file"]
            if not cmap_path.exists():
                raise FileNotFoundError(f"Engram canon_map file not found: {cmap_path}")
            canon_map = np.fromfile(cmap_path, dtype="<i4")
            if canon_map.shape != (model_spec.vocab_size,):
                raise ValueError(f"canon_map shape {canon_map.shape} != ({model_spec.vocab_size},)")
        engram_spec = EngramSpec(
            enabled=True,
            after_layer=int(e["after_layer"]),
            n_slots=n_slots,
            d_mem=int(e["d_mem"]),
            orders=tuple(int(o) for o in e["orders"]),
            use_canonical=use_canon,
            n_heads=int(e["n_heads"]),
            seeds=tuple((int(s[0]), int(s[1])) for s in e["seeds"]),
            hash_const_a=int(e.get("hash_const_a", 0x9E3779B9)),
            hash_const_b=int(e.get("hash_const_b", 0x85EBCA6B)),
            table_path=table_path,
            canon_map_path=cmap_path,
        )
    else:
        engram_spec = EngramSpec(enabled=False)

    t = raw["tokenizer"]
    tok_path = root / t["file"]
    if not tok_path.exists():
        raise FileNotFoundError(f"Tokenizer file not found: {tok_path}")
    tok_spec = TokenizerSpec(
        path=tok_path,
        bos_token_id=int(t["bos_token_id"]),
        eos_token_ids=tuple(int(x) for x in t["eos_token_ids"]),
        pad_token_id=int(t.get("pad_token_id", 1)),
        im_start_id=None if t.get("im_start_id") is None else int(t["im_start_id"]),
        im_end_id=None if t.get("im_end_id") is None else int(t["im_end_id"]),
        chat_format=str(t.get("chat_format", "chatml_v1")),
    )

    weights_path = root / raw["files"]["weights"]
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights file not found: {weights_path}")

    return GLDBundle(
        root=root,
        format_version=ver,
        name=str(raw.get("name", root.name)),
        dtype=str(raw["dtype"]),
        weight_packing=packing,
        source_step=raw.get("source_step"),
        model=model_spec,
        engram=engram_spec,
        tokenizer=tok_spec,
        weights_path=weights_path,
        canon_map=canon_map,
    )
