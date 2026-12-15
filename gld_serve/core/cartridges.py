"""Hot-swappable Engram memory cartridge & copy-on-write sparse delta registry.

Supports the frozen-ABI model described in gld-llm: one dense reasoning backbone stays hot
in device memory while domain/tenant Engram tables or sparse row-level delta patches can be
mounted per request without duplicating backbone weights.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class CartridgeEntry:
    name: str
    table_path: Path | None = None
    delta_rows: dict[int, np.ndarray] = field(default_factory=dict)  # flat_row_idx -> [d_mem]


class CartridgeRegistry:
    def __init__(self, base_table_path: Path | None = None):
        self._entries: dict[str, CartridgeEntry] = {
            "base": CartridgeEntry(name="base", table_path=base_table_path),
        }

    def register_table(self, name: str, table_path: str | Path) -> None:
        if name == "base":
            raise ValueError("Cannot overwrite the 'base' cartridge")
        p = Path(table_path).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Cartridge table not found: {p}")
        self._entries[name] = CartridgeEntry(name=name, table_path=p)

    def register_delta(self, name: str, delta_rows: dict[int, np.ndarray]) -> None:
        """Mount a lightweight copy-on-write sparse row patch over 'base'."""
        if name == "base":
            raise ValueError("Cannot overwrite the 'base' cartridge")
        self._entries[name] = CartridgeEntry(
            name=name,
            table_path=None,
            delta_rows={int(k): np.asarray(v, dtype=np.float32) for k, v in delta_rows.items()},
        )

    def has(self, name: str) -> bool:
        return name in self._entries

    def get(self, name: str) -> CartridgeEntry:
        if name not in self._entries:
            raise KeyError(f"Unknown Engram cartridge {name!r}; mounted={sorted(self._entries)}")
        return self._entries[name]

    def list_names(self) -> list[str]:
        return sorted(self._entries)
