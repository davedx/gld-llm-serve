"""Hardware backend registry (`mlx`, future `cuda`)."""
from __future__ import annotations

import platform

from gld_serve.backends.base import InferenceBackend


def create_backend(name: str = "auto", **kwargs) -> InferenceBackend:
    if name == "auto":
        name = "mlx" if platform.system() == "Darwin" else "cuda"
    if name in ("mlx", "mlx_metal"):
        from gld_serve.backends.mlx_metal import MLXMetalBackend
        return MLXMetalBackend(**kwargs)
    if name == "cuda":
        from gld_serve.backends.cuda import CUDABackend
        return CUDABackend(**kwargs)
    raise ValueError(f"Unknown backend {name!r}; expected 'auto', 'mlx', or 'cuda'")
