"""Array compute backend selector (NumPy on CPU, optional CuPy on CUDA GPU).

Usage:
    backend = resolve_backend("auto")   # uses CuPy if CUDA GPU is available, else NumPy
    xp = backend.xp                     # cupy or numpy module
    arr_np = backend.to_numpy(arr)      # safe host transfer
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ComputeBackend:
    """Thin abstraction over NumPy (CPU) and CuPy (CUDA GPU)."""

    name: str          # "cpu" or "cuda"
    xp: Any            # numpy or cupy module
    is_gpu: bool

    def to_numpy(self, arr: Any) -> np.ndarray:
        if self.is_gpu and hasattr(self.xp, "asnumpy"):
            return np.asarray(self.xp.asnumpy(arr))
        return np.asarray(arr)

    def asarray(self, obj: Any, dtype: Any = float) -> Any:
        return self.xp.asarray(obj, dtype=dtype)


@lru_cache(maxsize=1)
def _try_import_cupy() -> Any:
    try:
        import cupy as cp  # type: ignore[import-not-found]

        if cp.cuda.runtime.getDeviceCount() > 0:
            # Quick smoke allocation to ensure CUDA driver/runtime are operational
            _ = cp.zeros(1, dtype=cp.float64)
            return cp
    except Exception:
        return None
    return None


@lru_cache(maxsize=8)
def resolve_backend(device: str = "auto") -> ComputeBackend:
    """Resolve requested compute device ('auto', 'cpu', or 'cuda')."""
    dev = (device or "auto").strip().lower()
    if dev == "cpu":
        return ComputeBackend(name="cpu", xp=np, is_gpu=False)
    if dev in ("cuda", "gpu"):
        cp = _try_import_cupy()
        if cp is None:
            raise RuntimeError(
                "CUDA GPU requested, but CuPy with an accessible CUDA device is not available. "
                "Install cupy (e.g. `pip install -e '.[gpu]'`) or use --device cpu."
            )
        return ComputeBackend(name="cuda", xp=cp, is_gpu=True)
    if dev == "auto":
        cp = _try_import_cupy()
        if cp is not None:
            return ComputeBackend(name="cuda", xp=cp, is_gpu=True)
        return ComputeBackend(name="cpu", xp=np, is_gpu=False)
    raise ValueError(f"Unsupported device '{device}'. Expected 'auto', 'cpu', or 'cuda'.")
