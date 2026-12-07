"""On-demand C99 ctypes loader for exact 6-DoF RK4 batch integration with Pure-Python fallback."""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np

_SRC_PATH = Path(__file__).with_name("_rk4_kernel.c")
_CACHED_LIB: Optional[ctypes.CDLL] = None
_LOAD_ATTEMPTED: bool = False


def is_native_disabled() -> bool:
    """Return True when MILCY_DISABLE_NATIVE_6DOF explicitly disables the C99 kernel."""
    val = os.environ.get("MILCY_DISABLE_NATIVE_6DOF", "").strip().lower()
    return val in ("1", "true", "yes", "on")


def _compile_and_load_c99() -> Optional[ctypes.CDLL]:
    if not _SRC_PATH.exists():
        return None
    cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
    if not cc:
        return None

    src_bytes = _SRC_PATH.read_bytes()
    src_hash = hashlib.sha256(src_bytes).hexdigest()[:16]
    cache_dir = Path.home() / ".cache" / "milcy" / "rk4"
    so_path = cache_dir / f"_rk4_kernel_{src_hash}.so"

    if not so_path.exists():
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp_so = cache_dir / f".tmp_{os.getpid()}_{src_hash}.so"
            cmd = [
                cc,
                "-O3",
                "-fno-fast-math",
                "-ffp-contract=off",
                "-std=c99",
                "-shared",
                "-fPIC",
                str(_SRC_PATH),
                "-lm",
                "-o",
                str(tmp_so),
            ]
            proc = subprocess.run(cmd, capture_output=True, check=False)
            if proc.returncode != 0 or not tmp_so.exists():
                tmp_so.unlink(missing_ok=True)
                return None
            os.replace(tmp_so, so_path)
        except OSError:
            return None

    try:
        lib = ctypes.CDLL(str(so_path))
        fn = lib.simulate_batch_c99
        f64_ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        fn.argtypes = [
            ctypes.c_int,   # B
            ctypes.c_int,   # steps
            ctypes.c_double,  # dt
            ctypes.c_double,  # rho
            ctypes.c_double,  # g
            f64_ptr,        # params (B, 48)
            f64_ptr,        # y0 (B, 13)
            f64_ptr,        # I_mat (B, 9)
            f64_ptr,        # I_inv (B, 9)
            f64_ptr,        # winds (B, 3)
            f64_ptr,        # noise (steps, B, 4) or dummy (1,)
            f64_ptr,        # out (B, 11)
        ]
        fn.restype = None
        return lib
    except (OSError, AttributeError):
        return None


def get_c99_rk4_kernel() -> Optional[ctypes.CDLL]:
    """Return loaded C99 CDLL if enabled and available, else None."""
    global _CACHED_LIB, _LOAD_ATTEMPTED
    if is_native_disabled():
        return None
    if not _LOAD_ATTEMPTED:
        _CACHED_LIB = _compile_and_load_c99()
        _LOAD_ATTEMPTED = True
    return _CACHED_LIB
