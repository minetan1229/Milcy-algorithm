"""On-demand C99 ctypes accelerator loader for 6-DoF RK4 trajectory integration (ISS-704).

Compiles ``milcy/aero/_flight_6dof_c99.c`` into an executable user-cache directory
(``$HOME/.cache/milcy/`` with ``tempfile`` fallback) keyed by the source SHA-256 hash.
Silently returns ``None`` if disabled via ``MILCY_DISABLE_NATIVE_6DOF=1``, if ``gcc``
is unavailable, or if compilation/loading fails, allowing seamless pure-Python fallback.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

_C_SOURCE_PATH = Path(__file__).resolve().parent / "_flight_6dof_c99.c"
_CACHED_LIB: Optional[ctypes.CDLL] = None
_CACHED_SO_PATH: Optional[Path] = None
_LOAD_ATTEMPTED: bool = False


class TrajectoryParams(ctypes.Structure):
    """C99 ABI-matched per-trajectory parameter struct."""

    _fields_ = [
        ("rho", ctypes.c_double),
        ("g", ctypes.c_double),
        ("dt", ctypes.c_double),
        ("steps", ctypes.c_int),
        ("enable_ground_effect", ctypes.c_int),
        ("has_noise", ctypes.c_int),
        ("inv_m", ctypes.c_double),
        ("s_ref", ctypes.c_double),
        ("c_ref", ctypes.c_double),
        ("b_ref", ctypes.c_double),
        ("half_rho_s", ctypes.c_double),
        ("half_b", ctypes.c_double),
        ("half_c", ctypes.c_double),
        ("b_ge_safe", ctypes.c_double),
        ("cl0", ctypes.c_double),
        ("cl_a", ctypes.c_double),
        ("cd0", ctypes.c_double),
        ("ind_k", ctypes.c_double),
        ("cm0", ctypes.c_double),
        ("cm_a", ctypes.c_double),
        ("cl_mx", ctypes.c_double),
        ("cl_mx_nan", ctypes.c_int),
        ("a_st", ctypes.c_double),
        ("inv_st", ctypes.c_double),
        ("pkv", ctypes.c_double),
        ("ref_v", ctypes.c_double),
        ("cd0_e", ctypes.c_double),
        ("cl_p", ctypes.c_double),
        ("cm_q", ctypes.c_double),
        ("cm_ad", ctypes.c_double),
        ("cn_r", ctypes.c_double),
        ("cl_b", ctypes.c_double),
        ("cn_b", ctypes.c_double),
        ("cy_b", ctypes.c_double),
        ("cl_r0", ctypes.c_double),
        ("cn_y0", ctypes.c_double),
        ("x_ac_v", ctypes.c_double),
        ("sm_p", ctypes.c_double),
        ("sm_norm_i", ctypes.c_double),
        ("cl_p_amp", ctypes.c_double),
        ("p_num", ctypes.c_double),
        ("lam_rate_dt", ctypes.c_double),
        ("im00", ctypes.c_double),
        ("im01", ctypes.c_double),
        ("im02", ctypes.c_double),
        ("im10", ctypes.c_double),
        ("im11", ctypes.c_double),
        ("im12", ctypes.c_double),
        ("im20", ctypes.c_double),
        ("im21", ctypes.c_double),
        ("im22", ctypes.c_double),
        ("ii00", ctypes.c_double),
        ("ii01", ctypes.c_double),
        ("ii02", ctypes.c_double),
        ("ii10", ctypes.c_double),
        ("ii11", ctypes.c_double),
        ("ii12", ctypes.c_double),
        ("ii20", ctypes.c_double),
        ("ii21", ctypes.c_double),
        ("ii22", ctypes.c_double),
        ("px", ctypes.c_double),
        ("py", ctypes.c_double),
        ("pz", ctypes.c_double),
        ("vwx", ctypes.c_double),
        ("vwy", ctypes.c_double),
        ("vwz", ctypes.c_double),
        ("qw", ctypes.c_double),
        ("qx", ctypes.c_double),
        ("qy", ctypes.c_double),
        ("qz", ctypes.c_double),
        ("max_roll_init", ctypes.c_double),
        ("bwx", ctypes.c_double),
        ("bwy", ctypes.c_double),
        ("bwz", ctypes.c_double),
        ("g_amp", ctypes.c_double),
        ("gx", ctypes.c_double),
        ("gy", ctypes.c_double),
        ("gz", ctypes.c_double),
        ("gs1_y", ctypes.c_double),
        ("gs1_z", ctypes.c_double),
        ("gs2_y", ctypes.c_double),
        ("gs2_z", ctypes.c_double),
        ("rg_s", ctypes.c_double),
        ("noise_ptr", ctypes.POINTER(ctypes.c_double)),
    ]


class TrajectoryResult(ctypes.Structure):
    """C99 ABI-matched per-trajectory summary struct."""

    _fields_ = [
        ("flight_time_s", ctypes.c_double),
        ("distance_m", ctypes.c_double),
        ("max_altitude_m", ctypes.c_double),
        ("max_ld_ratio", ctypes.c_double),
        ("steady_glide_fraction", ctypes.c_double),
        ("stability", ctypes.c_double),
        ("max_abs_roll_deg", ctypes.c_double),
        ("ground_skim_fraction", ctypes.c_double),
        ("landing_vy_mps", ctypes.c_double),
        ("landed", ctypes.c_int),
        ("crashed", ctypes.c_int),
        ("diverged", ctypes.c_int),
    ]


def _is_env_disabled() -> bool:
    return os.environ.get("MILCY_DISABLE_NATIVE_6DOF", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _candidate_cache_dirs() -> list[Path]:
    dirs: list[Path] = []
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg:
        dirs.append(Path(xdg) / "milcy")
    home = os.environ.get("HOME", "").strip()
    if home:
        dirs.append(Path(home) / ".cache" / "milcy")
    dirs.append(Path(tempfile.gettempdir()) / "milcy_cache")
    return dirs


def _compile_and_load(c_src: Path, so_name: str) -> Optional[ctypes.CDLL]:
    for cache_dir in _candidate_cache_dirs():
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            so_path = cache_dir / so_name
            if not so_path.is_file():
                tmp_so = cache_dir / f".{so_name}.{os.getpid()}.tmp.so"
                cmd = [
                    "gcc",
                    "-O3",
                    "-fno-fast-math",
                    "-ffp-contract=off",
                    "-shared",
                    "-fPIC",
                    "-std=c99",
                    str(c_src),
                    "-o",
                    str(tmp_so),
                    "-lm",
                ]
                proc = subprocess.run(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=30,
                    check=False,
                )
                if proc.returncode != 0 or not tmp_so.is_file():
                    if tmp_so.exists():
                        tmp_so.unlink(missing_ok=True)
                    continue
                os.replace(tmp_so, so_path)
            lib = ctypes.CDLL(str(so_path))
            fn = lib.simulate_trajectories_c99
            fn.argtypes = [
                ctypes.c_int,
                ctypes.POINTER(TrajectoryParams),
                ctypes.POINTER(TrajectoryResult),
            ]
            fn.restype = None
            global _CACHED_SO_PATH
            _CACHED_SO_PATH = so_path
            return lib
        except (OSError, subprocess.SubprocessError, AttributeError):
            continue
    return None


def load_native_6dof_lib() -> Optional[ctypes.CDLL]:
    """Return compiled C99 6-DoF library or ``None`` if disabled/unavailable."""
    if _is_env_disabled():
        return None
    global _CACHED_LIB, _LOAD_ATTEMPTED
    if _LOAD_ATTEMPTED:
        return _CACHED_LIB
    _LOAD_ATTEMPTED = True
    if not _C_SOURCE_PATH.is_file():
        return None
    try:
        src_hash = hashlib.sha256(_C_SOURCE_PATH.read_bytes()).hexdigest()[:16]
    except OSError:
        return None
    so_name = f"libflight_6dof_c99_{src_hash}.so"
    _CACHED_LIB = _compile_and_load(_C_SOURCE_PATH, so_name)
    return _CACHED_LIB


def is_native_6dof_available() -> bool:
    """Return True iff the C99 6-DoF accelerator is active and loaded."""
    return load_native_6dof_lib() is not None


def reset_native_6dof_cache() -> None:
    """Reset process-level loader cache (intended for unit tests)."""
    global _CACHED_LIB, _CACHED_SO_PATH, _LOAD_ATTEMPTED
    _CACHED_LIB = None
    _CACHED_SO_PATH = None
    _LOAD_ATTEMPTED = False
