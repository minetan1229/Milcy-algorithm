"""CPU / GPU (CuPy) array backend selection and numerical parity tests (ID 8-2)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from milcy.aero.backend import ComputeBackend, _try_import_cupy, resolve_backend
from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter


def test_resolve_backend_cpu_and_invalid_device() -> None:
    b_cpu = resolve_backend("cpu")
    assert b_cpu.name == "cpu"
    assert b_cpu.is_gpu is False
    assert b_cpu.xp is np

    arr = b_cpu.asarray([1.0, 2.0, 3.0], dtype=float)
    np.testing.assert_allclose(b_cpu.to_numpy(arr), np.array([1.0, 2.0, 3.0]))

    b_auto = resolve_backend("auto")
    assert b_auto.name in ("cpu", "cuda")

    with pytest.raises(ValueError, match="Unsupported device"):
        resolve_backend("tpu-invalid")


def test_compute_backend_gpu_transfer_shim() -> None:
    """Verify ComputeBackend.to_numpy routes through xp.asnumpy when is_gpu=True."""

    class _FakeCuPyModule:
        def asarray(self, obj, dtype=float):
            return ("device_array", np.asarray(obj, dtype=dtype))

        def asnumpy(self, arr):
            tag, data = arr
            assert tag == "device_array"
            return data

    fake_backend = ComputeBackend(name="cuda", xp=_FakeCuPyModule(), is_gpu=True)
    dev_arr = fake_backend.asarray([4.0, 5.0])
    host_arr = fake_backend.to_numpy(dev_arr)
    np.testing.assert_allclose(host_arr, np.array([4.0, 5.0]))


def test_cpu_vs_auto_benchmark_parity() -> None:
    """Deterministic benchmark must match across device='cpu' and device='auto'."""
    cfg = ParametricOrigamiConfig()
    cand = OrigamiAdapter().compile_candidate(cfg, candidate_id="parity_check")

    res_cpu = DeterministicFlightBenchmark(duration_s=3.0, dt=0.002, device="cpu").evaluate(cand)
    res_auto = DeterministicFlightBenchmark(duration_s=3.0, dt=0.002, device="auto").evaluate(cand)

    assert res_cpu.valid == res_auto.valid
    assert math.isclose(res_cpu.composite_score, res_auto.composite_score, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(res_cpu.low_speed.distance_m, res_auto.low_speed.distance_m, rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(res_cpu.mid_speed.distance_m, res_auto.mid_speed.distance_m, rel_tol=1e-5, abs_tol=1e-5)


@pytest.mark.skipif(_try_import_cupy() is None, reason="CUDA CuPy runtime not available in this environment")
def test_cuda_cupy_vs_cpu_exact_parity() -> None:
    """When CUDA + CuPy is installed, verify explicit CUDA vs CPU benchmark equivalence."""
    cfg = ParametricOrigamiConfig()
    cand = OrigamiAdapter().compile_candidate(cfg, candidate_id="cuda_parity_check")

    res_cpu = DeterministicFlightBenchmark(duration_s=3.0, dt=0.002, device="cpu").evaluate(cand)
    res_gpu = DeterministicFlightBenchmark(duration_s=3.0, dt=0.002, device="cuda").evaluate(cand)

    assert res_cpu.valid == res_gpu.valid
    assert math.isclose(res_cpu.composite_score, res_gpu.composite_score, rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(res_cpu.low_speed.distance_m, res_gpu.low_speed.distance_m, rel_tol=1e-4, abs_tol=1e-4)
    assert math.isclose(res_cpu.mid_speed.distance_m, res_gpu.mid_speed.distance_m, rel_tol=1e-4, abs_tol=1e-4)
