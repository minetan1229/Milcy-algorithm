"""Regression tests for Cluster 01 (T-01, T-02, T-03): Physics & Benchmark Safety."""

from __future__ import annotations

import numpy as np
import pytest

from milcy.aero.flight_6dof import LightweightFlight6DoF, _safe_symmetric_inertia_inv
from milcy.aero.vlm import VLMPolar


def _sample_polar() -> VLMPolar:
    return VLMPolar(
        cl0=0.05,
        cl_alpha=2.8,
        cm0=0.015,
        cm_alpha=-0.25,
        cd0=0.03,
        induced_k=0.35,
        cl_max=1.1,
        stall_alpha_deg=18.0,
        panel_count=32,
        ref_area_m2=0.03,
        ref_chord_m=0.22,
        ref_span_m=0.18,
        static_margin_norm=0.3,
        dihedral_deg=5.0,
        cn_beta=-0.08,
        cy_beta=-0.25,
        cl_beta=-0.07,
        polhamus_kv=0.8,
    )


# ---------------------------------------------------------------------------
# T-01: flight_6dof.py rho/gravity, positive-definite inertia, batch lengths
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_rho", [0.0, -1.225, float("nan"), float("inf"), float("-inf"), True, False])
def test_t01_flight6dof_rejects_invalid_rho(bad_rho: object) -> None:
    with pytest.raises(ValueError, match="rho"):
        LightweightFlight6DoF(rho=bad_rho, device="cpu")  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_g", [0.0, -9.80665, float("nan"), float("inf"), float("-inf"), True, False])
def test_t01_flight6dof_rejects_invalid_gravity(bad_g: object) -> None:
    with pytest.raises(ValueError, match="gravity"):
        LightweightFlight6DoF(gravity=bad_g, device="cpu")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "args",
    [
        (-1.0e-5, 1.0e-5, 1.0e-5, 0.0, 0.0, 0.0),
        (0.0, 1.0e-5, 1.0e-5, 0.0, 0.0, 0.0),
        (1.0e-5, 1.0e-5, 1.0e-5, float("nan"), 0.0, 0.0),
        (1.0e-5, 1.0e-5, 1.0e-5, 1.0e-5, 0.0, 0.0),  # ixx*iyy - ixy^2 == 0
        (1.0e-5, 1.0e-5, 1.0e-5, 2.0e-5, 0.0, 0.0),  # ixx*iyy - ixy^2 < 0
        (1.0e-5, 1.0e-5, 1.0e-5, 0.7e-5, 0.7e-5, -0.7e-5),  # det < 0
    ],
)
def test_t01_safe_symmetric_inertia_inv_fail_closed(args: tuple[float, ...]) -> None:
    with pytest.raises(ValueError):
        _safe_symmetric_inertia_inv(*args)


def test_t01_safe_symmetric_inertia_inv_valid_pd() -> None:
    mat, inv = _safe_symmetric_inertia_inv(1.0e-5, 2.0e-5, 3.0e-5, 1.0e-6, -2.0e-6, 5.0e-7)
    assert np.allclose(mat @ inv, np.eye(3), atol=1.0e-12)
    assert float(np.min(np.linalg.eigvalsh(mat))) > 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"masses_kg": [0.005]},
        {"launch_speeds_mps": [8.0]},
        {"launch_pitches_deg": [0.0]},
        {"launch_rolls_deg": [0.0, 0.0, 0.0]},
        {"launch_yaws_deg": [0.0]},
        {"launch_altitudes_m": [1.5]},
        {"winds_mps": [(0.0, 0.0, 0.0)]},
        {"gust_intensities": [0.0]},
        {"seeds": [42]},
        {"inertias_kg_m2": [(1.0e-5, 2.0e-5, 2.0e-5)]},
        {"inertia_products_kg_m2": [(0.0, 0.0, 0.0)]},
    ],
)
def test_t01_simulate_batch_validates_sequence_lengths(kwargs: dict[str, object]) -> None:
    sim = LightweightFlight6DoF(device="cpu")
    p = _sample_polar()
    call_kwargs: dict[str, object] = {
        "polars": [p, p],
        "masses_kg": [0.005, 0.005],
        "launch_speeds_mps": [8.0, 8.0],
        "duration_s": 0.1,
    }
    call_kwargs.update(kwargs)
    with pytest.raises(ValueError, match="length"):
        sim.simulate_batch(**call_kwargs)  # type: ignore[arg-type]
