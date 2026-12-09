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


# =============================================================================
# T-02: benchmark.py & interfaces.py fail-closed guards
# =============================================================================


@pytest.mark.parametrize("bad_dt", [0.0, -0.001, float("nan"), float("inf"), float("-inf"), True, False])
def test_t02_benchmark_rejects_invalid_dt(bad_dt: float) -> None:
    from milcy.aero.benchmark import DeterministicFlightBenchmark

    with pytest.raises(ValueError):
        DeterministicFlightBenchmark(duration_s=6.0, dt=bad_dt)


@pytest.mark.parametrize("bad_dur", [0.0, -2.0, float("nan"), float("inf"), False])
def test_t02_benchmark_rejects_invalid_duration(bad_dur: float) -> None:
    from milcy.aero.benchmark import DeterministicFlightBenchmark

    with pytest.raises(ValueError):
        DeterministicFlightBenchmark(duration_s=bad_dur, dt=0.002)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"cl_alpha": float("nan")},
        {"cl_alpha": float("inf")},
        {"cl_alpha": float("-inf")},
        {"cn_beta": float("nan")},
        {"cn_beta": float("inf")},
        {"cl_beta": float("nan")},
        {"cl_beta": float("-inf")},
    ],
)
def test_t02_static_pitch_stability_factor_nonfinite_fail_closed(kwargs: dict) -> None:
    from milcy.aero.benchmark import static_pitch_stability_factor

    assert static_pitch_stability_factor(-0.05, **kwargs) == 0.0
    assert static_pitch_stability_factor(-0.05) == 1.0


def test_t02_evaluation_metric_contradictory_landed_and_negative_bounce() -> None:
    from milcy.interfaces import EvaluationMetric

    base = dict(
        speed_mps=8.0,
        flight_time_s=2.0,
        max_ld_ratio=8.0,
        steady_glide_fraction=0.9,
        stability=0.9,
        distance_m=12.0,
        max_altitude_m=1.6,
        landed=True,
        crashed=False,
        diverged=False,
        status="landed",
        bounce_count=0,
    )
    assert EvaluationMetric(**base).deterministic_score > 0.0
    assert EvaluationMetric(**{**base, "landed": False}).deterministic_score == 0.0
    assert EvaluationMetric(**{**base, "bounce_count": -1}).deterministic_score == 0.0


@pytest.mark.parametrize(
    "override,expected_valid",
    [
        ({"max_altitude_m": 12.0}, False),
        ({"distance_m": 200.0}, False),
        ({"distance_m": 40.0, "flight_time_s": 2.0}, False),
        ({"flight_time_s": 0.1, "distance_m": 0.4, "max_altitude_m": 1.5, "max_ld_ratio": 1.0}, True),
    ],
)
def test_t02_calm_air_energy_bound_anti_cheat(override: dict, expected_valid: bool) -> None:
    from milcy.aero.benchmark import DeterministicFlightBenchmark
    from milcy.aero.flight_6dof import FlightSummary
    from milcy.interfaces import ParametricOrigamiConfig
    from milcy.origami.adapter import OrigamiAdapter

    class _StubSim:
        def simulate_batch(self, polars, **kwargs):
            out = []
            for _ in polars:
                vals = dict(
                    flight_time_s=1.5,
                    distance_m=9.0,
                    max_altitude_m=1.6,
                    max_ld_ratio=7.0,
                    steady_glide_fraction=0.8,
                    stability=0.85,
                    landed=True,
                    crashed=False,
                    diverged=False,
                    status="landed",
                    max_abs_roll_deg=5.0,
                    ground_skim_fraction=0.0,
                )
                vals.update(override)
                out.append(FlightSummary(**vals))
            return out

    cand = OrigamiAdapter().compile_candidate(ParametricOrigamiConfig(), candidate_id="t02_energy")
    bench = DeterministicFlightBenchmark(duration_s=6.0, dt=0.002, flight_sim=_StubSim(), perturbation_weight=0.0)
    res = bench.evaluate(cand)
    assert res.valid is expected_valid
    if not expected_valid:
        assert res.composite_score == 0.0


# =============================================================================
# T-03: vlm.py positive integer lattice count guards (n_span, n_chord)
# =============================================================================


@pytest.mark.parametrize(
    "n_span,n_chord",
    [
        (0, 4),
        (-1, 4),
        (4, 0),
        (4, -2),
        (True, 4),
        (4, False),
        (2.5, 4),
        (4, 1.5),
    ],
)
def test_t03_vlm_rejects_invalid_lattice_counts(n_span, n_chord) -> None:
    from milcy.aero.vlm import VLMSolver, extract_vlm_panels_from_faces

    with pytest.raises(ValueError):
        extract_vlm_panels_from_faces([], n_span=n_span, n_chord=n_chord)

    solver = VLMSolver(device="cpu")
    with pytest.raises(ValueError):
        solver.evaluate_mesh(
            faces=[],
            cg_m=(0.0, 0.0, 0.0),
            ref_area_m2=0.02,
            ref_chord_m=0.1,
            ref_span_m=0.2,
            n_span=n_span,
            n_chord=n_chord,
        )
    with pytest.raises(ValueError):
        solver.evaluate_mesh_multi_speed(
            faces=[],
            cg_m=(0.0, 0.0, 0.0),
            ref_area_m2=0.02,
            ref_chord_m=0.1,
            ref_span_m=0.2,
            speeds=(6.0, 10.0),
            n_span=n_span,
            n_chord=n_chord,
        )
