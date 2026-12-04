"""Regression tests for ISS-304a: vectorized 6-DoF NaN/+inf int64 cast guard and CI feat/* trigger."""

from __future__ import annotations

import math
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.flight_6dof import LightweightFlight6DoF, _compute_n_sub_vectorized
from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter


def _scalar_n_sub(l_dt: float) -> int:
    return (
        1
        if l_dt <= 1.5
        else (128 if l_dt >= 192.0 else (2 if math.isnan(l_dt) else max(2, min(128, math.ceil(l_dt / 1.5)))))
    )


def test_vectorized_n_sub_matches_scalar_for_finite_nan_and_inf_without_cast_warning() -> None:
    """_compute_n_sub_vectorized must map NaN->2, +inf->128, match scalar exactly, and emit zero cast warnings."""
    samples = [0.0, 1.5, 1.51, 3.0, 15.0, 191.9, 192.0, 500.0, float("inf"), float("nan"), float("-inf")]
    lam_dt = np.asarray(samples, dtype=np.float64)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        vec_out = _compute_n_sub_vectorized(np, lam_dt)

    cast_warnings = [w for w in caught if "cast" in str(w.message).lower()]
    assert not cast_warnings, f"Unexpected cast warnings: {[str(w.message) for w in cast_warnings]}"

    expected = [_scalar_n_sub(v) for v in samples]
    assert vec_out.dtype == np.int64
    assert vec_out.tolist() == expected
    assert vec_out[samples.index(float("inf"))] == 128
    assert vec_out[8] == 128
    assert vec_out[9] == 2


def test_vectorized_simulate_batch_nan_and_inf_polar_emits_no_cast_warning_and_matches_scalar() -> None:
    """End-to-end vectorized batch with NaN/+inf cm_alpha emits no cast warning and matches CPU scalar statuses."""
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=3, taper_ratio=0.62, nose_length_ratio=0.28, nose_ballast_g=1.2),
        wing=ParametricWingSpec(wingspan_ratio=0.76, dihedral_deg=6.5, elevon_left_deg=1.2, elevon_right_deg=1.2),
    )
    cand = OrigamiAdapter().compile_candidate(cfg, candidate_id="iss304a-nan")
    assert cand.geometry is not None
    polar = DeterministicFlightBenchmark(duration_s=0.1, device="cpu").build_polar(cand, speed_mps=8.0)

    pol_nan = replace(polar, cm_alpha=float("nan"))
    pol_inf = replace(polar, cm_alpha=float("inf"))
    polars = [pol_nan, pol_inf, polar]
    masses = [cand.geometry.mass_kg] * 3

    sim_vec = LightweightFlight6DoF(device="cpu")
    sim_vec._SCALAR_FASTPATH_MAX_BATCH = 0
    sim_scl = LightweightFlight6DoF(device="cpu")
    sim_scl._SCALAR_FASTPATH_MAX_BATCH = 64

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_vec = sim_vec.simulate_batch(
            polars=polars,
            masses_kg=masses,
            launch_speeds_mps=[8.0, 8.0, 8.0],
            duration_s=0.1,
            dt=0.002,
        )

    cast_warnings = [w for w in caught if "invalid value encountered in cast" in str(w.message)]
    assert not cast_warnings, f"NaN/inf cast warning leaked: {[str(w.message) for w in cast_warnings]}"

    res_scl = sim_scl.simulate_batch(
        polars=polars,
        masses_kg=masses,
        launch_speeds_mps=[8.0, 8.0, 8.0],
        duration_s=0.1,
        dt=0.002,
    )

    assert [r.status for r in res_vec] == [r.status for r in res_scl] == ["diverged", "diverged", "timeout"]
    assert math.isclose(res_vec[2].distance_m, res_scl[2].distance_m, rel_tol=0.0, abs_tol=1.0e-12)
    assert math.isclose(res_vec[2].flight_time_s, res_scl[2].flight_time_s, rel_tol=0.0, abs_tol=1.0e-12)


def test_ci_workflow_triggers_on_feat_branches() -> None:
    """CI push.branches must include feat/* to align with .agents/policy.yaml allowed_prefixes."""
    ci_text = (Path(__file__).resolve().parents[1] / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    for pattern in ('"main"', '"mission/*"', '"fix/*"', '"feat/*"', '"refactor/*"'):
        assert pattern in ci_text, f"Missing {pattern} in .github/workflows/ci.yml push.branches"
