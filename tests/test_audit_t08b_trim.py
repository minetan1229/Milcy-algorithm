"""Audit T-08b regression tests: Nelder-Mead Tier-0 clamped coords (S-07) and analytical trim guards (F-09b)."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter
from milcy.trim.nelder_mead import NelderMeadTrimOptimizer, estimate_analytical_trim_elevon_deg


def test_t08b_f09b_analytical_trim_rejects_nan_and_non_positive_inputs() -> None:
    """F-09b: estimate_analytical_trim_elevon_deg must reject NaN/Inf/non-positive mass/speed/rho/gravity."""
    polar = SimpleNamespace(ref_area_m2=0.02, cl_alpha=2.5, cl0=0.05, cl_max=0.9, cm0=0.01, cm_alpha=-0.2)
    for bad_m in [math.nan, math.inf, 0.0, -0.005, True]:
        with pytest.raises(ValueError):
            estimate_analytical_trim_elevon_deg(polar, mass_kg=bad_m)  # type: ignore[arg-type]
    for bad_v in [math.nan, 0.0, -5.0]:
        with pytest.raises(ValueError):
            estimate_analytical_trim_elevon_deg(polar, mass_kg=0.005, speed_mps=bad_v)
    with pytest.raises(ValueError):
        estimate_analytical_trim_elevon_deg(polar, mass_kg=0.005, current_elevon_deg=math.nan)
    with pytest.raises(ValueError):
        estimate_analytical_trim_elevon_deg(polar, mass_kg=0.005, elevon_bounds=(5.0, -5.0))

    val = estimate_analytical_trim_elevon_deg(polar, mass_kg=0.005, speed_mps=8.0)
    assert math.isfinite(val) and -4.0 <= val <= 8.0


def test_t08b_s07_nelder_mead_returns_clamped_coords_on_tier0_failure() -> None:
    """S-07: _evaluate_point must return clamped box coordinates when Tier-0 fails on an out-of-bounds trial."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="t08b_base")
    opt = NelderMeadTrimOptimizer(
        adapter=adapter,
        benchmark=DeterministicFlightBenchmark(duration_s=0.5, dt=0.005, device="cpu"),
        elevon_bounds=(-4.0, 8.0),
        dihedral_bounds=(0.0, 8.0),
    )
    with patch("milcy.trim.nelder_mead.validate_tier0", return_value=(False, ["forced_fail"])):
        cost, pt, _ = opt._evaluate_point(999.0, -50.0, cand)
    assert cost >= 1.0
    assert pt == (8.0, 0.0)
