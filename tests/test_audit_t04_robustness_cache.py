"""Audit T-04 regression tests: Stage 4 Tier-0 gate (S-01) and Stage 2.5 -> Stage 4 VLM cache sharing (VN-06)."""

from __future__ import annotations

import time
from unittest.mock import patch

import pytest

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.eval.robustness import RobustnessEvaluator
from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter, validate_tier0


def test_t04_robustness_enforces_tier0_gate_on_unvalidated_invalid_candidate() -> None:
    """S-01: RobustnessEvaluator.evaluate must reject Tier-0 invalid candidates even if tier0_valid was not pre-set."""
    adapter = OrigamiAdapter()
    # Illegal nose ballast (violates pure A4 80gsm zero-ballast policy) -> Tier-0 invalid
    bad_cfg = ParametricOrigamiConfig(
        paper_gsm=80.0,
        nose=ParametricNoseSpec(nose_ballast_g=5.0),
    )
    cand = adapter.compile_candidate(bad_cfg, candidate_id="t04_bad_unvalidated")
    # Ensure metadata does not pre-set tier0_valid
    cand.metadata.pop("tier0_valid", None)

    ev = RobustnessEvaluator(benchmark=DeterministicFlightBenchmark(duration_s=1.0, dt=0.005, device="cpu"))
    rep = ev.evaluate(cand, seed=42)
    assert rep.overall_robustness_score == 0.0
    assert rep.details.get("error") == "tier0_invalid"


def test_t04_stage25_shares_12x6_polar_cache_with_stage4_bit_exact_and_faster() -> None:
    """VN-06: evaluate_high_fidelity populates the 12x6 8.0 m/s VLM cache so Stage 4 skips redundant VLM solve."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(nose_length_ratio=0.45, nose_ballast_g=0.0),
        keel=ParametricKeelSpec(keel_depth_ratio=0.14),
        wing=ParametricWingSpec(elevon_left_deg=-2.0, elevon_right_deg=-2.0, dihedral_deg=4.0),
    )
    cand_cached = adapter.compile_candidate(cfg, candidate_id="t04_cached")
    ok, reasons = validate_tier0(cand_cached)
    assert ok, f"Unexpected Tier-0 failure: {reasons}"
    cand_cached.metadata["tier0_valid"] = True

    cand_fresh = adapter.compile_candidate(cfg, candidate_id="t04_fresh")
    cand_fresh.metadata["tier0_valid"] = True

    bench = DeterministicFlightBenchmark(duration_s=1.5, dt=0.004, device="cpu")
    # Run Stage 2.5 high-fidelity evaluation
    bench.evaluate_high_fidelity(cand_cached, n_span=12, n_chord=6)

    # Stage 4 build_polar(speed_mps=8.0, n_span=12, n_chord=6) must hit cache without calling evaluate_mesh
    t0 = time.perf_counter()
    with patch.object(bench.vlm, "evaluate_mesh", side_effect=AssertionError("Should hit VLM cache!")) as _:
        polar_cached = bench.build_polar(cand_cached, speed_mps=8.0, n_span=12, n_chord=6)
    t_cached = time.perf_counter() - t0

    t1 = time.perf_counter()
    polar_fresh = bench.build_polar(cand_fresh, speed_mps=8.0, n_span=12, n_chord=6)
    t_fresh = time.perf_counter() - t1

    # Numerical parity
    assert polar_cached.cl0 == pytest.approx(polar_fresh.cl0, abs=1e-12)
    assert polar_cached.cl_alpha == pytest.approx(polar_fresh.cl_alpha, abs=1e-12)
    assert polar_cached.cm0 == pytest.approx(polar_fresh.cm0, abs=1e-12)
    assert polar_cached.cm_alpha == pytest.approx(polar_fresh.cm_alpha, abs=1e-12)
    assert polar_cached.cd0 == pytest.approx(polar_fresh.cd0, abs=1e-12)
    assert polar_cached.induced_k == pytest.approx(polar_fresh.induced_k, abs=1e-12)
    assert polar_cached.cn_beta == pytest.approx(polar_fresh.cn_beta, abs=1e-12)
    assert t_cached < t_fresh
