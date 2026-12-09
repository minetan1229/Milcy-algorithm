"""Regression tests for Cluster 3 fixes: benchmark.py & aeroelastic.py boundary guards, W-03, W-04."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from milcy.aero.aeroelastic import elastica_cantilever_tip
from milcy.aero.benchmark import (
    DeterministicFlightBenchmark,
    stall_and_zoom_factor,
    static_pitch_stability_factor,
)
from milcy.aero.vlm import VLMPolar
from milcy.interfaces import ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.layout import compute_origami_layout_params


def _sample_polar(**overrides: float) -> VLMPolar:
    base = VLMPolar(
        cl0=0.2,
        cl_alpha=3.5,
        cm0=0.05,
        cm_alpha=-0.25,
        cd0=0.025,
        induced_k=0.18,
        cl_max=1.1,
        stall_alpha_deg=18.0,
        panel_count=40,
        ref_area_m2=0.025,
        ref_chord_m=0.16,
        ref_span_m=0.18,
        static_margin_norm=0.25,
        dihedral_deg=6.0,
        cl_beta=-0.05,
        cn_beta=0.02,
    )
    return replace(base, **overrides)


def test_p0_1_stall_and_zoom_factor_rejects_nonfinite() -> None:
    """NaN/Inf in altitudes or polar trim fields must return 0.0, never 1.0."""
    good = _sample_polar()
    assert 0.05 <= stall_and_zoom_factor(good, 1.6, 1.7, 1.5) <= 1.0

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        assert stall_and_zoom_factor(good, bad_val, 1.7, 1.5) == 0.0
        assert stall_and_zoom_factor(good, 1.6, bad_val, 1.5) == 0.0
        assert stall_and_zoom_factor(good, 1.6, 1.7, bad_val) == 0.0
        assert stall_and_zoom_factor(_sample_polar(cm0=bad_val), 1.6, 1.7, 1.5) == 0.0
        assert stall_and_zoom_factor(_sample_polar(cm_alpha=bad_val), 1.6, 1.7, 1.5) == 0.0
        assert stall_and_zoom_factor(_sample_polar(stall_alpha_deg=bad_val), 1.6, 1.7, 1.5) == 0.0


def test_p0_1_static_pitch_stability_factor_rejects_nonfinite_and_nonpositive_cl_alpha() -> None:
    """Non-finite inputs or cl_alpha <= 0.0 must return 0.0."""
    assert static_pitch_stability_factor(-0.25, cl_alpha=3.5, cn_beta=-0.02, cl_beta=-0.05) == 1.0

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        assert static_pitch_stability_factor(bad_val, cl_alpha=3.5) == 0.0
        assert static_pitch_stability_factor(-0.25, cl_alpha=bad_val) == 0.0
        assert static_pitch_stability_factor(-0.25, cl_alpha=3.5, cn_beta=bad_val) == 0.0
        assert static_pitch_stability_factor(-0.25, cl_alpha=3.5, cl_beta=bad_val) == 0.0

    assert static_pitch_stability_factor(-0.25, cl_alpha=0.0) == 0.0
    assert static_pitch_stability_factor(-0.25, cl_alpha=-2.0) == 0.0


def test_p0_1_benchmark_init_rejects_nonfinite_perturbation_weight() -> None:
    """DeterministicFlightBenchmark must reject NaN/Inf perturbation_weight instead of clamping to 1.0."""
    for bad_w in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="perturbation_weight"):
            DeterministicFlightBenchmark(duration_s=1.0, device="cpu", perturbation_weight=bad_w)

    b_clamp = DeterministicFlightBenchmark(duration_s=1.0, device="cpu", perturbation_weight=1.5)
    assert b_clamp.perturbation_weight == 1.0


def test_p1_2_elastica_cantilever_tip_rejects_nonpositive_ei_and_length() -> None:
    """elastica_cantilever_tip must raise ValueError on ei_nm2 <= 0 or semispan_m <= 0."""
    for follower in (False, True):
        for bad_ei in (0.0, -1.0e-4, float("-inf")):
            with pytest.raises(ValueError):
                elastica_cantilever_tip(0.10, 1.0, bad_ei, follower_load=follower)
        for bad_len in (0.0, -0.05, float("inf"), float("-inf")):
            with pytest.raises(ValueError):
                elastica_cantilever_tip(bad_len, 1.0, 1.0e-3, follower_load=follower)

    # Positive +inf EI still represents a rigid wing with zero deflection
    z_inf, y_inf, th_inf = elastica_cantilever_tip(0.10, 1.0, float("inf"), follower_load=False)
    assert (z_inf, y_inf, th_inf) == (0.10, 0.0, 0.0)


def test_w03_high_fidelity_records_post_flex_polar_metadata() -> None:
    """evaluate_high_fidelity must record post-flex polar_mid_flex values in candidate.metadata['vlm_polar']."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, dt=0.002, device="cpu")
    cfg = ParametricOrigamiConfig(
        paper_gsm=80.0,
        wing=ParametricWingSpec(wingspan_ratio=0.58, elevon_left_deg=1.0, elevon_right_deg=1.0),
    )
    cand = adapter.compile_candidate(cfg, candidate_id="w03-flex-meta")
    res = bench.evaluate_high_fidelity(cand, n_span=12, n_chord=6)
    assert res.valid

    layout = compute_origami_layout_params(cand.config)
    polar_low, polar_mid = bench.build_polars_multi_speed(
        cand, speeds=(bench.LOW_SPEED_MPS, bench.MID_SPEED_MPS), n_span=12, n_chord=6, layout=layout
    )
    tip_ratio, flex_dih_deg, _, foreshorten_eff = bench.compute_aeroelastic_flex_detailed(
        cand, polar_mid, speed_mps=bench.MID_SPEED_MPS, layout=layout
    )
    assert tip_ratio > 0.0
    assert flex_dih_deg > 0.0

    meta = cand.metadata["vlm_polar"]
    assert math.isclose(meta["cd0"], polar_mid.cd0 + 0.004 * min(tip_ratio, 0.5), rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(meta["cd0_mid"], meta["cd0"], rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(meta["induced_k"], polar_mid.induced_k / foreshorten_eff, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(meta["dihedral_deg"], polar_mid.dihedral_deg + flex_dih_deg, rel_tol=0.0, abs_tol=1e-12)
    expected_cl_beta = max(-0.60, min(0.20, float(polar_mid.cl_beta) - 0.8 * math.radians(flex_dih_deg)))
    assert math.isclose(meta["cl_beta"], expected_cl_beta, rel_tol=0.0, abs_tol=1e-12)


def test_w04_stage2_matches_multi_speed_cd0_scaling() -> None:
    """Stage 2 evaluate_candidate must use evaluate_mesh_multi_speed so cd0_low matches Stage 2.5 at 10x5."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, dt=0.002, device="cpu")
    cand_s2 = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="w04-s2")
    cand_hf = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="w04-hf")

    r_s2 = bench.evaluate_candidate(cand_s2)
    r_hf = bench.evaluate_high_fidelity(cand_hf, n_span=10, n_chord=5)
    assert r_s2.valid and r_hf.valid

    m_s2 = cand_s2.metadata["vlm_polar"]
    m_hf = cand_hf.metadata["vlm_polar"]
    assert math.isclose(m_s2["cd0_low"], m_hf["cd0_low"], rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(r_s2.composite_score, r_hf.composite_score, rel_tol=0.0, abs_tol=1e-12)
