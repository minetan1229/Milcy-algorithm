"""Regression tests for ISS-601 (CHAOS_GLITCH / L2-PHY-1):
- VLMSolver speed_mps / geometry guards & _vlm_polar_cache NaN-poisoning immunity
- adapter.py fold_angles_deg non-iterable / string rejection
- kernel_25d.make_reflection_matrix NaN/Inf guard & surrogate extreme-score overflow guard
- Stage 2 evaluate_batch vs Stage 2.5 evaluate_high_fidelity exact O(1) speed-rescale SSOT parity
"""
from __future__ import annotations

import math

import numpy as np

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.vlm import VLMSolver
from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from milcy.origami.genome import fold_genome
from milcy.origami.kernel_25d import identity3, make_reflection_matrix
from milcy.search.surrogate import RBFSurrogateModel


def test_vlm_solver_bad_speed_and_geometry_fail_closed() -> None:
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(paper_gsm=80.0), candidate_id="iss601-vlm")
    assert cand.raw_genome is not None and cand.geometry is not None
    folded = fold_genome(cand.raw_genome, paper_gsm=80.0)
    geom = cand.geometry
    vlm = VLMSolver()

    base_polar = vlm.evaluate_mesh(
        faces=folded.faces,
        cg_m=geom.cg_m,
        ref_area_m2=geom.planform_area_m2 or geom.wing_area_m2,
        ref_chord_m=geom.chord_m,
        ref_span_m=geom.wingspan_m,
        speed_mps=8.0,
    )
    assert base_polar.valid and VLMSolver.polar_is_finite(base_polar)

    for bad_speed in (0.0, -5.0, float("nan"), float("inf"), float("-inf")):
        p = vlm.evaluate_mesh(
            faces=folded.faces,
            cg_m=geom.cg_m,
            ref_area_m2=geom.planform_area_m2 or geom.wing_area_m2,
            ref_chord_m=geom.chord_m,
            ref_span_m=geom.wingspan_m,
            speed_mps=bad_speed,
        )
        assert p.valid is False
        assert VLMSolver.polar_is_finite(p)

        pr = vlm.rescale_polar_for_speed(base_polar, speed_mps=bad_speed, wet_ratio=2.0)
        assert pr.valid is False
        assert VLMSolver.polar_is_finite(pr)

    # Non-finite / non-positive geometry inputs must also fail closed without valid=True NaN polar
    for kw in (
        {"ref_area_m2": float("nan")},
        {"ref_area_m2": 0.0},
        {"ref_chord_m": float("inf")},
        {"ref_span_m": -0.2},
        {"cg_m": (float("nan"), 0.0, 0.0)},
    ):
        call_kw = dict(
            faces=folded.faces,
            cg_m=geom.cg_m,
            ref_area_m2=geom.planform_area_m2 or geom.wing_area_m2,
            ref_chord_m=geom.chord_m,
            ref_span_m=geom.wingspan_m,
            speed_mps=8.0,
        )
        call_kw.update(kw)
        p_bad = vlm.evaluate_mesh(**call_kw)  # type: ignore[arg-type]
        assert p_bad.valid is False
        assert VLMSolver.polar_is_finite(p_bad)


def test_build_polar_cache_not_poisoned_by_bad_speed() -> None:
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(paper_gsm=80.0), candidate_id="iss601-cache")

    for bad_speed in (float("nan"), 0.0, -5.0, float("inf")):
        p_bad = bench.build_polar(cand, speed_mps=bad_speed)
        assert p_bad.valid is False
        assert VLMSolver.polar_is_finite(p_bad)

    # Subsequent valid call must NOT receive a poisoned NaN polar from _vlm_polar_cache
    p_ok = bench.build_polar(cand, speed_mps=8.0)
    assert p_ok.valid is True
    assert VLMSolver.polar_is_finite(p_ok)
    assert math.isfinite(p_ok.cl0) and math.isfinite(p_ok.cl_alpha) and math.isfinite(p_ok.cm_alpha)
    assert p_ok.cl_alpha > 0.3


def test_adapter_fold_angles_deg_rejects_non_iterable_and_strings() -> None:
    adapter = OrigamiAdapter()
    for bad_angles in (123, "180", b"180"):
        cfg = ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_angles_deg=bad_angles),  # type: ignore[arg-type]
        )
        cand = adapter.compile_candidate(cfg, candidate_id=f"iss601-fa-{type(bad_angles).__name__}")
        ok, reasons = validate_tier0(cand)
        assert ok is False
        assert any("fold_angles_deg" in r for r in reasons)


def test_reflection_matrix_nan_inf_guard_and_surrogate_extreme_score_guard() -> None:
    for p0, d, w, h in (
        ((0.5, 0.5), (float("nan"), 1.0), 0.210, 0.297),
        ((0.5, 0.5), (float("inf"), 1.0), 0.210, 0.297),
        ((float("nan"), 0.5), (1.0, 0.0), 0.210, 0.297),
        ((0.5, 0.5), (1.0, 0.0), float("nan"), 0.297),
        ((0.5, 0.5), (1.0, 0.0), 0.210, float("inf")),
    ):
        mat = make_reflection_matrix(p0, d, sheet_width_m=w, sheet_length_m=h)
        assert mat == identity3()
        assert np.all(np.isfinite(np.asarray(mat)))

    # Surrogate must reject / guard extreme finite score 1e300 without producing NaN/Inf predictions
    surr = RBFSurrogateModel(min_samples=4, max_samples=32)
    base_cfg = ParametricOrigamiConfig()
    for i in range(6):
        surr.observe(base_cfg, score=0.5 + 0.1 * i, feasible=True)
    surr.observe(base_cfg, score=1.0e300, feasible=True)
    surr.observe(base_cfg, score=-1.0e300, feasible=True)
    mu, sd = surr.predict([base_cfg])
    assert np.all(np.isfinite(mu))
    assert np.all(np.isfinite(sd))


def test_stage2_and_stage25_speed_rescale_ssot_parity() -> None:
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=3.0, dt=0.002, device="cpu", perturbation_weight=0.25)

    c_s2 = adapter.compile_candidate(ParametricOrigamiConfig(paper_gsm=100.0), candidate_id="iss601-s2")
    c_s25 = adapter.compile_candidate(ParametricOrigamiConfig(paper_gsm=100.0), candidate_id="iss601-s25")

    res_s2 = bench.evaluate_batch([c_s2])[0]
    res_s25 = bench.evaluate_high_fidelity(c_s25, n_span=10, n_chord=5)

    assert res_s2.valid and res_s25.valid
    p_s2 = c_s2.metadata["vlm_polar"]
    p_s25 = c_s25.metadata["vlm_polar"]
    assert abs(float(p_s2["cd0_low"]) - float(p_s25["cd0_low"])) <= 1.0e-12
    assert abs(float(p_s2["cd0_mid"]) - float(p_s25["cd0_mid"])) <= 1.0e-12
    assert abs(float(res_s2.composite_score) - float(res_s25.composite_score)) <= 1.0e-12
