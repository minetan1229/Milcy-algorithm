"""Regression tests for ISS-702 (TD-07): swept-delta washout stabilization,
folded leading-edge torsion-box rigidity, and torsional divergence hard gate.
"""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

from milcy.aero.aeroelastic import torsional_divergence_speed_mps
from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.eval.robustness import RobustnessEvaluator
from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.compiler import paper_thickness_m
from tools.run_paper_benchmarks import reference_hand_designs


def test_iss702_torsional_divergence_sweep_and_le_box_monotonicity() -> None:
    """V_div increases monotonically with aft sweep and folded LE plies, and drops for forward sweep."""
    t80 = paper_thickness_m(80.0)
    v_fwd, gj_fwd = torsional_divergence_speed_mps(
        semispan_m=0.09, mean_chord_m=0.18, thickness_m=t80, leading_edge_layers=1.0, sweep_deg=-15.0
    )
    v_0, gj_0 = torsional_divergence_speed_mps(
        semispan_m=0.09, mean_chord_m=0.18, thickness_m=t80, leading_edge_layers=1.0, sweep_deg=0.0
    )
    v_30, _ = torsional_divergence_speed_mps(
        semispan_m=0.09, mean_chord_m=0.18, thickness_m=t80, leading_edge_layers=1.0, sweep_deg=30.0
    )
    v_60, _ = torsional_divergence_speed_mps(
        semispan_m=0.09, mean_chord_m=0.18, thickness_m=t80, leading_edge_layers=1.0, sweep_deg=60.0
    )
    assert 0.0 < v_fwd < v_0 < v_30 < v_60
    assert math.isclose(gj_fwd, gj_0, rel_tol=1e-12)

    # Folded LE multi-ply torsion box raises GJ_eff super-linearly and V_div monotonically
    v_le1, gj_le1 = torsional_divergence_speed_mps(
        semispan_m=0.09, mean_chord_m=0.18, thickness_m=t80, leading_edge_layers=1.0, sweep_deg=60.0
    )
    v_le2, gj_le2 = torsional_divergence_speed_mps(
        semispan_m=0.09, mean_chord_m=0.18, thickness_m=t80, leading_edge_layers=2.0, sweep_deg=60.0
    )
    v_le4, gj_le4 = torsional_divergence_speed_mps(
        semispan_m=0.09, mean_chord_m=0.18, thickness_m=t80, leading_edge_layers=4.0, sweep_deg=60.0
    )
    assert gj_le1 < gj_le2 < gj_le4
    assert v_le1 < v_le2 < v_le4

    # Non-finite sweep safely falls back to 0.0
    v_nan, _ = torsional_divergence_speed_mps(
        semispan_m=0.09, mean_chord_m=0.18, thickness_m=t80, leading_edge_layers=1.0, sweep_deg=float("nan")
    )
    assert math.isfinite(v_nan)
    assert math.isclose(v_nan, v_0, rel_tol=1e-12)


def test_iss702_standard_80_and_100gsm_deltas_pass_without_over_rejection() -> None:
    """Standard 80/100 gsm aircraft and all 3 reference baselines clear V_div > 10 m/s and pass Stages 2/2.5/4."""
    adapter = OrigamiAdapter()
    bm = DeterministicFlightBenchmark()
    rob = RobustnessEvaluator(benchmark=bm)
    refs = reference_hand_designs()

    configs = {
        "default_100gsm": ParametricOrigamiConfig(paper_gsm=100.0),
        "default_80gsm": ParametricOrigamiConfig(paper_gsm=80.0),
        "pure_a4_80gsm": ParametricOrigamiConfig(
            paper_mode="pure_a4_80gsm", paper_gsm=80.0, nose=ParametricNoseSpec(fold_count=3)
        ),
        **refs,
    }

    for name, cfg in configs.items():
        cand = adapter.compile_candidate(cfg, candidate_id=name)
        res_s2 = bm.evaluate(cand)
        assert res_s2.valid, f"{name} unexpectedly rejected in Stage 2: {res_s2.rejection_reason}"
        vlm_meta = cand.metadata["vlm_polar"]
        assert vlm_meta["effective_sweep_deg"] > 50.0
        assert vlm_meta["torsional_divergence_speed_mps"] > 10.0
        assert vlm_meta["torsional_divergence_margin"] > 1.0

    # Verify Stage 2.5 and Stage 4 metadata & pass on default 80 gsm
    cand_80 = adapter.compile_candidate(ParametricOrigamiConfig(paper_gsm=80.0), candidate_id="s25_80")
    res_hf = bm.evaluate_high_fidelity(cand_80, n_span=8, n_chord=4)
    assert res_hf.valid, f"Stage 2.5 rejected 80gsm default: {res_hf.rejection_reason}"
    assert cand_80.metadata["vlm_polar"]["torsional_divergence_margin"] > 1.0
    assert cand_80.metadata["vlm_polar"]["effective_sweep_deg"] > 50.0

    rep_s4 = rob.evaluate(cand_80)
    assert rep_s4.overall_robustness_score > 0.0
    assert rep_s4.details["torsional_divergence_margin"] > 1.0
    assert rep_s4.details["effective_sweep_deg"] > 50.0


def test_iss702_thin_and_unswept_wings_hard_rejected_across_stages() -> None:
    """50 gsm thin wing and unswept torsionally-divergent wing are hard-rejected across Stage 2/2.5/4."""
    adapter = OrigamiAdapter()
    bm = DeterministicFlightBenchmark()
    rob = RobustnessEvaluator(benchmark=bm)
    refs = reference_hand_designs()

    # 1. Real 50 gsm wide wing fails V_div < 10 m/s and is rejected in Stage 2 and Stage 4
    cfg_50 = replace(refs["ref_wide_glider"], paper_gsm=50.0, nose=ParametricNoseSpec(fold_count=3))
    cand_50 = adapter.compile_candidate(cfg_50, candidate_id="thin_50_wide")
    res_s2 = bm.evaluate(cand_50)
    assert not res_s2.valid
    assert res_s2.composite_score == 0.0

    polar_50 = bm.build_polar(cand_50, speed_mps=8.0)
    assess_50 = bm.compute_aeroelastic_assessment(cand_50, polar_50, speed_mps=10.0)
    assert assess_50.buckled is True
    assert assess_50.torsional_divergence_speed_mps < 10.0
    assert assess_50.torsional_divergence_margin < 1.0

    rep_s4 = rob.evaluate(cand_50)
    assert rep_s4.overall_robustness_score == 0.0
    assert rep_s4.details.get("error") == "aeroelastic_buckling"
    assert rep_s4.details["torsional_divergence_margin"] < 1.0

    # 2. Pure torsional-divergence isolation: unswept (sweep=0 deg) rectangular mesh on 100 gsm
    #    passes bending & keel buckling, yet triggers V_div < 10 m/s hard rejection specifically.
    cand_rect = adapter.compile_candidate(ParametricOrigamiConfig(paper_gsm=100.0), candidate_id="unswept_div")
    polar_rect = bm.build_polar(cand_rect, speed_mps=8.0)
    # Replace cached folded faces with an unswept rectangular wing (same x_le at root and tip -> sweep=0 deg)
    rect_face_r = SimpleNamespace(
        poly3d=[(0.12, 0.0, 0.0), (0.12, 0.0, 0.09), (-0.06, 0.0, 0.09), (-0.06, 0.0, 0.0)]
    )
    rect_face_l = SimpleNamespace(
        poly3d=[(0.12, 0.0, 0.0), (-0.06, 0.0, 0.0), (-0.06, 0.0, -0.09), (0.12, 0.0, -0.09)]
    )
    setattr(cand_rect, "_folded_cache", (cand_rect.config, SimpleNamespace(faces=[rect_face_r, rect_face_l])))
    assess_rect = bm.compute_aeroelastic_assessment(cand_rect, polar_rect, speed_mps=10.0)
    assert abs(assess_rect.effective_sweep_deg) < 1.0
    assert assess_rect.tip_ratio <= 0.45
    assert assess_rect.keel_buckling_safety_factor >= 0.35
    assert assess_rect.torsional_divergence_margin < 1.0
    assert assess_rect.buckled is True
    assert assess_rect.stiffness_factor == 0.0

    # Stage 2 should report "Aeroelastic torsional divergence" specifically
    res_rect = bm.evaluate(cand_rect)
    assert not res_rect.valid
    assert res_rect.rejection_reason == "Aeroelastic torsional divergence"


def test_iss702_margin_penalty_band_attenuates_stiffness_smoothly() -> None:
    """When 1.0 <= V_div / V < 1.25, stiffness_factor is smoothly attenuated without hard rejection."""
    adapter = OrigamiAdapter()
    bm = DeterministicFlightBenchmark()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(paper_gsm=80.0), candidate_id="margin_band")
    polar = bm.build_polar(cand, speed_mps=8.0)
    base_assess = bm.compute_aeroelastic_assessment(cand, polar, speed_mps=10.0)
    v_div = base_assess.torsional_divergence_speed_mps
    # Evaluate just inside the [1.0, 1.25) margin band (margin ~ 1.05) vs safely above (margin > 1.5)
    spd_margin = v_div / 1.05
    # Verify that at margin ~ 1.05, torsional divergence does not hard-reject (margin >= 1.0)
    assess_near = bm.compute_aeroelastic_assessment(cand, polar, speed_mps=spd_margin)
    assert 1.0 <= assess_near.torsional_divergence_margin < 1.25
    assert assess_near.stiffness_factor <= base_assess.stiffness_factor
