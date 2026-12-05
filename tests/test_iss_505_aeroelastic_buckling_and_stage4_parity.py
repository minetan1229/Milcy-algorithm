"""Regression tests for ISS-505: aeroelastic buckling hard-rejection, physical load/stiffness,
torsional divergence & launch keel buckling, Stage 4 aeroelastic parity, and isometric apply_aeroelastic.
"""

from __future__ import annotations

import math

from milcy.aero.aeroelastic import (
    elastica_cantilever_tip,
    launch_keel_buckling_safety_factor,
    torsional_divergence_speed_mps,
)
from milcy.aero.benchmark import DeterministicFlightBenchmark, build_flexed_polar
from milcy.eval.robustness import RobustnessEvaluator
from milcy.interfaces import ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.compiler import paper_thickness_m
from milcy.origami.domain import apply_aeroelastic, build_pattern, build_pattern_mesh


def _mesh_surface_area(positions: list[tuple[float, float, float]], indices: list[tuple[int, int, int]]) -> float:
    total = 0.0
    for i0, i1, i2 in indices:
        a, b, c = positions[i0], positions[i1], positions[i2]
        ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
        cx = uy * vz - uz * vy
        cy = uz * vx - ux * vz
        cz = ux * vy - uy * vx
        total += 0.5 * math.sqrt(cx * cx + cy * cy + cz * cz)
    return total


def test_iss505_buckled_thin_paper_hard_rejected_in_stage2_and_zero_in_stage4() -> None:
    """Thin 50 gsm paper that buckles under 10 m/s load must be hard-rejected in Stage 2/2.5 and score 0.0 in Stage 4."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=3.0, device="cpu")
    rob_eval = RobustnessEvaluator(benchmark=bench, duration_s=3.0, device="cpu")

    c50 = adapter.compile_candidate(
        ParametricOrigamiConfig(paper_gsm=50.0, grain_angle_deg=0.0),
        candidate_id="iss505-50gsm",
    )
    assert c50.metadata.get("tier0_valid") is True

    res_s2 = bench.evaluate(c50)
    assert res_s2.valid is False
    assert res_s2.composite_score == 0.0
    assert "buckling" in res_s2.rejection_reason.lower()

    res_hf = bench.evaluate_high_fidelity(c50, n_span=8, n_chord=4)
    assert res_hf.valid is False
    assert res_hf.composite_score == 0.0

    rep_s4 = rob_eval.evaluate(c50, seed=42)
    assert rep_s4.overall_robustness_score == 0.0
    assert rep_s4.dryden_survival_rate == 0.0
    assert rep_s4.details.get("error") == "aeroelastic_buckling"


def test_iss505_uncapped_load_catches_60gsm_wide_wing_buckling_while_100gsm_passes() -> None:
    """Removing the 3.5*m*g load cap catches 60 gsm wide-wing buckling while 100 gsm canonical passes."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=3.0, device="cpu")

    c60_wide = adapter.compile_candidate(
        ParametricOrigamiConfig(
            paper_gsm=60.0,
            grain_angle_deg=90.0,
            wing=ParametricWingSpec(wingspan_ratio=0.85),
        ),
        candidate_id="iss505-60gsm-ws85",
    )
    res60 = bench.evaluate(c60_wide)
    assert res60.valid is False
    assert res60.composite_score == 0.0

    c100 = adapter.compile_candidate(
        ParametricOrigamiConfig(paper_gsm=100.0, grain_angle_deg=0.0),
        candidate_id="iss505-100gsm",
    )
    res100 = bench.evaluate(c100)
    assert res100.valid is True
    assert res100.composite_score > 0.0
    vlm_meta = c100.metadata["vlm_polar"]
    assert vlm_meta["aeroelastic_buckled"] is False
    assert vlm_meta["torsional_divergence_speed_mps"] > 0.0
    assert vlm_meta["keel_buckling_safety_factor"] > 0.0


def test_iss505_stage2_and_stage4_polar_flex_parity_and_dryden_uses_flexed_polar() -> None:
    """Stage 2 and Stage 4 must use the exact same build_flexed_polar induced_k and pass polar_flex to Dryden."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=3.0, device="cpu")
    rob_eval = RobustnessEvaluator(benchmark=bench, duration_s=3.0, device="cpu", n_span=8, n_chord=4)

    cand = adapter.compile_candidate(
        ParametricOrigamiConfig(paper_gsm=100.0, grain_angle_deg=0.0),
        candidate_id="iss505-parity",
    )
    polar = bench.build_polar(cand, speed_mps=8.0, n_span=8, n_chord=4)
    assess = bench.compute_aeroelastic_assessment(cand, polar, speed_mps=10.0)
    assert assess.buckled is False
    expected_flex = build_flexed_polar(polar, assess.tip_ratio, assess.dihedral_shift_deg)

    captured_polars = []
    orig_sim = rob_eval.sim.simulate_batch

    def _spy_sim(*args, **kwargs):
        captured_polars.extend(kwargs["polars"])
        return orig_sim(*args, **kwargs)

    rob_eval.sim.simulate_batch = _spy_sim  # type: ignore[method-assign]
    try:
        rep = rob_eval.evaluate(cand, seed=42)
    finally:
        rob_eval.sim.simulate_batch = orig_sim  # type: ignore[method-assign]

    assert rep.overall_robustness_score > 0.0
    assert math.isclose(rep.details["polar_flex_induced_k"], expected_flex.induced_k, rel_tol=1e-12)
    # First 5 flights are Dryden turbulence: all must receive polar_flex (not rigid polar)
    assert len(captured_polars) == 16
    for i in range(5):
        assert math.isclose(captured_polars[i].induced_k, expected_flex.induced_k, rel_tol=1e-12)
        assert math.isclose(captured_polars[i].dihedral_deg, expected_flex.dihedral_deg, rel_tol=1e-12)


def test_iss505_stage4_rejects_missing_or_none_tier0_valid() -> None:
    """RobustnessEvaluator must fail-closed when tier0_valid is missing or None."""
    adapter = OrigamiAdapter()
    rob_eval = RobustnessEvaluator(duration_s=2.0, device="cpu")
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss505-missing-t0")
    cand.metadata.pop("tier0_valid", None)
    rep_missing = rob_eval.evaluate(cand, seed=42)
    assert rep_missing.overall_robustness_score == 0.0
    assert rep_missing.details.get("error") == "tier0_invalid"

    cand.metadata["tier0_valid"] = None
    rep_none = rob_eval.evaluate(cand, seed=42)
    assert rep_none.overall_robustness_score == 0.0
    assert rep_none.details.get("error") == "tier0_invalid"


def test_iss505_torsional_divergence_and_launch_keel_buckling_models() -> None:
    """Verify physical scaling of V_div and launch keel buckling P_cr / F_launch."""
    t80 = paper_thickness_m(80.0)
    t140 = paper_thickness_m(140.0)
    v_div_80, gj_80 = torsional_divergence_speed_mps(semispan_m=0.09, mean_chord_m=0.16, thickness_m=t80, leading_edge_layers=1.0)
    v_div_140, gj_140 = torsional_divergence_speed_mps(semispan_m=0.09, mean_chord_m=0.16, thickness_m=t140, leading_edge_layers=3.0)
    assert 0.5 < v_div_80 < 3.0
    assert gj_140 > gj_80 > 0.0
    assert v_div_140 > v_div_80

    # 80 gsm 2-layer keel h_k=15mm under 10 m/s hand launch (d_arm=0.5m -> a=100 m/s^2, F=0.5N): P_cr ~ 0.224 N < 0.5 N
    sf_80, p_cr_80, f_launch_80 = launch_keel_buckling_safety_factor(
        mass_kg=0.005, keel_height_m=0.015, thickness_m=t80, keel_layers=2, launch_speed_mps=10.0
    )
    assert math.isclose(p_cr_80, 0.2237, rel_tol=0.05)
    assert math.isclose(f_launch_80, 0.50, rel_tol=1e-6)
    assert sf_80 < 0.6

    # 120 gsm 4-layer keel has much higher buckling safety factor
    sf_120, _, _ = launch_keel_buckling_safety_factor(
        mass_kg=0.0075, keel_height_m=0.015, thickness_m=paper_thickness_m(120.0), keel_layers=4, launch_speed_mps=10.0
    )
    assert sf_120 > sf_80 * 2.0


def test_iss505_variable_ei_profile_matches_uniform_and_responds_to_root_stiffness() -> None:
    """Variable-EI elastica solver must match uniform EI when constant and stiffen when root EI increases."""
    z_u, y_u, th_u = elastica_cantilever_tip(0.08, 0.5, 2.0e-4, n_steps=40, follower_load=True)
    z_p, y_p, th_p = elastica_cantilever_tip(
        0.08, 0.5, 2.0e-4, n_steps=40, follower_load=True, ei_profile_nm2=[2.0e-4] * 20
    )
    assert math.isclose(z_u, z_p, rel_tol=1e-12)
    assert math.isclose(y_u, y_p, rel_tol=1e-12)
    assert math.isclose(th_u, th_p, rel_tol=1e-12)

    # Stiffer root, softer tip -> less tip deflection than uniform soft EI
    profile = [6.0e-4] * 10 + [2.0e-4] * 10
    _, y_stiff_root, _ = elastica_cantilever_tip(
        0.08, 0.5, 2.0e-4, n_steps=40, follower_load=True, ei_profile_nm2=profile
    )
    assert y_stiff_root < y_u


def test_iss505_apply_aeroelastic_preserves_surface_area_under_1pct() -> None:
    """apply_aeroelastic(bend_deg=5.0, twist_deg=5.0) must preserve mesh surface area within < 1%."""
    pat = build_pattern("dart")
    mesh = build_pattern_mesh(pat, alpha=1.0, scale=0.297)
    base_area = _mesh_surface_area(mesh.positions, mesh.indices)
    apply_aeroelastic(mesh, bend_deg=5.0, twist_deg=5.0)
    def_area = _mesh_surface_area(mesh.positions, mesh.indices)
    rel_err = abs(def_area - base_area) / base_area
    assert rel_err < 0.01, f"dart area distortion {rel_err * 100:.2f}% >= 1%"

    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss505-geo9")
    pat_p = cand._folded_cache[1].pattern  # type: ignore[attr-defined]
    mesh_p = build_pattern_mesh(pat_p, alpha=1.0, scale=1.0)
    base_p = _mesh_surface_area(mesh_p.positions, mesh_p.indices)
    apply_aeroelastic(mesh_p, bend_deg=5.0, twist_deg=5.0)
    def_p = _mesh_surface_area(mesh_p.positions, mesh_p.indices)
    rel_err_p = abs(def_p - base_p) / base_p
    assert rel_err_p < 0.01, f"parametric area distortion {rel_err_p * 100:.2f}% >= 1%"
