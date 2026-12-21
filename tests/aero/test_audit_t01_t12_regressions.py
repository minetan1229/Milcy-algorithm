"""Consolidated Audit T-01..T-12 regression tests (VLM, 6DoF, contracts, robustness, origami, compiler, A4, CLI/surrogate, trim, stats, CFD, elastica)."""

from __future__ import annotations

import math
from types import SimpleNamespace
import numpy as np
import pytest
from milcy.aero.vlm import VLMPanel, VLMSolver, extract_vlm_panels_from_faces
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.genome import fold_genome
from tools.run_paper_benchmarks import reference_hand_designs
import warnings
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar
from milcy.aero.aeroelastic import elastica_cantilever_tip
from milcy.interfaces import EvaluationMetric
import time
from unittest.mock import patch
from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.eval.robustness import RobustnessEvaluator
from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import validate_tier0
from milcy.origami.compiler import (
    FoldStep,
    compile_steps,
    gallivan_min_fold_length_m,
    paper_thickness_m,
    validate_crease_pattern_physics,
)
from milcy.origami.compiler import compile_macro_steps
from tools._crease_style import build_dynamic_badge_map, resolve_step_crease_style
from tools.generate_printable_a4 import _clip_nose_crease_segment
from milcy.cli import _bootstrap_random_population, run_pipeline
from milcy.interfaces import FlightBenchmarkResult
from milcy.search.grid import MAPElitesGridArchive
from milcy.search.engine import MAPElitesEngine
from milcy.search.surrogate import RBFSurrogateModel, extract_config_features
from milcy.trim.nelder_mead import NelderMeadTrimOptimizer, estimate_analytical_trim_elevon_deg
import csv
from pathlib import Path
from tools.analyze_sim_to_real import CSV_FIELDNAMES, analyze_trials
from tools.run_paper_benchmarks import run_paper_benchmarks
import json
from milcy.cfd.openfoam_case import parse_openfoam_force_coeffs
from tools.verify_elites_with_cfd import prepare_and_audit_elites
from tools.calibrate_from_openfoam import refit_from_openfoam_report

# --- Consolidated from test_audit_t01_vlm.py ---

def _sample_airframe():
    adapter = OrigamiAdapter()
    cfg = reference_hand_designs()["ref_balanced_glider"]
    cand = adapter.compile_candidate(cfg)
    pattern = fold_genome(cand.raw_genome, paper_gsm=float(cfg.paper_gsm))
    return pattern.faces, cand.geometry, cfg


def test_t01_f01_nan_inf_vertex_rejected():
    """F-01 [P0]: Any NaN/Inf vertex in mesh must be rejected with valid=False, never silently skipped."""
    faces, geom, cfg = _sample_airframe()
    solver = VLMSolver()
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        corrupted = []
        for idx, f in enumerate(faces):
            poly = [tuple(p) for p in f.poly3d]
            if idx == 0:
                poly[0] = (bad_val, poly[0][1], poly[0][2])
            corrupted.append(SimpleNamespace(poly3d=poly, group=getattr(f, "group", "wing")))
        assert extract_vlm_panels_from_faces(corrupted, n_span=8, n_chord=4) == []
        polar = solver.evaluate_mesh(
            faces=corrupted,
            cg_m=geom.cg_m,
            ref_area_m2=geom.wing_area_m2,
            ref_chord_m=geom.chord_m,
            ref_span_m=geom.wingspan_m,
            speed_mps=8.0,
            dihedral_deg=cfg.wing.dihedral_deg,
            n_span=8,
            n_chord=4,
        )
        assert polar.valid is False
        assert polar.panel_count == 0


def test_t01_e02_vn01_solve_alphas_batch_microscale_parity_and_nonpositive_guard():
    """E-02/VN-01 [P1]: solve_alphas_batch must match solve_alpha at micro-scale and reject non-positive ref dims."""
    solver = VLMSolver()
    panels = [
        VLMPanel(
            bound_a=np.array([0.0, 0.0, -5e-4]),
            bound_b=np.array([0.0, 0.0, 0.0]),
            collocation=np.array([-5e-4, 0.0, -2.5e-4]),
            normal=np.array([0.0, 1.0, 0.0]),
            area=5e-7,
            chord=1e-3,
        ),
        VLMPanel(
            bound_a=np.array([0.0, 0.0, 0.0]),
            bound_b=np.array([0.0, 0.0, 5e-4]),
            collocation=np.array([-5e-4, 0.0, 2.5e-4]),
            normal=np.array([0.0, 1.0, 0.0]),
            area=5e-7,
            chord=1e-3,
        ),
    ]
    s_ref = 1.0e-6
    c_ref = 1.0e-3
    b_ref = 1.0e-3
    cg = (0.0, 0.0, 0.0)
    single = solver.solve_alpha(panels, None, 6.0, 8.0, cg, s_ref, c_ref, b_ref)
    b_cls, b_cdis, b_cms, b_rolls, b_yaws = solver.solve_alphas_batch(
        panels, None, [6.0], 8.0, cg, s_ref, c_ref, b_ref
    )
    batch = (b_cls[0], b_cdis[0], b_cms[0], b_rolls[0], b_yaws[0])
    for a, b in zip(single, batch):
        assert math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-12), f"single={single} vs batch={batch}"

    with pytest.raises(ValueError):
        solver.solve_alphas_batch(panels, None, [6.0], 8.0, cg, 0.0, c_ref, b_ref)
    with pytest.raises(ValueError):
        solver.solve_alphas_batch(panels, None, [6.0], 8.0, cg, s_ref, -1.0, b_ref)
    with pytest.raises(ValueError):
        solver.solve_alphas_batch(panels, None, [6.0], 8.0, cg, s_ref, c_ref, float("nan"))


def test_t01_e01_z_translation_invariance():
    """E-01 [P1]: Shifting mesh and CG by constant dz must leave VLM polar invariant."""
    faces, geom, cfg = _sample_airframe()
    solver = VLMSolver()
    p0 = solver.evaluate_mesh(
        faces=faces,
        cg_m=geom.cg_m,
        ref_area_m2=geom.wing_area_m2,
        ref_chord_m=geom.chord_m,
        ref_span_m=geom.wingspan_m,
        speed_mps=8.0,
        dihedral_deg=cfg.wing.dihedral_deg,
        n_span=8,
        n_chord=4,
    )
    dz = 5.0
    shifted_faces = [
        SimpleNamespace(
            poly3d=[(p[0], p[1], p[2] + dz) for p in f.poly3d],
            group=getattr(f, "group", "wing"),
        )
        for f in faces
    ]
    shifted_cg = (geom.cg_m[0], geom.cg_m[1], geom.cg_m[2] + dz)
    p1 = solver.evaluate_mesh(
        faces=shifted_faces,
        cg_m=shifted_cg,
        ref_area_m2=geom.wing_area_m2,
        ref_chord_m=geom.chord_m,
        ref_span_m=geom.wingspan_m,
        speed_mps=8.0,
        dihedral_deg=cfg.wing.dihedral_deg,
        n_span=8,
        n_chord=4,
    )
    assert p0.valid and p1.valid
    assert p0.panel_count == p1.panel_count
    for field in ("cl0", "cl_alpha", "cm0", "cm_alpha", "cd0", "cn_beta", "cy_beta", "cl_beta"):
        assert math.isclose(getattr(p0, field), getattr(p1, field), rel_tol=1e-7, abs_tol=1e-8), (
            f"{field}: {getattr(p0, field)} vs {getattr(p1, field)}"
        )


# --- Consolidated from test_audit_t02_6dof.py ---

def _valid_polar(**overrides) -> VLMPolar:
    kw = dict(
        cl0=0.05,
        cl_alpha=2.2,
        cm0=0.02,
        cm_alpha=-0.25,
        cd0=0.04,
        induced_k=0.30,
        cl_max=1.1,
        stall_alpha_deg=18.0,
        panel_count=32,
        ref_area_m2=0.025,
        ref_chord_m=0.18,
        ref_span_m=0.16,
        static_margin_norm=0.12,
        dihedral_deg=5.0,
        elevon_deg=2.0,
        ref_speed_mps=8.0,
        valid=True,
    )
    kw.update(overrides)
    return VLMPolar(**kw)


def test_t02_f02_invalid_polar_rejected():
    """F-02 [P0]: VLMPolar with valid=False must be rejected as invalid_input."""
    sim = LightweightFlight6DoF(device="cpu")
    p = _valid_polar(valid=False, panel_count=0)
    res = sim.simulate_batch([p], [0.005], [8.0])[0]
    assert res.status == "invalid_input"
    assert res.landed is False
    assert res.distance_m == 0.0


def test_t02_f03_non_spd_inertia_and_bool_inputs_rejected():
    """F-03 [P0]: Non-SPD inertia tensor and bool inputs must be rejected as invalid_input."""
    sim = LightweightFlight6DoF(device="cpu")
    p = _valid_polar()
    # Non-SPD: eigenvalues are (-1e-5, 1e-5, 3e-5)
    res_non_spd = sim.simulate_batch(
        [p],
        [0.005],
        [8.0],
        inertias_kg_m2=[(1.0e-5, 1.0e-5, 1.0e-5)],
        inertia_products_kg_m2=[(2.0e-5, 0.0, 0.0)],
    )[0]
    assert res_non_spd.status == "invalid_input"
    assert res_non_spd.landed is False

    # Bool inputs must be rejected
    res_bool_m = sim.simulate_batch([p], [True], [8.0])[0]
    assert res_bool_m.status == "invalid_input"
    res_bool_v = sim.simulate_batch([p], [0.005], [np.bool_(True)])[0]
    assert res_bool_v.status == "invalid_input"
    res_bool_alt = sim.simulate_batch([p], [0.005], [8.0], launch_altitudes_m=[True])[0]
    assert res_bool_alt.status == "invalid_input"


def test_t02_e04_anti_passive_derivatives_rejected():
    """E-04 [P1]: Anti-passive cm_alpha_dot > 0 or cy_beta > 0 must be rejected as invalid_input."""
    sim = LightweightFlight6DoF(device="cpu")
    p_bad_cmad = _valid_polar(cm_alpha_dot=0.25)
    p_bad_cyb = _valid_polar(cy_beta=0.30)
    res1 = sim.simulate_batch([p_bad_cmad], [0.005], [8.0])[0]
    res2 = sim.simulate_batch([p_bad_cyb], [0.005], [8.0])[0]
    assert res1.status == "invalid_input"
    assert res2.status == "invalid_input"


def test_t02_vn03_vectorized_mixed_stiffness_no_overflow_and_parity():
    """VN-03 [P1]: Vectorized path with mixed stiffness produces no overflow warnings and matches scalar."""
    sim = LightweightFlight6DoF(device="cpu")
    p_norm = _valid_polar()
    p_stiff = _valid_polar(cm_alpha=-2.0, cm_q=-3.0)
    # Compare scalar (B=2) vs vectorized (temporarily bypassing scalar fastpath on an instance copy)
    res_scalar = sim.simulate_batch(
        [p_norm, p_stiff],
        [0.005, 0.005],
        [8.0, 10.0],
        inertias_kg_m2=[(2e-5, 2e-5, 3e-5), (1e-6, 1e-6, 1.5e-6)],
        duration_s=1.0,
        dt=0.002,
    )
    sim_vec = LightweightFlight6DoF(device="cpu")
    sim_vec._SCALAR_FASTPATH_MAX_BATCH = 0  # test instance override only
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        res_vec = sim_vec.simulate_batch(
            [p_norm, p_stiff],
            [0.005, 0.005],
            [8.0, 10.0],
            inertias_kg_m2=[(2e-5, 2e-5, 3e-5), (1e-6, 1e-6, 1.5e-6)],
            duration_s=1.0,
            dt=0.002,
        )
    overflow_warns = [w for w in caught if "overflow" in str(w.message).lower()]
    assert not overflow_warns, f"Unexpected overflow warnings: {[str(w.message) for w in overflow_warns]}"
    for rs, rv in zip(res_scalar, res_vec):
        assert rs.status == rv.status
        assert abs(rs.distance_m - rv.distance_m) < 1e-9


# --- Consolidated from test_audit_t03_contracts.py ---

def test_t03_f04_evaluation_metric_landed_contradiction_and_negative_bounce():
    """F-04 [P1]: status='landed' with landed=False or negative bounce_count must score 0.0."""
    m_contradict = EvaluationMetric(
        speed_mps=6.0,
        flight_time_s=2.0,
        max_ld_ratio=8.0,
        steady_glide_fraction=0.9,
        stability=0.9,
        distance_m=10.0,
        max_altitude_m=1.6,
        landed=False,
        crashed=False,
        diverged=False,
        status="landed",
    )
    assert m_contradict.deterministic_score == 0.0

    m_neg_bounce = EvaluationMetric(
        speed_mps=6.0,
        flight_time_s=2.0,
        max_ld_ratio=8.0,
        steady_glide_fraction=0.9,
        stability=0.9,
        distance_m=10.0,
        max_altitude_m=1.6,
        landed=True,
        crashed=False,
        diverged=False,
        status="landed",
        bounce_count=-1,
    )
    assert m_neg_bounce.deterministic_score == 0.0

    # Valid landed flight still scores positively
    m_ok = EvaluationMetric(
        speed_mps=6.0,
        flight_time_s=2.0,
        max_ld_ratio=8.0,
        steady_glide_fraction=0.9,
        stability=0.9,
        distance_m=10.0,
        max_altitude_m=1.6,
        landed=True,
        crashed=False,
        diverged=False,
        status="landed",
        bounce_count=0,
    )
    assert m_ok.deterministic_score > 0.0


def test_t03_f07_elastica_rejects_nonpositive_ei_and_span():
    """F-07 [P1]: elastica_cantilever_tip must reject EI <= 0 and semispan L <= 0 instead of clamping."""
    for bad_ei in (0.0, -1.0, float("-inf"), float("nan")):
        with pytest.raises(ValueError):
            elastica_cantilever_tip(semispan_m=0.1, uniform_line_load_npm=1.0, ei_nm2=bad_ei)
    for bad_l in (0.0, -0.05, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            elastica_cantilever_tip(semispan_m=bad_l, uniform_line_load_npm=1.0, ei_nm2=1e-3)


def test_t03_f09a_aero_model_scalar_vector_inf_parity():
    """F-09a [P1]: evaluate_attached_aero_scalar must return NaN tuple on inf alpha matching numpy vector path."""
    import math
    import numpy as np
    from milcy.aero.aero_model import evaluate_attached_aero, evaluate_attached_aero_scalar

    for bad_a in (float("inf"), float("-inf"), float("nan")):
        v_res = evaluate_attached_aero(np.array([bad_a]), np.array([0.5]), np.array([0.0]), 0.04, 0.3, 1.0, -0.1, cl_max=1.0)
        s_res = evaluate_attached_aero_scalar(bad_a, 0.5, 0.0, 0.04, 0.3, 1.0, -0.1, cl_max=1.0)
        assert all(math.isnan(float(x[0])) for x in v_res)
        assert all(math.isnan(float(x)) for x in s_res)


# --- Consolidated from test_audit_t04_robustness_cache.py ---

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


@pytest.mark.benchmark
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


# --- Consolidated from test_audit_t05_origami_geom.py ---

@pytest.mark.parametrize("keel_u", [0.46, 0.50, 0.54])
def test_t05_eu01_keel_offset_preserves_a4_area_and_mass(keel_u: float) -> None:
    """EU-01: Elevon clip plane must track z_keel so off-center keel_offset_u preserves A4 paper area."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        keel=ParametricKeelSpec(keel_depth_ratio=0.14, crease_offset_u=keel_u),
        wing=ParametricWingSpec(elevon_left_deg=-5.0, elevon_right_deg=-5.0, dihedral_deg=4.0),
    )
    cand = adapter.compile_candidate(cfg, candidate_id=f"t05_u_{keel_u}")
    folded = fold_genome(cand.raw_genome, paper_gsm=80.0)
    total_area = sum(f.area_m2 for f in folded.faces)
    a4_area = 0.210 * 0.297
    assert total_area == pytest.approx(a4_area, rel=1e-4), (
        f"keel_offset_u={keel_u} lost A4 area: {total_area:.6f} vs {a4_area:.6f}"
    )
    # Left and right elevons stay strictly on their own sides of z_keel
    bl_z = [pt[2] for f in folded.faces if f.group == "body_l" for pt in f.poly3d]
    br_z = [pt[2] for f in folded.faces if f.group == "body_r" for pt in f.poly3d]
    z_keel = 0.5 * (max(bl_z) + min(br_z))
    for f in folded.faces:
        if f.group == "elevon_l":
            assert all(pt[2] <= z_keel + 1e-6 for pt in f.poly3d)
        elif f.group == "elevon_r":
            assert all(pt[2] >= z_keel - 1e-6 for pt in f.poly3d)


# --- Consolidated from test_audit_t06_compiler.py ---

def test_t06_f08_paper_thickness_and_gallivan_reject_nan_inf_and_non_positive() -> None:
    """F-08: paper_thickness_m and gallivan_min_fold_length_m must reject NaN/Inf/non-positive/bool inputs."""
    for bad in [math.nan, math.inf, -math.inf, 0.0, -80.0, True]:
        with pytest.raises(ValueError):
            paper_thickness_m(bad)  # type: ignore[arg-type]

    for bad_t in [math.nan, math.inf, -math.inf, 0.0, -1e-4, False]:
        with pytest.raises(ValueError):
            gallivan_min_fold_length_m(bad_t, 3)  # type: ignore[arg-type]

    for bad_n in [-1, True]:
        with pytest.raises(ValueError):
            gallivan_min_fold_length_m(1e-4, bad_n)  # type: ignore[arg-type]

    assert paper_thickness_m(80.0) > 0.0
    assert gallivan_min_fold_length_m(1e-4, 0) == 0.0
    assert gallivan_min_fold_length_m(1e-4, 2) > 0.0


def test_t06_eu02_no_duplicate_maekawa_violation_count() -> None:
    """EU-02: Removing duplicate _collect_vertex_clusters at compiler.py:525-526 avoids inflated violation counts."""
    steps = [
        FoldStep(
            step_index=1,
            label="fold_1",
            crease_line=((0.5, 0.0), (0.5, 1.0)),
            fold_angle_deg=180.0,
            mountain=True,
            group="g1",
        ),
        FoldStep(
            step_index=2,
            label="fold_2",
            crease_line=((0.0, 0.5), (1.0, 0.5)),
            fold_angle_deg=180.0,
            mountain=True,
            group="g2",
        ),
    ]
    res = validate_crease_pattern_physics(steps, paper_gsm=80.0)
    assert res.flat_foldable_ok is False
    # Previously, lines 509-510 AND 525-526 both extended vertex_clusters with uv_segments (3x inflation)
    assert res.maekawa_violations <= 2

    # Standard compiled parametric origami remains flat-foldable
    compiled = compile_steps(ParametricOrigamiConfig())
    ok_res = validate_crease_pattern_physics(compiled, paper_gsm=80.0)
    assert ok_res.flat_foldable_ok is True
    assert ok_res.maekawa_violations == 0


# --- Consolidated from test_audit_t07_a4_sheet.py ---

def test_t07_eu03_gusset_mv_polarity_and_badge_sync() -> None:
    """EU-03: Gusset crease must keep its compiler M/V polarity and get a dedicated badge separate from elevon."""
    wing_neg = ParametricWingSpec(elevon_left_deg=-5.0, elevon_right_deg=-5.0, winglet_angle_deg=70.0)
    cfg = ParametricOrigamiConfig(wing=wing_neg)
    macro_steps, fold_steps = compile_macro_steps(cfg)

    badge_map = build_dynamic_badge_map(fold_steps)
    assert "elevon" in badge_map

    # Even if step_mountain disagrees with elevon sign, gusset polarity must NOT be overwritten
    is_mtn_true, badge_g, _ = resolve_step_crease_style("elevon_gusset_l", True, wing_neg, badge_map)
    is_mtn_false, _, _ = resolve_step_crease_style("elevon_gusset_l", False, wing_neg, badge_map)
    assert is_mtn_true is True
    assert is_mtn_false is False
    assert badge_g == badge_map["elevon"]

    # Negative symmetric elevon -> keel-side gusset description (not winglet-tip)
    g_macro = [m for m in macro_steps if m.name == "elevon_gusset_fold"][0]
    assert "キール側" in g_macro.desc
    assert "ウィングレット" not in g_macro.desc

    # Asymmetric elevon -> both L/R sides described
    cfg_asym = ParametricOrigamiConfig(
        wing=ParametricWingSpec(elevon_left_deg=5.0, elevon_right_deg=-5.0, winglet_angle_deg=70.0)
    )
    macro_asym, _ = compile_macro_steps(cfg_asym)
    g_asym = [m for m in macro_asym if m.name == "elevon_gusset_fold"][0]
    assert g_asym.fold_type == "asymmetric"
    assert "左" in g_asym.desc and "右" in g_asym.desc


def test_t07_w03_clip_nose_crease_segment_respects_endpoints_and_keel_offset() -> None:
    """W-03: _clip_nose_crease_segment must not extend short segments and must respect keel_offset_u."""
    p0, p1 = (0.20, 0.80), (0.40, 0.90)
    q0, q1 = _clip_nose_crease_segment(p0, p1, is_left=True, nose_length_ratio=0.45, keel_offset_u=0.50)
    assert q0 == pytest.approx(p0, abs=1e-9)
    assert q1 == pytest.approx(p1, abs=1e-9)

    # Off-center keel_offset_u=0.54 clips right-side segment at u_min=0.54
    r0, r1 = _clip_nose_crease_segment((0.50, 0.85), (0.80, 0.85), is_left=False, nose_length_ratio=0.45, keel_offset_u=0.54)
    assert r0[0] == pytest.approx(0.54, abs=1e-9)
    assert r1[0] == pytest.approx(0.80, abs=1e-9)


# --- Consolidated from test_audit_t08a_cli_surrogate.py ---

def test_t08a_surrogate_feasibility_cache_bit_exact() -> None:
    """S-09: Cached (Xf, yf) produces bit-identical P(feasible|x) and invalidates cleanly on observe()."""
    m = RBFSurrogateModel(max_samples=64)
    for i in range(40):
        cfg = ParametricOrigamiConfig(
            wing=ParametricWingSpec(elevon_left_deg=-4.0 + 0.2 * i, elevon_right_deg=-4.0 + 0.2 * i)
        )
        m.observe(cfg, score=float(i), feasible=(i % 3 != 0))
    queries = [
        ParametricOrigamiConfig(wing=ParametricWingSpec(elevon_left_deg=-1.0 + 0.5 * j, elevon_right_deg=-1.0 + 0.5 * j))
        for j in range(8)
    ]
    xq = np.stack([extract_config_features(c, include_extended=True) for c in queries], axis=0)
    p1 = m.predict_feasibility(queries, _xq=xq)
    p2 = m.predict_feasibility(queries, _xq=xq)
    assert np.array_equal(p1, p2)

    # New observation must invalidate cache and update predictions
    m.observe(queries[0], score=0.0, feasible=False)
    p3 = m.predict_feasibility(queries, _xq=xq)
    assert p3[0] < p1[0]


def test_t08a_cli_bootstrap_records_infeasible_samples() -> None:
    """S-05/VN-02: _bootstrap_random_population must pass feasible=bool(b.valid) and record Tier-0 failures."""
    archive = MAPElitesGridArchive(bins=(4, 4, 4))
    bench = DeterministicFlightBenchmark(duration_s=0.5, dt=0.005, device="cpu")
    engine = MAPElitesEngine(archive=archive, benchmark=bench, adapter=OrigamiAdapter(), seed=7)
    observed: list[tuple[float, bool]] = []
    orig_obs = engine.surrogate.observe

    def _spy(cfg: ParametricOrigamiConfig, score: float, feasible: bool = True) -> None:
        observed.append((score, feasible))
        orig_obs(cfg, score, feasible=feasible)

    engine.surrogate.observe = _spy  # type: ignore[method-assign]
    with patch("milcy.cli.validate_tier0", return_value=(False, ["forced_tier0_fail"])):
        _bootstrap_random_population(engine, count=2)
    assert len(observed) > 0
    assert all(feas is False and sc == 0.0 for sc, feas in observed)


def test_t08a_cli_shortlist_drops_invalid_stage25_elites(tmp_path) -> None:
    """W-02/ATK-W-5: If Stage 2.5 high-fidelity rejects all shortlisted elites, top_results must not export invalid elites."""
    bad_metric = EvaluationMetric(speed_mps=6.0, flight_time_s=0.0, max_ld_ratio=0.0, stability=0.0, distance_m=0.0, steady_glide_fraction=0.0, max_altitude_m=0.0, landed=False, diverged=False, status="crashed", crashed=True)
    bad_hf = FlightBenchmarkResult(low_speed=bad_metric, mid_speed=bad_metric, composite_score=0.0, valid=False, rejection_reason="forced_hf_fail")
    with patch.object(DeterministicFlightBenchmark, "evaluate_high_fidelity", return_value=bad_hf):
        res = run_pipeline(
            iterations=2,
            seed=42,
            output_dir=str(tmp_path),
            top_k=2,
            trim_iterations=0,
            bootstrap_count=2,
            mcts_iterations=4,
            device="cpu",
        )
    assert res["top_results"] == []


# --- Consolidated from test_audit_t08b_trim.py ---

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


# --- Consolidated from test_audit_t09_stats_tools.py ---

def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(CSV_FIELDNAMES))
        w.writeheader()
        for r in rows:
            full = {k: "" for k in CSV_FIELDNAMES}
            full.update({k: str(v) for k, v in r.items()})
            w.writerow(full)


def test_t09_s02_sim_to_real_rejects_negative_distance_and_non_positive_height_or_time(tmp_path: Path) -> None:
    """S-02: analyze_trials must reject negative distances and non-positive launch height / flight time."""
    base = [
        {"design_id": "d1", "trial_idx": 1, "launch_speed_class": "low_6ms", "sim_distance_m": 5.0, "measured_distance_m": 4.8, "launch_height_m": 1.5, "flight_time_s": 1.2},
        {"design_id": "d2", "trial_idx": 1, "launch_speed_class": "low_6ms", "sim_distance_m": 8.0, "measured_distance_m": 7.5, "launch_height_m": 1.5, "flight_time_s": 1.8},
    ]
    for mut in [
        {"measured_distance_m": -1.0},
        {"sim_distance_m": -2.0},
        {"launch_height_m": 0.0},
        {"flight_time_s": 0.0},
    ]:
        rows = [dict(base[0], **mut), dict(base[1])]
        p = tmp_path / "bad.csv"
        _write_csv(p, rows)
        with pytest.raises(ValueError):
            analyze_trials(p, bootstrap=50, seed=42)


def test_t09_s02_sim_to_real_markdown_includes_stratified_spearman_and_power_warning(tmp_path: Path) -> None:
    """ATK-W-4: Markdown report must include speed-stratified Spearman and low-N power warning."""
    rows = [
        {"design_id": "d1", "trial_idx": 1, "launch_speed_class": "low_6ms", "sim_distance_m": 5.0, "measured_distance_m": 4.5, "launch_height_m": 1.5},
        {"design_id": "d2", "trial_idx": 1, "launch_speed_class": "low_6ms", "sim_distance_m": 7.0, "measured_distance_m": 6.5, "launch_height_m": 1.5},
        {"design_id": "d1", "trial_idx": 1, "launch_speed_class": "mid_10ms", "sim_distance_m": 10.0, "measured_distance_m": 9.2, "launch_height_m": 1.5},
        {"design_id": "d2", "trial_idx": 1, "launch_speed_class": "mid_10ms", "sim_distance_m": 13.0, "measured_distance_m": 12.1, "launch_height_m": 1.5},
    ]
    csv_p = tmp_path / "multi.csv"
    md_p = tmp_path / "report.md"
    _write_csv(csv_p, rows)
    analyze_trials(csv_p, output_md=md_p, bootstrap=50, seed=42)
    md = md_p.read_text(encoding="utf-8")
    assert "Speed-Stratified Within-Stratum Spearman" in md
    assert "Statistical Power Warning" in md


def test_t09_s03_paper_benchmarks_markdown_includes_holm_wilcoxon_cliffs_and_power_warning(tmp_path: Path) -> None:
    """S-03: run_paper_benchmarks Markdown report must expose Holm-Bonferroni, Wilcoxon, Cliff's delta, and low-seed warning."""
    run_paper_benchmarks(
        seeds=(42, 43),
        iterations=2,
        bootstrap_count=2,
        mcts_iterations=4,
        batch_size=2,
        duration_s=1.0,
        variants=("full_milcy", "random_search"),
        output_dir=tmp_path,
    )
    md = (tmp_path / "paper_benchmarks.md").read_text(encoding="utf-8")
    assert "Holm-Adj MW p" in md
    assert "Paired Wilcoxon p" in md
    assert "Cliff's delta" in md
    assert "Low-Seed Power Warning" in md


# --- Consolidated from test_audit_t10_cfd_tools.py ---

def test_t10_p04_parse_openfoam_variable_dt_trapezoidal_mean(tmp_path: Path) -> None:
    """P-04: Non-uniform dt samples (pimpleFoam adjustTimeStep) must be time-weighted via trapezoidal integration."""
    dat = tmp_path / "coefficient.dat"
    # Time interval [0.0, 1.0]: 10 clustered tiny steps near t=0 with Cl=0.0, then 1 long step [0.09, 1.0] with Cl=1.0
    # Arithmetic mean would be biased ~0.18; trapezoidal time-weighted mean is ~0.955.
    lines = ["# Time Cd Cs Cl CmRoll CmPitch CmYaw"]
    for i in range(9):
        t = 0.01 * i
        lines.append(f"{t:.4f} 0.05 0.0 0.0 0.0 0.0 0.0")
    lines.append("0.0900 0.05 0.0 1.0 0.0 0.0 0.0")
    lines.append("1.0000 0.05 0.0 1.0 0.0 0.0 0.0")
    dat.write_text("\n".join(lines) + "\n", encoding="utf-8")

    res = parse_openfoam_force_coeffs(dat, tail_fraction=1.0)
    # Exact trapezoidal integral on [0, 1.0]: 0 on [0,0.08], 0.5*1.0*0.01=0.005 on [0.08,0.09], 1.0*0.91=0.91 on [0.09,1.0] -> 0.915
    assert res["cl"] == pytest.approx(0.915, abs=1e-6)


def test_t10_p04_duplicate_or_non_monotonic_time_falls_back_safely(tmp_path: Path) -> None:
    """P-04: Duplicate or non-monotonic timestamps must not divide by zero or return NaN."""
    dat = tmp_path / "dup.dat"
    dat.write_text(
        "# Time Cd Cs Cl CmRoll CmPitch CmYaw\n"
        "1.0 0.04 0.0 0.2 0.0 0.0 0.0\n"
        "1.0 0.06 0.0 0.4 0.0 0.0 0.0\n",
        encoding="utf-8",
    )
    res = parse_openfoam_force_coeffs(dat, tail_fraction=1.0)
    assert res["cd"] == pytest.approx(0.05, abs=1e-9)
    assert res["cl"] == pytest.approx(0.30, abs=1e-9)


def test_t10_w01_p05_verify_elites_decimal_alpha_dirs_do_not_collide(tmp_path: Path) -> None:
    """W-01 + P-05: Decimal alphas (2.4 vs 2.5) must create distinct directories and propagate ref_chord/ref_span."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="t10_elite")
    summary_p = tmp_path / "summary.json"
    summary_p.write_text(
        json.dumps({"top_results": [{"candidate_id": "t10_elite", "config": cand.config.to_dict()}]}),
        encoding="utf-8",
    )
    out = prepare_and_audit_elites(
        summary_json=summary_p,
        cfd_root=tmp_path / "cfd",
        top_k=1,
        speeds_mps=[8.0],
        alphas_deg=[2.4, 2.5],
    )
    case_dirs = [c["case_dir"] for c in out["elites"][0]["cases"]]
    assert len(set(case_dirs)) == 2


# --- Consolidated from test_audit_t11_doc_calibration_parity.py ---

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_t11_p02_p03_divergent_cd_gci_is_null_and_doc_discloses_limitations() -> None:
    """P-02/P-03/ATK-W-6: Divergent C_D (R >= 1) must have null GCI in JSON and honest disclosure in paper doc."""
    vv = json.loads((REPO_ROOT / "docs" / "data" / "cfd_vv_report.json").read_text(encoding="utf-8"))
    cd_asme = vv["gci_asme_summary"]["cd"]
    assert cd_asme["convergence_type"] == "divergent"
    assert cd_asme["R"] >= 1.0
    assert cd_asme["gci_fine_pct"] is None
    assert cd_asme["extrapolated_fine"] is None

    doc = (REPO_ROOT / "docs" / "PAPER_VERIFICATION_AND_LIMITATIONS.md").read_text(encoding="utf-8")
    assert "9.6986%" not in doc
    assert "cv_ld_spearman_rho = 0.818" in doc
    assert "nutLowReWallFunction" in doc
    assert "MCTS" in doc
    assert "R^2 = -0.22" in doc


def test_t11_p01_refit_guards_mixed_geometry_overwrite(tmp_path: Path) -> None:
    """P-01: refit_from_openfoam_report must block writing production config when recorded AR drifts from current geometry."""
    cal_report = json.loads((REPO_ROOT / "docs" / "data" / "openfoam_calibration_report.json").read_text(encoding="utf-8"))
    # Mutate one case's AR to simulate mixed-geometry drift
    cal_report["cases"][0]["ar"] = float(cal_report["cases"][0]["ar"]) + 0.50
    fake_report = tmp_path / "mixed_report.json"
    fake_report.write_text(json.dumps(cal_report), encoding="utf-8")

    with pytest.raises(ValueError, match="Mixed-geometry drift"):
        refit_from_openfoam_report(fake_report, write_config=True)


# --- Consolidated from test_audit_t12_elastica_regression.py ---

def test_t12_f05_elastica_true_large_deflection_dead_load_regimes() -> None:
    """F-05: True high-lambda dead loads (lambda=500 and lambda=2000) must produce real large deflection (not tautological ~0)."""
    L = 0.10
    z500, y500, th500 = elastica_cantilever_tip(
        semispan_m=L, uniform_line_load_npm=500.0, ei_nm2=1.0e-3, follower_load=False
    )
    z2000, y2000, th2000 = elastica_cantilever_tip(
        semispan_m=L, uniform_line_load_npm=20.0, ei_nm2=1.0e-5, follower_load=False
    )
    z_inf, y_inf, th_inf = elastica_cantilever_tip(
        semispan_m=L, uniform_line_load_npm=float("inf"), ei_nm2=1.0e-4, follower_load=False
    )

    for z, y, th in ((z500, y500, th500), (z2000, y2000, th2000), (z_inf, y_inf, th_inf)):
        assert all(math.isfinite(v) for v in (z, y, th))
        assert z >= 0.0
        assert math.hypot(z, y) <= L + 1.0e-6

    # Genuine large deflection: tip rises well above 0.5*L and higher lambda bends further
    assert y500 > 0.70 * L
    assert y2000 >= y500 - 1.0e-6
    assert th500 > 1.0  # > ~57 deg tip rotation
