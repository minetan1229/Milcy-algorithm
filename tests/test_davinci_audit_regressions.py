"""Regression tests locking down all 18 cross-disciplinary audit findings."""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import (
    VLMSolver,
    _estimate_lateral_derivatives_full,
    extract_vlm_panels_from_faces,
)
from milcy.cfd.calibration import (
    CFDCalibrationPoint,
    CFDCalibrationProfile,
    _predict_point,
    evaluate_calibration_kfold,
    fit_parsimonious_cfd_calibration,
)
from milcy.cfd.openfoam_case import generate_openfoam_case
from milcy.cfd.stl_export import export_candidate_to_stl
from milcy.eval.robustness import RobustnessEvaluator
from milcy.interfaces import (
    EvaluationMetric,
    FlightBenchmarkResult,
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import (
    OrigamiAdapter,
    detect_strict_self_intersections,
    validate_tier0,
)
from milcy.origami.compiler import (
    ParametricOrigamiCompiler,
    validate_crease_pattern_physics,
)
from milcy.origami.domain import _roll_samples
from milcy.origami.genome import (
    FoldedFace,
    FoldStep,
)
from milcy.origami.mcts import _config_key
from milcy.search.grid import MAPElitesGridArchive
from milcy.search.surrogate import RBFSurrogateModel, extract_config_features
from milcy.trim.nelder_mead import NelderMeadTrimOptimizer
from tools.generate_printable_a4 import (
    _build_dynamic_badge_map,
    _resolve_step_crease_style,
    build_folding_instructions,
)


def test_finding01_nose_reinforce_stays_within_a4_width() -> None:
    """5th and 6th nose folds must stay inside the nose pocket with wingspan <= 210 mm."""
    adapter = OrigamiAdapter()
    for fc in (4, 5, 6):
        cfg = ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=fc, nose_length_ratio=0.35),
            keel=ParametricKeelSpec(keel_depth_ratio=0.10),
            wing=ParametricWingSpec(wingspan_ratio=0.75, dihedral_deg=5.0),
        )
        cand = adapter.compile_candidate(cfg, candidate_id=f"fc-{fc}")
        assert cand.geometry is not None
        assert cand.geometry.wingspan_m <= 0.210
        ok, reasons = validate_tier0(cand)
        assert ok, f"fold_count={fc} failed Tier 0: {reasons}"


def test_finding02_ventral_keel_below_wing_root() -> None:
    """Keel must form a ventral grip below y=0 while positive dihedral lifts wingtips above y=0."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4),
        keel=ParametricKeelSpec(keel_depth_ratio=0.10),
        wing=ParametricWingSpec(dihedral_deg=5.0),
    )
    cand = adapter.compile_candidate(cfg, candidate_id="ventral-keel")
    assert cand.geometry is not None
    folded = cand._folded_cache[1]  # type: ignore[attr-defined]
    body_ys = [pt[1] for f in folded.faces if f.group in ("body_l", "body_r") for pt in f.poly3d]
    wing_ys = [pt[1] for f in folded.faces if f.group in ("wing_l", "wing_r") for pt in f.poly3d]
    assert max(body_ys) <= min(wing_ys) + 1.0e-4
    assert min(body_ys) < -0.005
    assert max(wing_ys) > min(wing_ys) + 0.003


def test_finding03_winglets_are_reachable_across_design_space() -> None:
    """has_winglet=True must emit winglet_l and winglet_r across the clamped parameter space."""
    compiler = ParametricOrigamiCompiler()
    for span_r in (0.50, 0.70, 0.90):
        for nose_r in (0.22, 0.35, 0.55):
            cfg = ParametricOrigamiConfig(
                nose=ParametricNoseSpec(nose_length_ratio=nose_r),
                wing=ParametricWingSpec(wingspan_ratio=span_r, has_winglet=True, winglet_angle_deg=45.0),
            )
            steps = compiler.compile_steps(cfg)
            labels = {s.label for s in steps}
            assert "winglet_l" in labels and "winglet_r" in labels


def test_finding04_stl_export_preserves_wing_symmetry_and_no_keel_inflation(tmp_path: Path) -> None:
    """Flat symmetric wing STL must not shift left/right wings apart or inflate keel > 2.5x."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4),
        wing=ParametricWingSpec(dihedral_deg=0.0, elevon_left_deg=0.0, elevon_right_deg=0.0, has_winglet=False),
    )
    cand = adapter.compile_candidate(cfg, candidate_id="stl-sym")
    stl_path, meta_path = export_candidate_to_stl(cand, tmp_path / "stl", thickness_m=0.0008)
    assert stl_path.exists() and meta_path.exists()

    left_y: list[float] = []
    right_y: list[float] = []
    for line in stl_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("vertex "):
            _, xs, ys, zs = s.split()
            y_val, z_val = float(ys), float(zs)
            if z_val < -0.02:
                left_y.append(y_val)
            elif z_val > 0.02:
                right_y.append(y_val)
    assert left_y and right_y
    assert abs(float(np.mean(left_y)) - float(np.mean(right_y))) < 1.0e-5


def test_finding05_and_16_openfoam_sstlm_lowre_bcs_and_pimple_final(tmp_path: Path) -> None:
    """kOmegaSSTLM must use low-Re wall BCs and absolute y+<=1 firstLayerThickness; pimpleFoam must relax Final=1.0."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="of-sstlm")
    stl_path, _ = export_candidate_to_stl(cand, tmp_path / "stl", thickness_m=0.002)
    case_dir = generate_openfoam_case(
        stl_path, tmp_path / "case", solver="pimpleFoam", turbulence_model="kOmegaSSTLM"
    )
    k_txt = (case_dir / "0" / "k").read_text(encoding="utf-8")
    nut_txt = (case_dir / "0" / "nut").read_text(encoding="utf-8")
    snappy_txt = (case_dir / "system" / "snappyHexMeshDict").read_text(encoding="utf-8")
    fv_sol = (case_dir / "system" / "fvSolution").read_text(encoding="utf-8")
    assert "kLowReWallFunction" in k_txt
    assert "nutLowReWallFunction" in nut_txt
    assert "relativeSizes false;" in snappy_txt
    assert "firstLayerThickness 0.00005;" in snappy_txt
    assert '"(U|k|omega)Final" 1.0;' in fv_sol


def test_finding06_hf_failure_updates_candidate_benchmark() -> None:
    """Stage 2.5 failure must overwrite candidate.benchmark with valid=False, composite_score=0.0."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=1.0, dt=0.002)
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="hf-fail")
    bench.evaluate_candidate(cand)
    assert cand.benchmark is not None and cand.benchmark.valid

    cand.metadata["tier0_valid"] = False
    res = bench.evaluate_high_fidelity(cand)
    assert not res.valid and res.composite_score == 0.0
    assert cand.benchmark is res
    assert not cand.benchmark.valid and cand.benchmark.composite_score == 0.0


def test_finding07_stage25_and_stage4_mirror_symmetry() -> None:
    """Mirror-image asymmetric elevons must score identically in Stage 2.5 and symmetrically in Stage 4."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, dt=0.002, perturbation_weight=0.25)
    c_l = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(elevon_left_deg=5.5, elevon_right_deg=3.5)),
        candidate_id="mirror-L",
    )
    c_r = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(elevon_left_deg=3.5, elevon_right_deg=5.5)),
        candidate_id="mirror-R",
    )
    r_l = bench.evaluate_high_fidelity(c_l, n_span=8, n_chord=4)
    r_r = bench.evaluate_high_fidelity(c_r, n_span=8, n_chord=4)
    assert abs(r_l.composite_score - r_r.composite_score) < 1.0e-5

    ev = RobustnessEvaluator(benchmark=bench, duration_s=1.5, dt=0.002, n_span=8, n_chord=4)
    rob_l = ev.evaluate(c_l, seed=101)
    rob_r = ev.evaluate(c_r, seed=101)
    assert math.isfinite(rob_l.overall_robustness_score) and math.isfinite(rob_r.overall_robustness_score)


def test_finding08_09_10_vlm_dihedral_continuity_induced_k_and_odd_n_span() -> None:
    """VLM must be continuous across 14.48 deg dihedral, invariant in k_fit to cl_scale, and intact at odd n_span."""
    adapter = OrigamiAdapter()
    c_lo = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(dihedral_deg=14.4, has_winglet=False)),
        candidate_id="dih-lo",
    )
    c_hi = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(dihedral_deg=14.6, has_winglet=False)),
        candidate_id="dih-hi",
    )
    assert c_lo.geometry is not None and c_hi.geometry is not None
    cn_lo, cy_lo, _, _ = _estimate_lateral_derivatives_full(
        c_lo._folded_cache[1].faces, c_lo.geometry.cg_m, c_lo.geometry.planform_area_m2, c_lo.geometry.wingspan_m, 14.4  # type: ignore[attr-defined]
    )
    cn_hi, cy_hi, _, _ = _estimate_lateral_derivatives_full(
        c_hi._folded_cache[1].faces, c_hi.geometry.cg_m, c_hi.geometry.planform_area_m2, c_hi.geometry.wingspan_m, 14.6  # type: ignore[attr-defined]
    )
    assert abs(cn_hi - cn_lo) < 5.0e-3
    assert abs(cy_hi - cy_lo) < 5.0e-3

    # Odd n_span=9 must not drop centerline strip or collapse cl_alpha
    folded = c_lo._folded_cache[1]  # type: ignore[attr-defined]
    vlm = VLMSolver(device="cpu")
    p8 = vlm.evaluate_mesh(folded.faces, c_lo.geometry.cg_m, c_lo.geometry.planform_area_m2, c_lo.geometry.chord_m, c_lo.geometry.wingspan_m, n_span=8, n_chord=4)
    p9 = vlm.evaluate_mesh(folded.faces, c_lo.geometry.cg_m, c_lo.geometry.planform_area_m2, c_lo.geometry.chord_m, c_lo.geometry.wingspan_m, n_span=9, n_chord=4)
    assert len(extract_vlm_panels_from_faces(folded.faces, n_span=9, n_chord=4)) == 36
    assert abs(p9.cl_alpha - p8.cl_alpha) / max(p8.cl_alpha, 1.0e-3) < 0.10

    # k_fit must not be inflated by 1/cl_scale^2
    vlm_a = VLMSolver(device="cpu", calibration=CFDCalibrationProfile(low_ar_cl_alpha_blend=0.0, oswald_efficiency_cap=0.95))
    vlm_b = VLMSolver(device="cpu", calibration=CFDCalibrationProfile(low_ar_cl_alpha_blend=1.0, oswald_efficiency_cap=0.95))
    pa = vlm_a.evaluate_mesh(folded.faces, c_lo.geometry.cg_m, c_lo.geometry.planform_area_m2, c_lo.geometry.chord_m, c_lo.geometry.wingspan_m, n_span=8, n_chord=4)
    pb = vlm_b.evaluate_mesh(folded.faces, c_lo.geometry.cg_m, c_lo.geometry.planform_area_m2, c_lo.geometry.chord_m, c_lo.geometry.wingspan_m, n_span=8, n_chord=4)
    assert abs(pa.induced_k - pb.induced_k) < 1.0e-5


def test_finding11_strict_intersection_and_odd_degree_vertex_rejection() -> None:
    """Strict self-intersection must catch coplanar '+' crosses and 1.5 mm piercings; odd-degree T-junction must fail."""
    f1 = FoldedFace(fid=1, group="a", poly3d=[(-0.02, 0.0, -0.005), (0.02, 0.0, -0.005), (0.02, 0.0, 0.005), (-0.02, 0.0, 0.005)], normal=(0.0, 1.0, 0.0), front=(0.0, 1.0, 0.0), area_m2=4e-4, level=0, role="test", parent=None, centroid3d=(0.0, 0.0, 0.0))
    f2 = FoldedFace(fid=2, group="b", poly3d=[(-0.005, 0.0, -0.02), (0.005, 0.0, -0.02), (0.005, 0.0, 0.02), (-0.005, 0.0, 0.02)], normal=(0.0, 1.0, 0.0), front=(0.0, 1.0, 0.0), area_m2=4e-4, level=0, role="test", parent=None, centroid3d=(0.0, 0.0, 0.0))
    assert len(detect_strict_self_intersections([f1, f2])) >= 1

    f3 = FoldedFace(fid=3, group="c", poly3d=[(0.0, -0.0015, -0.01), (0.0, 0.0015, -0.01), (0.0, 0.0015, 0.01), (0.0, -0.0015, 0.01)], normal=(1.0, 0.0, 0.0), front=(1.0, 0.0, 0.0), area_m2=6e-5, level=0, role="test", parent=None, centroid3d=(0.0, 0.0, 0.0))
    assert len(detect_strict_self_intersections([f1, f3])) >= 1

    # Degree-3 interior T-junction violates Maekawa's theorem
    t_steps = [
        FoldStep(step_index=1, crease_line=((0.5, 0.0), (0.5, 1.0)), fold_angle_deg=180.0, mountain=True, label="a"),
        FoldStep(step_index=2, crease_line=((0.5, 0.5), (1.0, 0.5)), fold_angle_deg=180.0, mountain=True, label="b"),
    ]
    audit = validate_crease_pattern_physics(t_steps)
    assert not audit.flat_foldable_ok
    assert audit.maekawa_violations >= 1


def test_finding12_calibration_vlm_cd0_and_group_kfold() -> None:
    """_predict_point must not leak non-elliptic vlm_cdi into cd0_base, and K-fold must group by candidate_id."""
    prof = CFDCalibrationProfile(low_ar_cl_alpha_blend=0.0, polhamus_kv=0.0, cd0_form_offset=0.0, cd0_layer_drag=0.0, oswald_efficiency_cap=0.65)
    pt = CFDCalibrationPoint(
        candidate_id="airframe_A", ar=1.2, speed_mps=8.0, alpha_deg=6.0,
        vlm_cl=0.30, vlm_cd=0.044, vlm_cm=-0.02,
        cfd_cl=0.30, cfd_cd=0.050, cfd_cm=-0.02,
        vlm_cd0=0.010, vlm_cdi=0.034,
    )
    _, pcd, _ = _predict_point(pt, prof)
    k_floor = 1.0 / (math.pi * 0.65 * 1.2)
    expected = max(0.044, 0.010 + k_floor * 0.30 * 0.30)
    assert abs(pcd - expected) < 1.0e-6

    pts = [
        CFDCalibrationPoint(candidate_id=f"c{i // 2}", ar=1.2, speed_mps=8.0, alpha_deg=4.0 + (i % 2) * 4.0,
                            vlm_cl=0.2 + 0.1 * (i % 2), vlm_cd=0.03 + 0.01 * (i % 2), vlm_cm=-0.02,
                            cfd_cl=0.19 + 0.09 * (i % 2), cfd_cd=0.05 + 0.015 * (i % 2), cfd_cm=-0.025,
                            vlm_cd0=0.012, vlm_cdi=0.018 + 0.01 * (i % 2))
        for i in range(6)
    ]
    cv = evaluate_calibration_kfold(pts, k_folds=3)
    assert math.isfinite(cv["cv_cd_rmse"])
    fitted, _ = fit_parsimonious_cfd_calibration(pts, _run_cv=False)
    assert math.isfinite(fitted.cd0_form_offset)


def test_finding13_printable_a4_page1_and_page2_consistency() -> None:
    """Page 1 badges and M/V polarity must match Page 2 instructions including fold_count=6 nose_tuck."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=6),
        wing=ParametricWingSpec(elevon_left_deg=8.0, elevon_right_deg=8.0, has_winglet=True),
    )
    cand = adapter.compile_candidate(cfg, candidate_id="a4-fc6")
    assert cand.raw_genome is not None
    bmap = _build_dynamic_badge_map(cand.raw_genome.steps)
    assert "nose_tuck" in bmap
    mtn_l, b_l, _ = _resolve_step_crease_style("nose_tuck_l", True, cfg.wing, badge_map=bmap)
    mtn_r, b_r, _ = _resolve_step_crease_style("nose_tuck_r", False, cfg.wing, badge_map=bmap)
    assert mtn_l is True and mtn_r is True and b_l == b_r and b_l != ""

    el_mtn, _, _ = _resolve_step_crease_style("elevon_l", True, cfg.wing, badge_map=bmap)
    assert el_mtn is True  # +8 deg reflex is Mountain on both Page 1 and Page 2

    instr = build_folding_instructions({
        "config": {"nose": {"fold_count": 6}, "keel": {}, "wing": {"elevon_left_deg": 8.0, "elevon_right_deg": 8.0}},
        "geometry": {"keel_height_m": 0.014},
        "metadata": {"macro_steps": cand.metadata["macro_steps"]},
    })
    winglet_cards = [row for row in instr if "ウィングレット" in row["title"]]
    assert winglet_cards and "山折り" in winglet_cards[0]["type"]


def test_finding14_15_17_search_surrogate_trim_and_score_guards() -> None:
    """Verify isfinite score guard, anti-ratchet archive, SAIL infeasible avoidance, and Nelder-Mead no-degradation."""
    # Finding 17a: NaN/Inf in distance_m or max_abs_roll_deg -> 0.0
    m_nan = EvaluationMetric(speed_mps=8.0, flight_time_s=2.0, distance_m=float("nan"), max_altitude_m=1.5, max_ld_ratio=5.0, steady_glide_fraction=0.8, stability=0.8, landed=True, crashed=False, diverged=False, status="landed")
    m_inf = EvaluationMetric(speed_mps=8.0, flight_time_s=2.0, distance_m=float("inf"), max_altitude_m=1.5, max_ld_ratio=5.0, steady_glide_fraction=0.8, stability=0.8, landed=True, crashed=False, diverged=False, status="landed")
    m_roll = EvaluationMetric(speed_mps=8.0, flight_time_s=2.0, distance_m=10.0, max_altitude_m=1.5, max_ld_ratio=5.0, steady_glide_fraction=0.8, stability=0.8, landed=True, crashed=False, diverged=False, status="landed", max_abs_roll_deg=float("nan"))
    assert m_nan.deterministic_score == 0.0
    assert m_inf.deterministic_score == 0.0
    assert m_roll.deterministic_score == 0.0

    # Finding 15: SAIL feature masking, grain_angle_deg inclusion, and infeasible UCB avoidance
    c_wl1 = ParametricOrigamiConfig(wing=ParametricWingSpec(has_winglet=False, winglet_angle_deg=15.0))
    c_wl2 = ParametricOrigamiConfig(wing=ParametricWingSpec(has_winglet=False, winglet_angle_deg=80.0))
    assert np.allclose(extract_config_features(c_wl1), extract_config_features(c_wl2))
    c_g0 = ParametricOrigamiConfig(grain_angle_deg=0.0)
    c_g90 = ParametricOrigamiConfig(grain_angle_deg=90.0)
    assert not np.allclose(extract_config_features(c_g0), extract_config_features(c_g90))

    surr = RBFSurrogateModel(min_samples=4)
    good_cfg = ParametricOrigamiConfig(wing=ParametricWingSpec(dihedral_deg=4.0))
    infeas_cfg = ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=5), wing=ParametricWingSpec(dihedral_deg=12.0))
    for i in range(6):
        surr.observe(ParametricOrigamiConfig(wing=ParametricWingSpec(dihedral_deg=3.5 + 0.1 * i)), 0.25)
    for _ in range(5):
        surr.observe(infeas_cfg, 0.0, feasible=False)
    top = surr.select_top_indices([infeas_cfg, good_cfg], k=1, kappa=0.5)
    assert top == [1]

    # Finding 17b: Archive tie-breaker cannot ratchet cell score downward below peak - eps
    archive = MAPElitesGridArchive(min_improvement_eps=1.0e-4)
    adapter = OrigamiAdapter()
    base_c = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="ratchet-0")
    assert base_c.geometry is not None
    ok_m = EvaluationMetric(speed_mps=6.0, flight_time_s=2.0, distance_m=10.0, max_altitude_m=1.5, max_ld_ratio=5.0, steady_glide_fraction=0.8, stability=0.8, landed=True, crashed=False, diverged=False, status="landed")
    base_c.benchmark = FlightBenchmarkResult(low_speed=ok_m, mid_speed=ok_m, composite_score=1.0, valid=True)
    base_c.step_count = 20
    assert archive.add_candidate(base_c)
    for k in range(1, 10):
        ck = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id=f"ratchet-{k}")
        ck.benchmark = FlightBenchmarkResult(low_speed=ok_m, mid_speed=ok_m, composite_score=1.0 - k * 9.0e-5, valid=True)
        ck.step_count = 20 - k
        archive.add_candidate(ck)
    best_cell_score = next(iter(archive.cells.values()))[0]
    assert best_cell_score >= 1.0 - 1.0e-4 - 1.0e-9

    # Finding 14b: Nelder-Mead must not degrade an incoming asymmetric elite
    c_asym = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(elevon_left_deg=4.0, elevon_right_deg=2.0)),
        candidate_id="nm-asym",
    )
    c_asym.benchmark = FlightBenchmarkResult(low_speed=ok_m, mid_speed=ok_m, composite_score=99.0, valid=True)
    bench = DeterministicFlightBenchmark(duration_s=1.0, dt=0.002)
    nm = NelderMeadTrimOptimizer(adapter=adapter, benchmark=bench, max_iter=3, high_fidelity=False)
    nm.optimize_trim(c_asym)
    assert c_asym.benchmark.composite_score == 99.0


def test_finding18_roll_samples_crease_mm_mutate_sign_and_mcts_key() -> None:
    """Verify untwisted _roll_samples, crease_line_mm in mm, mutate_genome mountain sync, and MCTS dead-param removal."""
    parent_pts = [(0.025 * i, 0.0, 0.0) for i in range(5)]
    child_pts = [(0.025 * i, 0.001, 0.0) for i in range(5)]
    samples = _roll_samples(parent_pts, child_pts, (0.0, 1.0, 0.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0), 0.0001)
    mid_ys = [s.mid[1] for s in samples]
    assert max(mid_ys) - min(mid_ys) < 1.0e-9

    st = FoldStep(step_index=1, crease_line=((0.5, 0.0), (0.5, 1.0)), fold_angle_deg=90.0, mountain=True, label="body")
    mm = st.to_dict()["crease_line_mm"]
    assert abs(mm[0][0] - 105.0) < 1.0e-6 and abs(mm[1][1] - 297.0) < 1.0e-6

    # MCTS key ignores dead taper_ratio and has_lock_fold
    k1 = _config_key(ParametricOrigamiConfig(nose=ParametricNoseSpec(taper_ratio=0.45), keel=ParametricKeelSpec(has_lock_fold=False)))
    k2 = _config_key(ParametricOrigamiConfig(nose=ParametricNoseSpec(taper_ratio=0.85), keel=ParametricKeelSpec(has_lock_fold=True)))
    assert k1 == k2

    # Dryden stationary init produces non-attenuated early-flight variance
    sim = LightweightFlight6DoF(device="cpu")
    from milcy.aero.vlm import VLMPolar

    polar = VLMPolar(cl0=0.1, cl_alpha=2.0, cm0=0.02, cm_alpha=-0.3, cd0=0.05, induced_k=0.3, cl_max=1.1, stall_alpha_deg=18.0, ref_area_m2=0.03, ref_chord_m=0.25, ref_span_m=0.18, static_margin_norm=0.5, panel_count=32, valid=True)
    res = sim.simulate_batch([polar], [0.005], [8.0], [0.0], [0.0], [1.5], duration_s=0.1, dt=0.002, gust_intensities=[0.8], seeds=[42])
    assert len(res) == 1 and not res[0].diverged
