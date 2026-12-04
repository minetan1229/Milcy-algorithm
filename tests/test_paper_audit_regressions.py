"""Regression tests for the 15 first-principles physics, geometry, CFD, and reproducibility audit fixes."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest

from milcy.aero.aero_model import evaluate_attached_aero
from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.vlm import VLMSolver, extract_vlm_panels_from_faces
from milcy.cfd.calibration import CFDCalibrationPoint, load_calibration_profile, _predict_point
from milcy.cfd.openfoam_case import parse_openfoam_force_coeffs
from milcy.cfd.stl_export import export_candidate_to_stl
from milcy.cli import run_pipeline
from milcy.interfaces import (
    AircraftCandidate,
    BehaviorDescriptor,
    EvaluationMetric,
    FlightBenchmarkResult,
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from milcy.origami.compiler import validate_crease_pattern_physics
from milcy.origami.domain import SHEET_LENGTH_M, SHEET_WIDTH_M, build_pattern_mesh
from milcy.origami.genome import FoldStep, fold_genome
from milcy.origami.kernel_25d import make_reflection_matrix, matvec3
from milcy.origami.layout import compute_origami_layout_params
from milcy.search.engine import MAPElitesEngine
from milcy.search.grid import MAPElitesGridArchive
from milcy.search.surrogate import RBFSurrogateModel
from milcy.trim.nelder_mead import NelderMeadTrimOptimizer


def test_p0_1_calibration_vlm_x_ac_rel_matches_flight_model() -> None:
    """Calibration forward model with vlm_x_ac_rel must agree with aero_model/6DoF vortex Cm."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, nose_length_ratio=0.28, nose_ballast_g=1.2),
        wing=ParametricWingSpec(dihedral_deg=3.5, elevon_left_deg=0.0, elevon_right_deg=0.0),
    )
    cand = adapter.compile_candidate(cfg, candidate_id="cal-xac-check")
    assert cand.geometry is not None
    folded = getattr(cand, "_folded_cache")[1]
    geom = cand.geometry
    s_ref = float(geom.planform_area_m2 or geom.wing_area_m2)
    c_ref = float(geom.chord_m)
    b_ref = float(geom.wingspan_m)
    ar = (b_ref * b_ref) / max(s_ref, 1.0e-4)

    cal = load_calibration_profile()
    raw_vlm = VLMSolver(calibration=replace(cal, low_ar_cl_alpha_blend=1.0, polhamus_kv=0.0, x_ac_shift_c=0.0, cd0_form_offset=0.0, oswald_efficiency_cap=1.0))
    panels = extract_vlm_panels_from_faces(folded.faces, elevon_deg=0.0, n_span=12, n_chord=6)
    aic = raw_vlm._build_aic(panels)
    wake_mat = raw_vlm._build_wake_matrix(panels)

    alphas_ref = [-2.0, 2.0, 6.0, 10.0]
    cls_r, cms_r = [], []
    for a in alphas_ref:
        cl_r, _, cm_r, _, _ = raw_vlm.solve_alpha(panels, aic, a, 8.0, geom.cg_m, s_ref, c_ref, ref_span_m=b_ref, wake_mat=wake_mat)
        cls_r.append(cl_r)
        cms_r.append(cm_r)
    cl_sl, _ = np.polyfit(np.radians(alphas_ref), cls_r, 1)
    cm_sl, _ = np.polyfit(np.radians(alphas_ref), cms_r, 1)
    vlm_x_ac_rel = float(cm_sl / max(float(cl_sl), 0.2))
    assert vlm_x_ac_rel < -0.05

    cl_10, cdi_10, cm_10, _, _ = raw_vlm.solve_alpha(panels, aic, 10.0, 8.0, geom.cg_m, s_ref, c_ref, ref_span_m=b_ref, wake_mat=wake_mat)
    pt = CFDCalibrationPoint(
        candidate_id="cal-xac-check",
        ar=ar,
        speed_mps=8.0,
        alpha_deg=10.0,
        vlm_cl=cl_10,
        vlm_cd=0.02 + cdi_10,
        vlm_cm=cm_10,
        cfd_cl=0.0,
        cfd_cd=0.0,
        cfd_cm=0.0,
        vlm_cd0=0.02,
        vlm_cdi=cdi_10,
        vlm_x_ac_rel=vlm_x_ac_rel,
    )
    _, _, cm_cal_pred = _predict_point(pt, cal)
    # Direct aero_model evaluation at the same calibrated aerodynamic center
    polar = VLMSolver(calibration=cal).evaluate_mesh(
        folded.faces,
        cg_m=geom.cg_m,
        ref_area_m2=s_ref,
        ref_chord_m=c_ref,
        ref_span_m=b_ref,
        speed_mps=8.0,
        elevon_deg=0.0,
        n_span=12,
        n_chord=6,
    )
    _, _, _, cm_flight_pred = evaluate_attached_aero(
        alpha=math.radians(10.0),
        cl_lin=polar.cl0 + polar.cl_alpha * math.radians(10.0),
        cm_lin=polar.cm0 + polar.cm_alpha * math.radians(10.0),
        cd0=polar.cd0,
        induced_k=polar.induced_k,
        polhamus_kv=polar.polhamus_kv,
        x_ac_rel=polar.cm_alpha / max(polar.cl_alpha, 0.2),
        cl_max=polar.cl_max,
    )
    assert abs(cm_cal_pred - cm_flight_pred) < 5.0e-3


def test_p0_2_stl_export_separates_horizontal_coplanar_layers(tmp_path: Path) -> None:
    """Zero-dihedral flat wings must still cluster overlapping coplanar faces and separate layers."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4),
        wing=ParametricWingSpec(dihedral_deg=0.0, elevon_left_deg=0.0, elevon_right_deg=0.0, has_winglet=False),
    )
    cand = adapter.compile_candidate(cfg, candidate_id="flat-stl")
    stl_path, _ = export_candidate_to_stl(cand, tmp_path, thickness_m=0.0005)
    assert stl_path.exists()
    # Parse vertex Y values of horizontal wing shells (|ny| > 0.99)
    ys = []
    lines = stl_path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith("facet normal"):
            ny = abs(float(s.split()[3]))
            if ny > 0.99:
                for k in range(2, 5):
                    vparts = lines[i + k].strip().split()
                    if vparts[0] == "vertex":
                        ys.append(round(float(vparts[2]), 6))
    # Stacked coplanar horizontal faces must span multiple distinct Y planes (> 2 surfaces)
    assert len(set(ys)) > 2


def test_p0_3_domain_mesh_preserves_a4_double_sided_surface_area() -> None:
    """Crease roll samples must align with edge direction so skin area does not inflate."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="skin-area")
    folded = getattr(cand, "_folded_cache")[1]
    mesh = build_pattern_mesh(folded.pattern)
    expected_2x_a4 = 2.0 * SHEET_WIDTH_M * SHEET_LENGTH_M
    assert abs(float(mesh.surface_area()) - expected_2x_a4) / expected_2x_a4 < 0.05


def test_p0_4_validate_crease_pattern_accepts_simple_two_step_cross_fold() -> None:
    """A physical 2-step cross fold (vertical M + horizontal M) has flat UV pattern 3M+1V and must pass."""
    for h_mountain in (True, False):
        steps = [
            FoldStep(step_index=1, crease_line=((0.5, 0.0), (0.5, 1.0)), fold_angle_deg=180.0, mountain=True),
            FoldStep(step_index=2, crease_line=((0.0, 0.5), (1.0, 0.5)), fold_angle_deg=180.0, mountain=h_mountain),
        ]
        res = validate_crease_pattern_physics(steps)
        assert res.flat_foldable_ok is True
        assert res.maekawa_violations == 0
        assert res.kawasaki_max_error_deg < 1.0e-6


def test_p0_5_engine_marks_crashed_and_invalid_flights_infeasible_in_surrogate() -> None:
    """Failed/crashed physical evaluations must be recorded as feasible=False and excluded from score GP."""
    engine = MAPElitesEngine(seed=42, use_surrogate=True, surrogate_min_samples=4)
    cfg_ok = ParametricOrigamiConfig(wing=ParametricWingSpec(dihedral_deg=4.0))
    cfg_crash = ParametricOrigamiConfig(wing=ParametricWingSpec(dihedral_deg=1.0))

    m_ok = EvaluationMetric(
        speed_mps=6.0, flight_time_s=2.0, max_ld_ratio=5.0, steady_glide_fraction=0.8,
        stability=0.8, distance_m=10.0, max_altitude_m=1.5, landed=True, crashed=False,
        diverged=False, status="landed",
    )
    m_crash = EvaluationMetric(
        speed_mps=6.0, flight_time_s=0.3, max_ld_ratio=1.0, steady_glide_fraction=0.1,
        stability=0.1, distance_m=1.0, max_altitude_m=1.5, landed=False, crashed=True,
        diverged=False, status="crashed",
    )
    c_ok = AircraftCandidate(
        candidate_id="ok", config=cfg_ok, step_count=16,
        benchmark=FlightBenchmarkResult(m_ok, m_ok, composite_score=1.2, valid=True),
    )
    c_crash = AircraftCandidate(
        candidate_id="crash", config=cfg_crash, step_count=16,
        benchmark=FlightBenchmarkResult(m_crash, m_crash, composite_score=0.0, valid=False, rejection_reason="crashed"),
    )
    engine._observe_surrogate(c_ok)
    engine._observe_surrogate(c_crash)
    assert len(engine.surrogate._ys) == 1
    assert engine.surrogate._ys[0] == pytest.approx(1.2)
    assert engine.surrogate._feas_ys == [1.0, 0.0]


def test_p0_6_cli_fail_closed_when_all_stage25_candidates_invalid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """If Stage 2.5 invalidates every shortlisted candidate, run_pipeline must export empty top_results."""
    m_fail = EvaluationMetric(
        speed_mps=6.0, flight_time_s=0.0, max_ld_ratio=0.0, steady_glide_fraction=0.0,
        stability=0.0, distance_m=0.0, max_altitude_m=1.5, landed=False, crashed=True,
        diverged=True, status="diverged",
    )

    def _always_fail(self: Any, cand: AircraftCandidate, n_span: int = 12, n_chord: int = 6) -> FlightBenchmarkResult:
        res = FlightBenchmarkResult(m_fail, m_fail, composite_score=0.0, valid=False, rejection_reason="diverged")
        cand.benchmark = res
        return res

    monkeypatch.setattr(DeterministicFlightBenchmark, "evaluate_high_fidelity", _always_fail)
    summary = run_pipeline(
        iterations=2,
        seed=42,
        output_dir=str(tmp_path),
        top_k=2,
        trim_iterations=2,
        bootstrap_count=2,
        mcts_iterations=4,
        device="cpu",
        batch_size=2,
    )
    assert summary["top_results"] == []
    assert list(tmp_path.glob("elite_rank*.json")) == []
    assert summary["batch_size"] == 2
    assert "use_surrogate" in summary


def test_p1_7_nelder_mead_fidelity_switch_and_symmetrization_consistency() -> None:
    """Nelder-Mead must update candidate to 12x6 when p0 is optimal and never discard p0 symmetrization gain."""
    adapter = OrigamiAdapter()

    class _StubBench(DeterministicFlightBenchmark):
        def __init__(self, target_score: float) -> None:
            super().__init__(duration_s=0.5, device="cpu")
            self.target_score = target_score

        def evaluate_high_fidelity(self, candidate: AircraftCandidate, n_span: int = 12, n_chord: int = 6) -> FlightBenchmarkResult:
            # Peak at symmetric p0=(2.0, 3.5), lower elsewhere
            e = 0.5 * (candidate.config.wing.elevon_left_deg + candidate.config.wing.elevon_right_deg)
            d = candidate.config.wing.dihedral_deg
            sc = max(0.05, self.target_score - 0.1 * ((e - 2.0) ** 2 + (d - 3.5) ** 2))
            m = EvaluationMetric(6.0, 1.0, 4.0, 0.8, 0.8, 5.0, 1.5, True, False, False, "landed")
            res = FlightBenchmarkResult(m, m, composite_score=sc, valid=True)
            candidate.benchmark = res
            candidate.metadata["vlm_polar"] = {"high_fidelity_lattice": f"{n_span}x{n_chord}"}
            return res

        def evaluate_candidate(self, candidate: AircraftCandidate) -> FlightBenchmarkResult:
            return self.evaluate_high_fidelity(candidate, n_span=10, n_chord=5)

    # Case A: Stage 2 (10x5, score=0.80) -> Stage 2.5 (12x6, optimal at p0=0.50)
    c_a = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(elevon_left_deg=2.0, elevon_right_deg=2.0, dihedral_deg=3.5)),
        candidate_id="nm-fid-switch",
    )
    m_old = EvaluationMetric(6.0, 1.0, 4.0, 0.8, 0.8, 5.0, 1.5, True, False, False, "landed")
    c_a.benchmark = FlightBenchmarkResult(m_old, m_old, composite_score=0.80, valid=True)
    c_a.metadata["vlm_polar"] = {}
    nm_a = NelderMeadTrimOptimizer(adapter=adapter, benchmark=_StubBench(0.50), max_iter=3, high_fidelity=True)
    res_a = nm_a.optimize_trim(c_a)
    assert c_a.benchmark is not None
    assert c_a.benchmark.composite_score == pytest.approx(0.50, abs=1e-6)
    assert c_a.metadata["vlm_polar"].get("high_fidelity_lattice") == "12x6"
    assert res_a.optimized_score == pytest.approx(0.50, abs=1e-6)
    assert res_a.optimized_score >= res_a.initial_score - 1e-9

    # Case B: same_fidelity=True, asymmetric input (4.0, 0.0) with orig_score=0.55, symmetric p0=(2.0, 3.5) scores 1.50
    c_b = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(elevon_left_deg=4.0, elevon_right_deg=0.0, dihedral_deg=3.5)),
        candidate_id="nm-sym-gain",
    )
    c_b.benchmark = FlightBenchmarkResult(m_old, m_old, composite_score=0.55, valid=True)
    c_b.metadata["vlm_polar"] = {"high_fidelity_lattice": "12x6"}
    nm_b = NelderMeadTrimOptimizer(adapter=adapter, benchmark=_StubBench(1.50), max_iter=3, high_fidelity=True)
    res_b = nm_b.optimize_trim(c_b)
    assert res_b.initial_score == pytest.approx(0.55, abs=1e-6)
    assert res_b.optimized_score == pytest.approx(1.50, abs=1e-6)
    assert c_b.config.wing.elevon_left_deg == pytest.approx(c_b.config.wing.elevon_right_deg, abs=1e-6)


def test_p1_8_and_9_openfoam_parser_wind_to_body_rotation_and_nonuniform_dt(tmp_path: Path) -> None:
    """OpenFOAM parser must invert alpha rotation for CmRoll/CmYaw and use trapezoidal time weighting for variable dt."""
    alpha_deg = 14.0
    ca, sa = math.cos(math.radians(alpha_deg)), math.sin(math.radians(alpha_deg))
    c_ref, b_ref = 0.25, 0.16
    # True body-axis moments normalized by b_ref
    cl_body_true = 0.032
    cn_body_true = -0.018
    # Convert to OpenFOAM c_ref basis and wind-axis projection
    cm_x_c = cl_body_true * (b_ref / c_ref)
    cm_y_c = cn_body_true * (b_ref / c_ref)
    cm_roll_of = -cm_x_c * ca + cm_y_c * sa
    cm_yaw_of = cm_x_c * sa + cm_y_c * ca

    # Non-uniform dt: t=0..0.9 has Cd=0.10 (large dt), t=0.9..1.0 has 10 tiny steps at Cd=0.50
    lines = ["# Time Cd Cs Cl CmRoll CmPitch CmYaw"]
    lines.append(f"0.00 0.10 0.0 0.40 {cm_roll_of:.8f} -0.05 {cm_yaw_of:.8f}")
    lines.append(f"0.90 0.10 0.0 0.40 {cm_roll_of:.8f} -0.05 {cm_yaw_of:.8f}")
    for k in range(1, 11):
        t = 0.90 + 0.01 * k
        lines.append(f"{t:.4f} 0.50 0.0 0.40 {cm_roll_of:.8f} -0.05 {cm_yaw_of:.8f}")
    dat = tmp_path / "coefficient.dat"
    dat.write_text("\n".join(lines) + "\n", encoding="utf-8")

    parsed = parse_openfoam_force_coeffs(
        dat, tail_fraction=1.0, ref_chord_m=c_ref, ref_span_m=b_ref, body_frame_signs=True, alpha_deg=alpha_deg
    )
    assert parsed["cm_roll"] == pytest.approx(cl_body_true, abs=1e-6)
    assert parsed["cm_yaw"] == pytest.approx(cn_body_true, abs=1e-6)
    # Exact trapezoidal time average of Cd on [0, 1]: 0.9*0.10 + 0.005*(0.10+0.50) + 0.09*0.50 = 0.138 (vs naive ~0.433)
    assert parsed["cd"] == pytest.approx(0.138, abs=1e-3)


def test_p1_10_fold6_uv_segment_clip_preserves_direction_and_avoids_self_penetration() -> None:
    """fold_count=6 nose_tuck crease must preserve reflected line angle and stay on z <= 0 without penetration."""
    cfg = ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=6, nose_length_ratio=0.28))
    p = compute_origami_layout_params(cfg)
    m_crn = make_reflection_matrix(
        p.crease_l[0],
        (p.crease_l[1][0] - p.crease_l[0][0], p.crease_l[1][1] - p.crease_l[0][1]),
        SHEET_WIDTH_M,
        SHEET_LENGTH_M,
    )
    raw0 = matvec3(m_crn, (0.46, p.tip_v3, 1.0))[:2]
    raw1 = matvec3(m_crn, (0.49, p.tip_v3, 1.0))[:2]
    expected_ang = math.atan2(raw1[1] - raw0[1], raw1[0] - raw0[0])

    from milcy.origami.compiler import ParametricOrigamiCompiler

    macro_steps, _ = ParametricOrigamiCompiler().compile_macro_steps(cfg)
    tuck_step = next(m for m in macro_steps if m.name == "nose_tuck_fold")
    actual_ang = math.atan2(
        tuck_step.line_p1[1] - tuck_step.line_p0[1],
        tuck_step.line_p1[0] - tuck_step.line_p0[0],
    )
    assert abs(math.sin(actual_ang - expected_ang)) < 1.0e-9
    cand = OrigamiAdapter().compile_candidate(cfg, candidate_id="fc6-tuck-clean")
    assert cand.geometry is not None
    assert cand.geometry.penetrations == 0
    ok, reasons = validate_tier0(cand)
    assert ok, reasons


def test_p1_11_tier0_penetration_ssot_and_init_stable_seed_passes() -> None:
    """validate_tier0 must use the same strict alpha=0.30 detector as extract_airframe_geometry."""
    adapter = OrigamiAdapter()
    stable_cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.65, nose_length_ratio=0.35, nose_ballast_g=1.3),
        keel=ParametricKeelSpec(keel_depth_ratio=0.08, has_lock_fold=True, keel_layers=4),
        wing=ParametricWingSpec(wingspan_ratio=0.78, dihedral_deg=3.5, elevon_left_deg=3.0, elevon_right_deg=3.0),
    )
    cand = adapter.compile_candidate(stable_cfg, candidate_id="init-stable-seed")
    assert cand.geometry is not None
    assert cand.geometry.penetrations == 0
    ok, reasons = validate_tier0(cand)
    assert ok, reasons

    asym_keel_cfg = ParametricOrigamiConfig(keel=ParametricKeelSpec(crease_offset_u=0.52))
    cand_k = adapter.compile_candidate(asym_keel_cfg, candidate_id="keel-052")
    assert cand_k.geometry is not None
    assert cand_k.geometry.penetrations == 0
    _, reasons_k = validate_tier0(cand_k)
    assert not any("self-penetration" in r.lower() for r in reasons_k), reasons_k


def test_p1_12_map_elites_grid_ranges_match_yaml_and_avoid_stability_clamp() -> None:
    """Default MAP-Elites grid ranges must match YAML and cover realistic static_stability without clamping."""
    import yaml

    cfg_yaml: Dict[str, Any] = yaml.safe_load(Path("config/milcy_map_elites.yaml").read_text(encoding="utf-8"))
    me = cfg_yaml["map_elites"]
    archive = MAPElitesGridArchive()
    assert archive.ranges[0] == tuple(me["wing_loading_range"])
    assert archive.ranges[1] == tuple(me["stability_range"])
    assert archive.ranges[2] == tuple(me["aspect_ratio_range"])
    # Typical static_stability=0.65 must not clamp to upper bound
    assert archive.ranges[1][0] < 0.65 < archive.ranges[1][1]
    b_mid = archive.get_bin_index(BehaviorDescriptor(0.24, 0.55, 1.10))
    b_hi = archive.get_bin_index(BehaviorDescriptor(0.24, 0.72, 1.10))
    assert b_mid[1] < b_hi[1]


def test_p1_13_vlm_rejects_non_positive_speed_and_is_speed_invariant() -> None:
    """VLM solve_alpha must raise ValueError on speed_mps <= 0 or NaN and be invariant to V > 0."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="vlm-speed")
    assert cand.geometry is not None
    folded = getattr(cand, "_folded_cache")[1]
    panels = extract_vlm_panels_from_faces(folded.faces, elevon_deg=0.0, n_span=8, n_chord=4)
    vlm = VLMSolver()
    aic = vlm._build_aic(panels)
    wake = vlm._build_wake_matrix(panels)

    for bad_v in (0.0, -5.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            vlm.solve_alpha(panels, aic, 5.0, bad_v, cand.geometry.cg_m, cand.geometry.wing_area_m2, cand.geometry.chord_m, wake_mat=wake)

    cl1, cdi1, cm1, _, _ = vlm.solve_alpha(panels, aic, 5.0, 2.0, cand.geometry.cg_m, cand.geometry.wing_area_m2, cand.geometry.chord_m, wake_mat=wake)
    cl2, cdi2, cm2, _, _ = vlm.solve_alpha(panels, aic, 5.0, 12.0, cand.geometry.cg_m, cand.geometry.wing_area_m2, cand.geometry.chord_m, wake_mat=wake)
    assert cl1 == pytest.approx(cl2, abs=1e-12)
    assert cdi1 == pytest.approx(cdi2, abs=1e-12)
    assert cm1 == pytest.approx(cm2, abs=1e-12)


def test_p2_14_fold_genome_places_wing_root_at_y_zero() -> None:
    """fold_genome vertical datum must place wing root at y=0 regardless of winglets or dihedral."""
    adapter = OrigamiAdapter()
    for has_wl in (False, True):
        cfg = ParametricOrigamiConfig(wing=ParametricWingSpec(dihedral_deg=5.0, has_winglet=has_wl))
        cand = adapter.compile_candidate(cfg, candidate_id=f"ydatum-{has_wl}")
        folded = fold_genome(cand.raw_genome, paper_gsm=cfg.paper_gsm)
        wing_ys = [pt[1] for f in folded.faces if f.group in ("wing_l", "wing_r") for pt in f.poly3d]
        body_ys = [pt[1] for f in folded.faces if f.group in ("body_l", "body_r") for pt in f.poly3d]
        assert min(wing_ys) == pytest.approx(0.0, abs=1e-9)
        assert min(body_ys) < -0.005


def test_p2_15_surrogate_nan_guard_stable_sort_and_grid_peak_purge() -> None:
    """Surrogate must demote NaN query features cleanly and grid purge must clear _cell_peak_score."""
    surr = RBFSurrogateModel(min_samples=4)
    for i in range(5):
        surr.observe(ParametricOrigamiConfig(paper_gsm=80.0 + 10.0 * i), 1.0 + 0.1 * i)
    bad_cfg = ParametricOrigamiConfig(paper_gsm=float("nan"))
    good_cfg = ParametricOrigamiConfig(paper_gsm=100.0)
    mu, std = surr.predict([bad_cfg, good_cfg])
    assert np.all(np.isfinite(mu)) and np.all(np.isfinite(std))
    p_feas = surr.predict_feasibility([bad_cfg, good_cfg])
    assert p_feas[0] == 0.0 and p_feas[1] > 0.0
    assert surr.select_top_indices([bad_cfg, good_cfg], k=1) == [1]

    archive = MAPElitesGridArchive()
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="purge-peak")
    m_ok = EvaluationMetric(6.0, 1.0, 4.0, 0.8, 0.8, 5.0, 1.5, True, False, False, "landed")
    cand.benchmark = FlightBenchmarkResult(m_ok, m_ok, composite_score=1.0, valid=True)
    cand.descriptor = BehaviorDescriptor(0.24, 0.55, 1.10)
    assert archive.add_candidate(cand) is True
    b_idx = archive.get_bin_index(cand.descriptor)
    assert b_idx in archive._cell_peak_score
    cand.benchmark = FlightBenchmarkResult(m_ok, m_ok, composite_score=0.0, valid=False)
    assert archive.purge_invalid_elites() == 1
    assert b_idx not in archive._cell_peak_score
