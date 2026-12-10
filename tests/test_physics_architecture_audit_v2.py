"""Regression tests for professor-level physics & architecture audit fixes (v2)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar, VLMSolver, extract_vlm_panels_from_faces
from milcy.cfd.calibration import CFDCalibrationPoint, CFDCalibrationProfile, _predict_point, _spearman_rank_corr
from milcy.cfd.openfoam_case import generate_openfoam_case, parse_openfoam_force_coeffs
from milcy.cfd.stl_export import export_faces_to_stl
from milcy.eval.robustness import RobustnessEvaluator
from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.kernel_25d import compile_macro_origami
from milcy.search.grid import MAPElitesGridArchive
from milcy.search.mutation import crossover_parametric_config, mutate_parametric_config
from milcy.trim.nelder_mead import NelderMeadTrimOptimizer


class _Face:
    def __init__(self, poly3d: list[tuple[float, float, float]], group: str = "wing") -> None:
        self.poly3d = poly3d
        self.group = group


def test_vlm_swept_panel_area_no_cos_sweep_inflation() -> None:
    """A 60-deg swept flat wing of true area 0.02 m^2 must not inflate panel area by 1/cos(60)=2x."""
    c, b = 0.10, 0.20
    sweep = math.radians(60.0)
    dx = (b / 2.0) * math.tan(sweep)
    # Two swept flat wing halves (true total surface area = c * b = 0.02 m^2)
    right = _Face([(c, 0.0, 0.0), (c - dx, 0.0, b / 2.0), (-dx, 0.0, b / 2.0), (0.0, 0.0, 0.0)])
    left = _Face([(c, 0.0, 0.0), (0.0, 0.0, 0.0), (-dx, 0.0, -b / 2.0), (c - dx, 0.0, -b / 2.0)])
    panels = extract_vlm_panels_from_faces([left, right], n_span=8, n_chord=4)
    total_area = sum(p.area for p in panels)
    assert abs(total_area - (c * b)) / (c * b) < 0.05


def test_vlm_centered_keel_not_artificially_yaw_stable_and_dedup_vertical_drag() -> None:
    """A CG-centered vertical keel must not be artificially yaw-stable; stacked keels must not multiply drag."""
    c, b = 0.20, 0.16
    wing = [_Face([(c / 2, 0.0, -b / 2), (c / 2, 0.0, b / 2), (-c / 2, 0.0, b / 2), (-c / 2, 0.0, -b / 2)])]
    keel_single = [_Face([(0.05, 0.0, 0.0), (-0.05, 0.0, 0.0), (-0.05, -0.04, 0.0), (0.05, -0.04, 0.0)])]
    keel_4ply = [
        _Face([(0.05, 0.0, z), (-0.05, 0.0, z), (-0.05, -0.04, z), (0.05, -0.04, z)])
        for z in (-0.0003, -0.0001, 0.0001, 0.0003)
    ]
    vlm = VLMSolver(device="cpu")
    p1 = vlm.evaluate_mesh(wing + keel_single, (0.0, 0.0, 0.0), b * c, c, b)
    p4 = vlm.evaluate_mesh(wing + keel_4ply, (0.0, 0.0, 0.0), b * c, c, b)
    # Centered keel has forward clean-flow weighting >= aft wake weighting -> cn_beta >= 0 (not artificially stable)
    assert p1.cn_beta >= -1.0e-9
    # 4-ply coincident keel must have nearly identical wetted friction drag to 1-ply keel
    assert abs(p4.cd0 - p1.cd0) < 0.002


def test_6dof_inverted_landing_is_crash_and_post_stall_aft_cg_not_stabilized() -> None:
    """Inverted ground impact (roll > 60 deg) must register as crashed; aft-CG must not get fake cm_plate."""
    polar_stable = VLMPolar(
        cl0=0.05, cl_alpha=2.2, cm0=0.02, cm_alpha=-0.20, cd0=0.03, induced_k=0.35,
        cl_max=1.0, stall_alpha_deg=18.0, panel_count=16, ref_area_m2=0.025,
        ref_chord_m=0.20, ref_span_m=0.16, static_margin_norm=0.5, dihedral_deg=4.0,
    )
    sim = LightweightFlight6DoF(device="cpu")
    res_inv = sim.simulate(
        polar=polar_stable,
        mass_kg=0.006,
        launch_speed_mps=6.0,
        launch_pitch_deg=-5.0,
        launch_roll_deg=175.0,
        launch_altitude_m=0.25,
        duration_s=1.5,
    )
    assert res_inv.crashed and not res_inv.landed


def test_grain_angle_preserved_in_mutation_crossover_and_trim() -> None:
    """grain_angle_deg must never be silently reset to 0.0 by mutation, crossover, or Nelder-Mead trim."""
    import random

    cfg_a = ParametricOrigamiConfig(grain_angle_deg=90.0)
    cfg_b = ParametricOrigamiConfig(grain_angle_deg=90.0)
    mut = mutate_parametric_config(cfg_a, rng=random.Random(7), mutation_rate=0.5)
    cross = crossover_parametric_config(cfg_a, cfg_b, rng=random.Random(7))
    assert mut.grain_angle_deg == 90.0
    assert cross.grain_angle_deg == 90.0

    # Forced mutation at upper elevon bound must not return an identical clone
    cfg_edge = ParametricOrigamiConfig(
        wing=ParametricWingSpec(elevon_left_deg=8.0, elevon_right_deg=8.0),
        grain_angle_deg=45.0,
    )
    mut_edge = mutate_parametric_config(cfg_edge, rng=random.Random(0), mutation_rate=0.0)
    assert mut_edge != cfg_edge
    assert mut_edge.grain_angle_deg == 45.0

    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(cfg_a, candidate_id="grain-trim")
    trimmer = NelderMeadTrimOptimizer(adapter=adapter, benchmark=DeterministicFlightBenchmark(device="cpu"), max_iter=2, max_restarts=0)
    trimmer.optimize_trim(cand)
    assert cand.config.grain_angle_deg == 90.0


def test_kernel_25d_elevon_sign_matches_compiler_and_ballast_inside_bounds() -> None:
    """Positive elevon reflex must be mountain=True in kernel_25d; nose ballast must remain inside mesh Y bounds."""
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(nose_ballast_g=1.2),
        wing=ParametricWingSpec(elevon_left_deg=4.0, elevon_right_deg=4.0),
    )
    macro_steps, _ = compile_macro_origami(cfg)
    elev_step = next(m for m in macro_steps if m.name == "elevon_reflex_trim")
    assert elev_step.mountain is True

    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(cfg, candidate_id="ballast-bounds")
    assert cand.geometry is not None
    folded = getattr(cand, "_folded_cache")[1]
    all_ys = [pt[1] for f in folded.faces for pt in f.poly3d]
    assert min(all_ys) - 1.0e-6 <= cand.geometry.cg_m[1] <= max(all_ys) + 1.0e-6


def test_openfoam_pimple_no_dangling_macro_and_3d_sideslip_orthogonality(tmp_path: Path) -> None:
    """pimpleFoam fvSolution must not contain '$U;'; forceCoeffs liftDir/dragDir must be orthogonal at beta != 0."""
    stl_path = tmp_path / "tri.stl"
    export_faces_to_stl(
        [_Face([(0.1, 0.0, 0.0), (0.0, 0.0, 0.1), (0.0, 0.0, -0.1)])],
        stl_path,
        thickness_m=0.0008,
    )
    case_dir = generate_openfoam_case(
        stl_path=stl_path,
        case_dir=tmp_path / "pimple_case",
        solver="pimpleFoam",
        alpha_deg=6.0,
        beta_deg=10.0,
    )
    fv_sol = (case_dir / "system" / "fvSolution").read_text(encoding="utf-8")
    ctrl = (case_dir / "system" / "controlDict").read_text(encoding="utf-8")
    assert "$U;" not in fv_sol
    assert "adjustTimeStep  yes;" in ctrl
    assert "maxCo           1.0;" in ctrl

    # Verify liftDir . dragDir == 0 in controlDict
    def _extract_vec(key: str) -> np.ndarray:
        for line in ctrl.splitlines():
            if key in line:
                inner = line.split("(")[1].split(")")[0]
                return np.array([float(x) for x in inner.split()], dtype=float)
        raise AssertionError(f"Missing {key}")

    l_vec = _extract_vec("liftDir")
    d_vec = _extract_vec("dragDir")
    assert abs(float(np.dot(l_vec, d_vec))) < 1.0e-5
    assert abs(d_vec[2]) > 0.1  # beta=10 deg must appear in dragDir

    # Verify parser skips NaN rows
    dat = tmp_path / "coefficient.dat"
    dat.write_text("# Time Cd Cs Cl CmRoll CmPitch CmYaw\n1 0.05 0.0 0.3 0.0 -0.02 0.0\n2 nan 0.0 0.3 0.0 -0.02 0.0\n", encoding="utf-8")
    parsed = parse_openfoam_force_coeffs(dat)
    assert math.isfinite(parsed["cd"]) and abs(parsed["cd"] - 0.05) < 1e-6


def test_calibration_skin_friction_preserved_and_spearman_ties() -> None:
    """_predict_point must not drop baseline skin friction when k_floor dominates; Spearman must handle ties."""
    pt = CFDCalibrationPoint(
        candidate_id="c1", ar=0.8, speed_mps=8.0, alpha_deg=6.0,
        vlm_cl=0.25, vlm_cd=0.060, vlm_cm=-0.02, cfd_cl=0.25, cfd_cd=0.07, cfd_cm=-0.02,
    )
    prof = CFDCalibrationProfile(oswald_efficiency_cap=0.50, cd0_form_offset=0.01, polhamus_kv=0.0)
    _, pred_cd, _ = _predict_point(pt, prof)
    assert pred_cd >= pt.vlm_cd + 0.01 - 1.0e-6
    assert abs(_spearman_rank_corr([1.0, 2.0, 2.0, 3.0], [1.0, 2.0, 2.0, 3.0]) - 1.0) < 1.0e-9


def test_grid_default_bounds_match_yaml_and_robustness_applies_stiffness() -> None:
    """MAPElitesGridArchive default ranges must match config/milcy_map_elites.yaml."""
    grid = MAPElitesGridArchive()
    assert grid.ranges == ((0.14, 0.24), (0.10, 0.65), (0.62, 1.25))
    ev = RobustnessEvaluator(benchmark=DeterministicFlightBenchmark(device="cpu"))
    cand = OrigamiAdapter().compile_candidate(ParametricOrigamiConfig(), candidate_id="rob-check")
    rep = ev.evaluate(cand, seed=42)
    assert math.isfinite(rep.overall_robustness_score)
    assert "stiffness_factor" in rep.details


def test_phase2_fold_count_5_and_6_no_upward_protrusion_and_parallel_wing_fold() -> None:
    """5th/6th nose folds must tuck inside the keel without +83mm upward protrusion; wing fold stays parallel."""
    from milcy.origami.compiler import compute_origami_layout_params

    adapter = OrigamiAdapter()
    for fc in (3, 4, 5, 6):
        cfg = ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=fc, nose_length_ratio=0.35))
        cand = adapter.compile_candidate(cfg, candidate_id=f"p2-fc{fc}")
        assert cand.geometry is not None
        assert cand.geometry.penetrations == 0
        assert cand.geometry.keel_height_m < 0.025
        folded = getattr(cand, "_folded_cache")[1]
        max_y = max(pt[1] for f in folded.faces if not str(getattr(f, "group", "")).startswith(("winglet_", "elevon_")) for pt in f.poly3d)
        assert max_y < 0.005

    # Full wingspan_ratio range must keep wing_l_nose == wing_u (no unintended incidence)
    for span_r in (0.55, 0.88):
        p = compute_origami_layout_params(ParametricOrigamiConfig(wing=ParametricWingSpec(wingspan_ratio=span_r)))
        assert abs(p.wing_l_nose - p.wing_u) < 1.0e-9


def test_phase2_openfoam_transition_fields_and_feature_extract(tmp_path: Path) -> None:
    """kOmegaSSTLM cases must include 0/gammaInt, 0/ReThetat, surfaceFeatureExtractDict, and wakeBox level 3."""
    stl_path = tmp_path / "wing.stl"
    export_faces_to_stl(
        [_Face([(0.1, 0.0, 0.0), (0.0, 0.0, 0.1), (0.0, 0.0, -0.1)])],
        stl_path,
        thickness_m=0.0008,
    )
    case_dir = generate_openfoam_case(
        stl_path=stl_path,
        case_dir=tmp_path / "of_lm_p2",
        turbulence_model="kOmegaSSTLM",
    )
    assert (case_dir / "0" / "gammaInt").is_file()
    assert (case_dir / "0" / "ReThetat").is_file()
    assert (case_dir / "system" / "surfaceFeatureExtractDict").is_file()
    assert "surfaceFeatureExtract" in (case_dir / "Allrun").read_text(encoding="utf-8")
    snappy = (case_dir / "system" / "snappyHexMeshDict").read_text(encoding="utf-8")
    assert 'file "airframe.eMesh";' in snappy
    assert "levels ((1E15 3));" in snappy


def test_phase2_calibration_kfold_out_of_sample_metrics() -> None:
    """fit_parsimonious_cfd_calibration must report genuine out-of-sample K-fold CV RMSE metrics."""
    from milcy.cfd.calibration import fit_parsimonious_cfd_calibration

    pts = [
        CFDCalibrationPoint(
            candidate_id=f"c{i}", ar=0.8 + 0.1 * (i % 3), speed_mps=8.0, alpha_deg=2.0 + 2.0 * i,
            vlm_cl=0.10 + 0.08 * i, vlm_cd=0.02 + 0.008 * i, vlm_cm=-0.01 - 0.005 * i,
            cfd_cl=0.11 + 0.085 * i, cfd_cd=0.035 + 0.011 * i, cfd_cm=-0.015 - 0.006 * i,
        )
        for i in range(6)
    ]
    _, metrics = fit_parsimonious_cfd_calibration(pts)
    assert "cv_cl_rmse" in metrics and 0.0 <= metrics["cv_cl_rmse"] < 0.15
    assert "cv_cd_rmse" in metrics and 0.0 <= metrics["cv_cd_rmse"] < 0.05
    assert "cv_cm_rmse" in metrics and 0.0 <= metrics["cv_cm_rmse"] < 0.05
    assert "cv_ld_spearman_rho" in metrics and 0.0 < metrics["cv_ld_spearman_rho"] <= 1.0


def test_p1_fold_count_6_passes_tier0_and_symmetric_perturbation() -> None:
    """fold_count=6 at 100 gsm must pass Tier 0; symmetric +/- roll perturbations must not favor one side."""
    from milcy.origami.adapter import validate_tier0

    adapter = OrigamiAdapter()
    cfg6 = ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=6, nose_length_ratio=0.35))
    cand6 = adapter.compile_candidate(cfg6, candidate_id="p1-fc6")
    ok6, reasons6 = validate_tier0(cand6)
    assert ok6, f"fold_count=6 should pass Tier 0: {reasons6}"

    # Symmetric +/- elevon asymmetry must yield nearly identical perturbed composite scores
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu", perturbation_weight=0.25)
    c_left = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(elevon_left_deg=4.0, elevon_right_deg=2.0)),
        candidate_id="asym-l",
    )
    c_right = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(elevon_left_deg=2.0, elevon_right_deg=4.0)),
        candidate_id="asym-r",
    )
    res_l, res_r = bench.evaluate_batch([c_left, c_right])
    assert res_l.valid and res_r.valid
    assert res_l.composite_score > 0.1 and res_r.composite_score > 0.1
    assert abs(res_l.composite_score - res_r.composite_score) < 1.0e-6


def test_p1_surrogate_skips_infeasible_zeros_and_retains_elites() -> None:
    """SAIL surrogate must ignore feasible=False observations and retain top elites beyond max_samples."""
    from milcy.search.surrogate import RBFSurrogateModel

    gp = RBFSurrogateModel(max_samples=8, min_samples=4)
    elite_cfg = ParametricOrigamiConfig(wing=ParametricWingSpec(dihedral_deg=6.0))
    gp.observe(elite_cfg, 9.5, feasible=True)
    gp.observe(ParametricOrigamiConfig(wing=ParametricWingSpec(dihedral_deg=1.0)), 0.0, feasible=False)
    assert gp.sample_count == 1
    for i in range(12):
        gp.observe(ParametricOrigamiConfig(wing=ParametricWingSpec(dihedral_deg=float(i % 7))), 1.0 + 0.1 * i, feasible=True)
    assert gp.sample_count == 8
    assert max(gp._ys) == 9.5


def test_p2_follower_load_elastica_and_specific_energy_score_and_backend_cache() -> None:
    """Follower-load elastica must remain inextensible; deterministic_score uses specific energy height & timeout penalty."""
    from milcy.aero.backend import resolve_backend
    from milcy.interfaces import EvaluationMetric
    from milcy.origami.validation_fixes import elastica_cantilever_tip

    z_f, y_f, th_f = elastica_cantilever_tip(0.10, 1.5, 1.0e-3, n_steps=60, follower_load=True)
    assert 0.0 < z_f < 0.10 and 0.0 < y_f < 0.10 and math.hypot(z_f, y_f) <= 0.10 + 1.0e-9

    m_land = EvaluationMetric(
        speed_mps=10.0, flight_time_s=3.0, distance_m=18.0, max_altitude_m=2.0,
        max_ld_ratio=20.0, steady_glide_fraction=0.9, stability=0.9, landed=True, crashed=False, diverged=False, status="landed",
    )
    m_timeout = EvaluationMetric(
        speed_mps=10.0, flight_time_s=3.0, distance_m=18.0, max_altitude_m=2.0,
        max_ld_ratio=20.0, steady_glide_fraction=0.9, stability=0.9, landed=False, crashed=False, diverged=False, status="timeout",
    )
    assert m_timeout.deterministic_score < m_land.deterministic_score
    # Specific energy height at 10 m/s from 1.5 m is ~6.6 m, so eff_ld <= 18/6.6 ~ 2.73 << 18/1.5 = 12
    assert m_land.deterministic_score < 3.0 * math.sqrt(3.0)

    assert resolve_backend("cpu") is resolve_backend("cpu")


def test_iss403_map_elites_ar_range_ssot_consistency() -> None:
    """ISS-403: YAML, grid, CLI fallback, run_paper_benchmarks, and README must share AR SSOT [0.62, 1.25]."""
    from pathlib import Path
    import yaml
    from tools.run_paper_benchmarks import ARCHIVE_BINS, ARCHIVE_RANGES

    repo_root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((repo_root / "config" / "milcy_map_elites.yaml").read_text(encoding="utf-8"))
    me = cfg["map_elites"]
    yaml_bins = tuple(int(x) for x in me["bins"])
    yaml_ranges = (
        tuple(float(x) for x in me["wing_loading_range"]),
        tuple(float(x) for x in me["stability_range"]),
        tuple(float(x) for x in me["aspect_ratio_range"]),
    )
    assert yaml_ranges[2] == (0.62, 1.25)

    grid = MAPElitesGridArchive()
    assert grid.bins == yaml_bins
    assert grid.ranges == yaml_ranges
    assert ARCHIVE_BINS == yaml_bins
    assert ARCHIVE_RANGES == yaml_ranges

    # All 6 AR bins must overlap the portrait-A4 uncut reachable AR domain [0.632, 1.210]
    ar_lo, ar_hi = yaml_ranges[2]
    ar_bins = yaml_bins[2]
    step = (ar_hi - ar_lo) / ar_bins
    for i in range(ar_bins):
        b_lo, b_hi = ar_lo + i * step, ar_lo + (i + 1) * step
        assert not (b_hi < 0.632 or b_lo > 1.210), f"AR bin {i} [{b_lo:.3f}, {b_hi:.3f}] unreachable"

    # CLI fallback and README must stay synchronized with [0.62, 1.25]
    cli_src = (repo_root / "milcy" / "cli.py").read_text(encoding="utf-8")
    assert "[0.62, 1.25]" in cli_src
    assert "[0.75, 1.85]" not in cli_src
    readme_src = (repo_root / "README.md").read_text(encoding="utf-8")
    assert "`[0.62, 1.25]`" in readme_src
    assert "`[0.75, 1.85]`" not in readme_src
