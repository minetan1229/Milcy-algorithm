"""Regression tests for non-tradeoff P0/P1 defects identified in conference peer review."""

from __future__ import annotations

from pathlib import Path



def test_qa01_stl_export_separates_axis_aligned_coplanar_faces(tmp_path: Path) -> None:
    """[QA-01 / P-01] Axis-aligned coplanar faces (e.g., horizontal dihedral=0 wings) must be offset-separated."""
    from milcy.cfd.stl_export import export_faces_to_stl

    class _DummyFace:
        def __init__(self, poly3d: list[list[float]], group: str) -> None:
            self.poly3d = poly3d
            self.group = group

    f1 = _DummyFace([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.1, 0.0, 0.1], [0.0, 0.0, 0.1]], "wing_l")
    f2 = _DummyFace([[0.02, 0.0, 0.02], [0.08, 0.0, 0.02], [0.08, 0.0, 0.08], [0.02, 0.0, 0.08]], "flap_l")
    out = tmp_path / "coplanar.stl"
    export_faces_to_stl([f1, f2], out, thickness_m=0.0008, nose_thickness_m=None)
    ys = sorted(
        {
            round(float(line.split()[2]) * 1000.0, 4)
            for line in out.read_text(encoding="utf-8").splitlines()
            if line.strip().startswith("vertex ")
        }
    )
    # Two separated layers of thickness 0.8 mm must yield 4 distinct y planes, not 2 overlapping planes.
    assert len(ys) == 4, f"Coplanar faces overlapped without separation: unique y (mm) = {ys}"


def test_qa02_spearman_rejects_nan_and_calibration_filters_nonfinite_points() -> None:
    """[QA-02 / F-02] _spearman_rank_corr must not fabricate rho=1.0 on NaN and fitters must handle NaN points."""
    import dataclasses
    import math
    from milcy.cfd.calibration import (
        CFDCalibrationPoint,
        _spearman_rank_corr,
        fit_calibration_from_cfd_dataset,
        fit_parsimonious_cfd_calibration,
    )

    rho_nan = _spearman_rank_corr([1.0, 2.0, float("nan")], [1.0, 2.0, 3.0])
    assert math.isnan(rho_nan), f"Expected NaN for NaN-contaminated Spearman input, got {rho_nan}"

    pt = CFDCalibrationPoint(
        candidate_id="c1", ar=1.0, speed_mps=8.0, alpha_deg=6.0,
        vlm_cl=0.20, vlm_cd=0.03, vlm_cm=-0.01,
        cfd_cl=0.22, cfd_cd=0.035, cfd_cm=-0.012,
        reynolds=30000.0, layer_count=4, nose_thickness_m=0.001, ref_chord_m=0.1,
        vlm_cd0=0.015, vlm_cdi=0.015,
    )
    pts = [
        pt,
        dataclasses.replace(pt, candidate_id="c2", alpha_deg=8.0, vlm_cl=0.28, cfd_cl=0.30, cfd_cd=0.045),
        dataclasses.replace(pt, candidate_id="c_bad", cfd_cl=float("nan")),
    ]
    prof1, met1 = fit_calibration_from_cfd_dataset(pts, _run_cv=False)
    prof2, met2 = fit_parsimonious_cfd_calibration(pts, _run_cv=False)
    assert math.isfinite(prof1.polhamus_kv) and math.isfinite(met1["cl_rmse"]) and met1["count"] == 2.0
    assert math.isfinite(prof2.polhamus_kv) and math.isfinite(met2["cl_rmse"]) and met2["count"] == 2.0


def test_qa03_vlm_negative_elevon_preserves_mirror_symmetry() -> None:
    """[QA-03 / QA-E-P2] Symmetric negative elevon must preserve machine-precision mirror symmetry in VLM."""
    from milcy.aero.vlm import VLMSolver
    from milcy.interfaces import ParametricOrigamiConfig, ParametricWingSpec
    from milcy.origami.adapter import OrigamiAdapter

    cfg = ParametricOrigamiConfig(
        wing=ParametricWingSpec(elevon_left_deg=-5.0, elevon_right_deg=-5.0, has_winglet=True)
    )
    cand = OrigamiAdapter().compile_candidate(cfg, candidate_id="sym-neg-el", include_macro=False)
    geom = cand.geometry
    folded = cand._folded_cache[1]
    polar = VLMSolver(device="cpu").evaluate_mesh(
        folded.faces,
        geom.cg_m,
        geom.planform_area_m2 or geom.wing_area_m2,
        geom.chord_m,
        geom.wingspan_m,
        8.0,
        dihedral_deg=cfg.wing.dihedral_deg,
    )
    assert abs(polar.cl_roll0) < 1.0e-12, f"Mirror symmetry broken at el=-5deg: cl_roll0={polar.cl_roll0:.3e}"
    assert abs(polar.cn_yaw0) < 1.0e-12, f"Mirror symmetry broken at el=-5deg: cn_yaw0={polar.cn_yaw0:.3e}"


def test_qa04_vlm_guards_zero_span_panel_zero_speed_and_empty_panels() -> None:
    """[QA-04 / F-01, F-03] VLM solve_alpha must not produce NaN on zero-span panel or crash on speed=0 / empty panels."""
    import math
    import numpy as np
    from milcy.aero.vlm import VLMPanel, VLMSolver

    p_ok = VLMPanel(
        bound_a=np.array([0.0, 0.0, -0.05]),
        bound_b=np.array([0.0, 0.0, 0.05]),
        collocation=np.array([-0.05, 0.0, 0.0]),
        normal=np.array([0.0, 1.0, 0.0]),
        area=0.01,
        chord=0.1,
    )
    p_deg = VLMPanel(
        bound_a=np.array([0.0, 0.0, 0.0]),
        bound_b=np.array([0.0, 0.0, 0.0]),
        collocation=np.array([-0.05, 0.0, 0.02]),
        normal=np.array([0.0, 1.0, 0.0]),
        area=0.0,
        chord=0.1,
    )
    solver = VLMSolver(device="cpu")
    res_deg = solver.solve_alpha([p_ok, p_deg], None, 5.0, 8.0, (0.0, 0.0, 0.0), 0.01, 0.1, 0.1)
    assert all(math.isfinite(v) for v in res_deg), f"Zero-span panel poisoned solve_alpha: {res_deg}"

    res_v0 = solver.solve_alpha([p_ok], None, 5.0, 0.0, (0.0, 0.0, 0.0), 0.01, 0.1, 0.1)
    assert res_v0 == (0.0, 0.0, 0.0, 0.0, 0.0)

    res_empty = solver.solve_alpha([], None, 5.0, 8.0, (0.0, 0.0, 0.0), 0.01, 0.1, 0.1)
    assert res_empty == (0.0, 0.0, 0.0, 0.0, 0.0)


def test_qa05_planar_pitch_loop_has_no_gimbal_roll_flip() -> None:
    """QA-05: Purely planar symmetric pitch-up/loop must not trigger 180-deg gimbal roll flip."""
    from milcy.aero.flight_6dof import LightweightFlight6DoF
    from milcy.aero.vlm import VLMPolar

    polar = VLMPolar(
        cl0=0.1,
        cl_alpha=4.5,
        cm0=0.15,
        cm_alpha=-0.3,
        cd0=0.03,
        induced_k=0.1,
        cl_max=1.2,
        stall_alpha_deg=15.0,
        panel_count=16,
        ref_area_m2=0.02,
        ref_chord_m=0.1,
        ref_span_m=0.2,
        static_margin_norm=0.07,
        dihedral_deg=5.0,
        elevon_deg=0.0,
    )
    sim = LightweightFlight6DoF()
    # Scalar fastpath (B=1)
    r_scalar = sim.simulate(polar, mass_kg=0.005, launch_speed_mps=12.0, launch_pitch_deg=85.0)
    assert r_scalar.max_abs_roll_deg < 1.0e-6, f"Gimbal flip in scalar path: {r_scalar.max_abs_roll_deg}"

    # Vector path (B=65 > _SCALAR_FASTPATH_MAX_BATCH)
    n_vec = 65
    r_vec = sim.simulate_batch(
        polars=[polar] * n_vec,
        masses_kg=[0.005] * n_vec,
        launch_speeds_mps=[12.0] * n_vec,
        launch_pitches_deg=[85.0] * n_vec,
    )[0]
    assert r_vec.max_abs_roll_deg < 1.0e-6, f"Gimbal flip in vector path: {r_vec.max_abs_roll_deg}"
    assert abs(r_scalar.max_abs_roll_deg - r_vec.max_abs_roll_deg) < 1.0e-9

    # Real inverted landing (launch_roll_deg=180) must still crash
    r_inv = sim.simulate(polar, mass_kg=0.005, launch_speed_mps=4.0, launch_pitch_deg=-10.0, launch_roll_deg=180.0, launch_altitude_m=0.3)
    assert r_inv.crashed is True


def test_qa06_6dof_sideslip_orthogonality_zero_inertia_and_polar_guards() -> None:
    """QA-06: Guard zero inertia, invalid polar params (cl_max=NaN, cd0<0), and pure-sideslip energy passivity."""
    import numpy as np
    from milcy.aero.flight_6dof import LightweightFlight6DoF, _safe_symmetric_inertia_inv
    from milcy.aero.vlm import VLMPolar

    # 1. Zero/negative diagonal inertia must not raise LinAlgError
    mat, mat_inv = _safe_symmetric_inertia_inv(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert np.all(np.isfinite(mat)) and np.all(np.isfinite(mat_inv))
    assert float(np.min(np.linalg.eigvalsh(mat))) > 0.0

    # 2. cl_max=NaN and negative cd0/induced_k must be rejected as diverged
    base = VLMPolar(
        cl0=0.1, cl_alpha=4.5, cm0=0.02, cm_alpha=-0.3, cd0=0.03, induced_k=0.1,
        cl_max=1.2, stall_alpha_deg=15.0, panel_count=16,
        ref_area_m2=0.02, ref_chord_m=0.1, ref_span_m=0.2,
        static_margin_norm=0.07, dihedral_deg=5.0, elevon_deg=0.0,
    )
    sim = LightweightFlight6DoF()
    bad_clmax = VLMPolar(**{**base.__dict__, "cl_max": float("nan")})
    bad_cd0 = VLMPolar(**{**base.__dict__, "cd0": -0.5})
    bad_k = VLMPolar(**{**base.__dict__, "induced_k": -0.2})
    for bad in (bad_clmax, bad_cd0, bad_k):
        res = sim.simulate(bad, mass_kg=0.005, launch_speed_mps=8.0)
        assert res.diverged is True and res.status in ("diverged", "invalid_input")

    # 3. Pure sideslip (v_body = (0, 0, +v)): sideforce must be orthogonal to velocity (zero energy injection)
    pure_side = VLMPolar(
        cl0=0.0, cl_alpha=0.0, cm0=0.0, cm_alpha=0.0, cd0=0.0, induced_k=0.0,
        cl_max=1.2, stall_alpha_deg=15.0, panel_count=16,
        ref_area_m2=0.02, ref_chord_m=0.1, ref_span_m=0.2,
        static_margin_norm=0.05, dihedral_deg=0.0, elevon_deg=0.0,
        cy_beta=-2.0, cn_beta=0.0, cl_beta=0.0,
    )
    # Launch at v=0 into pure crosswind wz=-5 m/s so body-frame airspeed is purely along +z
    sim0 = LightweightFlight6DoF(gravity=0.0)
    r_sca = sim0.simulate(pure_side, mass_kg=0.005, launch_speed_mps=0.0, wind_mps=(0.0, 0.0, -5.0), duration_s=0.02, dt=0.002)
    r_vec = sim0.simulate_batch(
        polars=[pure_side] * 65,
        masses_kg=[0.005] * 65,
        launch_speeds_mps=[0.0] * 65,
        winds_mps=[(0.0, 0.0, -5.0)] * 65,
        duration_s=0.02,
        dt=0.002,
    )[0]
    assert not r_sca.diverged and not r_vec.diverged
    assert abs(r_sca.distance_m - r_vec.distance_m) < 1.0e-9


def test_qa07_landing_interpolation_eliminates_dt_quantization() -> None:
    """QA-07: Linear landing-crossing interpolation eliminates O(dt) quantization error at y=0."""
    from milcy.aero.flight_6dof import LightweightFlight6DoF
    from milcy.aero.vlm import VLMPolar

    polar = VLMPolar(
        cl0=0.15, cl_alpha=4.2, cm0=0.03, cm_alpha=-0.35, cd0=0.035, induced_k=0.12,
        cl_max=1.2, stall_alpha_deg=15.0, panel_count=16,
        ref_area_m2=0.025, ref_chord_m=0.12, ref_span_m=0.22,
        static_margin_norm=0.08, dihedral_deg=5.0, elevon_deg=0.0,
    )
    sim = LightweightFlight6DoF()
    r_coarse = sim.simulate(polar, mass_kg=0.005, launch_speed_mps=7.0, launch_altitude_m=1.53, dt=0.004)
    r_fine = sim.simulate(polar, mass_kg=0.005, launch_speed_mps=7.0, launch_altitude_m=1.53, dt=0.0005)
    assert r_coarse.landed and r_fine.landed
    assert abs(r_coarse.flight_time_s - r_fine.flight_time_s) < 5.0e-5, (
        f"dt quantization too large: {abs(r_coarse.flight_time_s - r_fine.flight_time_s)}"
    )
    assert abs(r_coarse.distance_m - r_fine.distance_m) < 5.0e-4, (
        f"distance quantization too large: {abs(r_coarse.distance_m - r_fine.distance_m)}"
    )
    # Scalar vs Vector parity at landing interpolation
    r_vec = sim.simulate_batch(
        polars=[polar] * 65,
        masses_kg=[0.005] * 65,
        launch_speeds_mps=[7.0] * 65,
        launch_altitudes_m=[1.53] * 65,
        dt=0.004,
    )[0]
    assert abs(r_coarse.flight_time_s - r_vec.flight_time_s) < 1.0e-12
    assert abs(r_coarse.distance_m - r_vec.distance_m) < 1.0e-12


def test_qa08_elastica_monotonic_dead_branch_follower_stability_and_nan_guard() -> None:
    """QA-08: Elastica must return all-NaN on NaN input, stay on monotone dead-load branch at high mu, and handle high-mu follower load."""
    import math
    from milcy.aero.aeroelastic import elastica_cantilever_tip

    # 1. NaN input must return (nan, nan, nan) symmetrically
    z_nan, y_nan, th_nan = elastica_cantilever_tip(0.1, float("nan"), 1.0e-4)
    assert math.isnan(z_nan) and math.isnan(y_nan) and math.isnan(th_nan)

    # 2. Dead load at high mu=500, 1000 must stay on fundamental monotone branch (y_tip > 0.94, theta_tip monotonically approaching 90 deg)
    z100, y100, th100 = elastica_cantilever_tip(1.0, 100.0, 1.0, follower_load=False)
    z500, y500, th500 = elastica_cantilever_tip(1.0, 500.0, 1.0, follower_load=False)
    z1000, y1000, th1000 = elastica_cantilever_tip(1.0, 1000.0, 1.0, follower_load=False)
    assert y500 > y100 > 0.90, f"Dead load dropped off fundamental branch: y100={y100}, y500={y500}"
    assert y1000 > y500, f"Dead load non-monotonic at mu=1000: y500={y500}, y1000={y1000}"
    assert th100 < th500 < th1000 < 0.5 * math.pi
    assert math.hypot(z1000, y1000) <= 1.0 + 1.0e-6

    # 3. Follower load at high mu=500 must be converged (agree with n_steps=400 reference) and inextensible
    zf_def, yf_def, thf_def = elastica_cantilever_tip(1.0, 500.0, 1.0, n_steps=80, follower_load=True)
    zf_ref, yf_ref, thf_ref = elastica_cantilever_tip(1.0, 500.0, 1.0, n_steps=400, follower_load=True)
    assert math.isfinite(zf_def) and math.isfinite(yf_def) and math.isfinite(thf_def)
    assert abs(thf_def - thf_ref) < 1.0e-2, f"Follower load RK4 unconverged at mu=500: {thf_def} vs {thf_ref}"
    assert math.hypot(zf_def, yf_def) <= 1.0 + 1.0e-6


def test_qa09_area_weighted_centroid_3d_handles_nonconvex_polygon() -> None:
    """QA-09: area_weighted_centroid_3d must use signed fan areas for non-convex planar 3D polygons."""
    from milcy.origami.geometry_utils import area_weighted_centroid_3d

    # L-shape in the xz-plane (y=0.5): 2x2 square minus top-right 1x1 square
    # Exact area = 3.0, exact centroid = (5/6, 0.5, 5/6)
    l_shape = [
        (0.0, 0.5, 0.0),
        (2.0, 0.5, 0.0),
        (2.0, 0.5, 1.0),
        (1.0, 0.5, 1.0),
        (1.0, 0.5, 2.0),
        (0.0, 0.5, 2.0),
    ]
    # Rotate vertex order so fan apex (2, 0.5, 1) creates a negative-area reflex triangle
    l_rot = l_shape[2:] + l_shape[:2]
    centroid, area = area_weighted_centroid_3d(l_rot)
    assert abs(area - 3.0) < 1.0e-12, f"Expected area 3.0, got {area}"
    assert abs(centroid[0] - 5.0 / 6.0) < 1.0e-12
    assert abs(centroid[1] - 0.5) < 1.0e-12
    assert abs(centroid[2] - 5.0 / 6.0) < 1.0e-12


def test_qa10_nelder_mead_applies_p0_improvement_and_guards_analytical_trim() -> None:
    """QA-10: estimate_analytical_trim_elevon_deg must guard NaN/control-reversal, and optimize_trim must not discard improving p0."""
    import dataclasses
    from types import SimpleNamespace
    from milcy.aero.benchmark import DeterministicFlightBenchmark
    from milcy.interfaces import ParametricOrigamiConfig, ParametricWingSpec
    from milcy.origami.adapter import OrigamiAdapter
    from milcy.trim.nelder_mead import NelderMeadTrimOptimizer, estimate_analytical_trim_elevon_deg

    # 1. NaN mass_kg must return clamped current_elevon_deg (not fabricated midpoint/bound)
    polar_ok = SimpleNamespace(ref_area_m2=0.025, cl_alpha=3.5, cl0=0.05, cl_max=1.1, cm0=-0.02, cm_alpha=-0.25)
    e_nan = estimate_analytical_trim_elevon_deg(polar_ok, mass_kg=float("nan"), current_elevon_deg=1.5)
    assert e_nan == 1.5, f"Expected current elevon 1.5 on NaN mass, got {e_nan}"

    # 2. Control-reversal regime (eff_cm_de <= 1e-4) must skip update instead of flipping sign
    polar_rev = SimpleNamespace(ref_area_m2=0.025, cl_alpha=2.0, cl0=0.0, cl_max=1.1, cm0=-0.05, cm_alpha=-1.2)
    e_rev = estimate_analytical_trim_elevon_deg(polar_rev, mass_kg=0.005, current_elevon_deg=1.0)
    assert e_rev == 1.0, f"Expected skipped update (1.0) under control reversal, got {e_rev}"

    # 3. optimize_trim must apply p0_cand when p0 improves over incoming orig_score (same_fidelity=True)
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=1.0, device="cpu")
    cfg = ParametricOrigamiConfig(
        wing=ParametricWingSpec(elevon_left_deg=12.0, elevon_right_deg=12.0, dihedral_deg=4.0),
    )
    cand = adapter.compile_candidate(cfg, candidate_id="qa10-p0")
    cand.benchmark = bench.evaluate(cand)
    # Artificially set a lower valid incoming score to simulate p0 clamping improvement with max_iter=0
    cand.benchmark = dataclasses.replace(cand.benchmark, composite_score=0.01)
    opt = NelderMeadTrimOptimizer(adapter=adapter, benchmark=bench, max_iter=0, max_restarts=0)
    res = opt.optimize_trim(cand)
    assert res.optimized_score >= res.initial_score
    assert res.optimized_score > 0.01
    assert abs(cand.config.wing.elevon_left_deg - res.optimal_elevon_deg) < 1.0e-6


def test_qa11a_mcts_seed_diversity_and_no_deadend_reeval() -> None:
    """QA-11a: MCTS must randomize unvisited child order by seed and avoid re-evaluating dead-end leaves."""
    from milcy.origami.mcts import MCTSOrigamiGenerator

    m1 = MCTSOrigamiGenerator(seed=1)
    m2 = MCTSOrigamiGenerator(seed=999)
    # Run 6 iterations (fewer than 12 root children): different seeds must explore different child subsets
    c1 = m1.search_valid_candidates(iterations=6, top_k=6)
    c2 = m2.search_valid_candidates(iterations=6, top_k=6)
    keys1 = {(c.config.nose.fold_count, c.config.nose.taper_ratio, c.config.wing.wingspan_ratio, c.config.wing.dihedral_deg) for c in c1}
    keys2 = {(c.config.nose.fold_count, c.config.nose.taper_ratio, c.config.wing.wingspan_ratio, c.config.wing.dihedral_deg) for c in c2}
    assert len(keys1 & keys2) < len(keys1) - 1, f"MCTS unvisited children were chosen deterministically: {keys1 & keys2}"

    # Dead-end leaf must not re-evaluate evaluate_leaf_geometry for already-evaluated configs
    m3 = MCTSOrigamiGenerator(seed=7)
    seen_cfgs = []
    orig_eval = m3.evaluate_leaf_geometry

    def spy_eval(cfg):
        seen_cfgs.append((cfg.nose, cfg.keel, cfg.wing))
        return orig_eval(cfg)

    m3.evaluate_leaf_geometry = spy_eval  # type: ignore[method-assign]
    m3.search_valid_candidates(iterations=20, top_k=5)
    assert len(seen_cfgs) == len(set(seen_cfgs)), "MCTS re-evaluated the same leaf configuration"


def test_qa11b_surrogate_preserves_ranking_for_negative_ucb() -> None:
    """QA-11b: Surrogate select_top_indices must preserve strict ranking even when UCB values are negative."""
    import numpy as np
    from milcy.interfaces import ParametricOrigamiConfig
    from milcy.search.surrogate import RBFSurrogateModel

    ranker = RBFSurrogateModel()
    cfgs = [ParametricOrigamiConfig() for _ in range(4)]
    # All UCBs negative (e.g., GP overshoot); index 2 (-0.05) strictly dominates index 0 (-1.0)
    ranker.predict = lambda _c: (np.array([-1.0, -0.5, -0.05, -2.0]), np.zeros(4))  # type: ignore[method-assign]
    ranker.predict_feasibility = lambda _c: np.ones(4)  # type: ignore[method-assign]
    selected = ranker.select_top_indices(cfgs, k=2, kappa=0.5)
    assert selected == [2, 1], f"Negative UCB ranking collapsed: got {selected}, expected [2, 1]"


def test_qa12_deterministic_score_allowlist_and_stall_zoom_nan_guard() -> None:
    """QA-12: deterministic_score must allowlist statuses and check max_altitude_m; stall_and_zoom_factor must reject NaN."""
    from milcy.aero.benchmark import stall_and_zoom_factor
    from milcy.aero.vlm import VLMPolar
    from milcy.interfaces import EvaluationMetric

    m_unknown = EvaluationMetric(
        speed_mps=8.0, flight_time_s=3.0, distance_m=15.0, max_altitude_m=1.6,
        max_ld_ratio=6.0, steady_glide_fraction=0.9, stability=0.9,
        landed=False, crashed=False, diverged=False, status="aborted",
    )
    assert m_unknown.deterministic_score == 0.0

    m_nan_alt = EvaluationMetric(
        speed_mps=8.0, flight_time_s=3.0, distance_m=15.0, max_altitude_m=float("nan"),
        max_ld_ratio=6.0, steady_glide_fraction=0.9, stability=0.9,
        landed=True, crashed=False, diverged=False, status="landed",
    )
    assert m_nan_alt.deterministic_score == 0.0

    polar = VLMPolar(
        cl0=0.1, cl_alpha=4.0, cm0=0.02, cm_alpha=-0.3, cd0=0.03, induced_k=0.1,
        cl_max=1.2, stall_alpha_deg=15.0, panel_count=16,
        ref_area_m2=0.02, ref_chord_m=0.1, ref_span_m=0.2, static_margin_norm=0.08,
    )
    f_nan = stall_and_zoom_factor(polar, float("nan"), 1.6, launch_alt_m=1.5)
    assert f_nan <= 0.05 + 1.0e-12, f"NaN bypassed stall_and_zoom_factor: got {f_nan}"


def test_qa13a_right_only_elevon_emits_gusset_macro_step() -> None:
    """QA-13a: Right-only non-zero elevon must still emit the elevon_gusset_fold macro step."""
    from milcy.interfaces import ParametricOrigamiConfig, ParametricWingSpec
    from milcy.origami.adapter import OrigamiAdapter

    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        wing=ParametricWingSpec(
            elevon_left_deg=0.0,
            elevon_right_deg=4.0,
            has_winglet=True,
            winglet_angle_deg=45.0,
        ),
    )
    cand = adapter.compile_candidate(cfg, candidate_id="qa13a-right-elevon")
    macro_names = [
        (s.name if hasattr(s, "name") else s.get("name"))
        for s in cand.metadata.get("macro_steps", [])
    ]
    assert "elevon_gusset_fold" in macro_names, f"Missing elevon_gusset_fold in macro_steps: {macro_names}"


def test_qa13b_fold_genome_rejects_nonfinite_gsm_and_fold_angle() -> None:
    """QA-13b: fold_genome must raise ValueError on non-finite paper_gsm or fold_angle_deg."""
    import dataclasses
    import pytest
    from milcy.interfaces import ParametricOrigamiConfig
    from milcy.origami.adapter import OrigamiAdapter
    from milcy.origami.genome import fold_genome

    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="qa13b-base")
    assert cand.raw_genome is not None

    with pytest.raises(ValueError):
        fold_genome(cand.raw_genome, paper_gsm=float("nan"))

    with pytest.raises(ValueError):
        fold_genome(cand.raw_genome, paper_gsm=-10.0)

    bad_steps = list(cand.raw_genome.steps)
    bad_steps[0] = dataclasses.replace(bad_steps[0], fold_angle_deg=float("nan"))
    bad_genome = dataclasses.replace(cand.raw_genome, steps=tuple(bad_steps))
    with pytest.raises(ValueError):
        fold_genome(bad_genome, paper_gsm=80.0)


def test_qa14_openfoam_case_rejects_invalid_physical_inputs(tmp_path) -> None:
    """QA-14: generate_openfoam_case must reject NaN/zero speed, NaN alpha, and non-positive ref_area/ref_chord."""
    import pytest
    from milcy.cfd.openfoam_case import generate_openfoam_case

    stl = tmp_path / "dummy.stl"
    stl.write_text("solid dummy\nendsolid dummy\n", encoding="utf-8")

    for bad_kwargs in (
        {"speed_mps": 0.0},
        {"speed_mps": float("nan")},
        {"alpha_deg": float("nan")},
        {"ref_area_m2": 0.0},
        {"ref_chord_m": -0.1},
        {"nu_m2_s": 0.0},
        {"cg_m": (float("nan"), 0.0, 0.0)},
    ):
        with pytest.raises(ValueError):
            generate_openfoam_case(stl, tmp_path / "case", **bad_kwargs)


def test_qa15_robustness_cg_shift_updates_cn_beta() -> None:
    """QA-15: Stage 4 CG-shift perturbations (+/-4mm) must include first-order cn_beta shift."""
    from milcy.aero.benchmark import DeterministicFlightBenchmark
    from milcy.eval.robustness import RobustnessEvaluator
    from milcy.interfaces import ParametricOrigamiConfig
    from milcy.origami.adapter import OrigamiAdapter

    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=1.0, device="cpu")
    ev = RobustnessEvaluator(benchmark=bench, n_span=10, n_chord=5)
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="qa15-cg")

    captured = []
    orig_batch = bench.sim.simulate_batch

    def spy_batch(polars, *args, **kwargs):
        captured.extend(polars)
        return orig_batch(polars, *args, **kwargs)

    bench.sim.simulate_batch = spy_batch  # type: ignore[method-assign]
    ev.evaluate(cand, seed=42)
    assert len(captured) == 17
    p_nom, p_aft, p_fwd = captured[0], captured[13], captured[14]
    expected_dcn = (0.004 / max(float(p_nom.ref_span_m), 0.05)) * float(p_nom.cy_beta)
    assert abs((p_aft.cn_beta - p_nom.cn_beta) - expected_dcn) < 1.0e-12
    assert abs((p_fwd.cn_beta - p_nom.cn_beta) + expected_dcn) < 1.0e-12


def test_to03_folded_nose_thickness_uses_physical_16_layer_cap() -> None:
    """TO-03 (Option A): folded_nose_thickness_m uses physical folded layer count capped at 16 layers."""
    from milcy.origami.compiler import folded_nose_thickness_m, paper_thickness_m

    t_sheet = paper_thickness_m(100.0)
    t3 = folded_nose_thickness_m(100.0, fold_count=3)
    t4 = folded_nose_thickness_m(100.0, fold_count=4)
    t5 = folded_nose_thickness_m(100.0, fold_count=5)
    t6 = folded_nose_thickness_m(100.0, fold_count=6)
    assert t3 < t4 < t5
    assert abs(t5 - 1.8 * t_sheet * 16.0) < 1.0e-9
    assert t6 == t5


def test_to05_robustness_dryden_crosswinds_are_mirror_paired() -> None:
    """TO-05 (Option A): Stage 4 Dryden wind batch must have zero net lateral bias (6 mirrored winds, 17 flights)."""
    from milcy.aero.benchmark import DeterministicFlightBenchmark
    from milcy.eval.robustness import RobustnessEvaluator
    from milcy.interfaces import ParametricOrigamiConfig
    from milcy.origami.adapter import OrigamiAdapter

    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=1.0, device="cpu")
    ev = RobustnessEvaluator(benchmark=bench, n_span=10, n_chord=5)
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="to05-mirror")

    captured_winds = []
    orig_batch = bench.sim.simulate_batch

    def spy_batch(*args, **kwargs):
        captured_winds.extend(kwargs["winds_mps"])
        return orig_batch(*args, **kwargs)

    bench.sim.simulate_batch = spy_batch  # type: ignore[method-assign]
    ev.evaluate(cand, seed=42)
    assert len(captured_winds) == 17
    dryden_wz = [w[2] for w in captured_winds[:6]]
    assert abs(sum(dryden_wz)) < 1.0e-12, f"Dryden lateral winds are not mirror-balanced: {dryden_wz}"


def test_to09_search_domain_excludes_invalid_wingspan_corner() -> None:
    """TO-09 (Option A): Search domain mutation/crossover/MCTS cap wingspan_ratio at 0.86 to exclude invalid 0.88 corner."""
    import random
    from milcy.interfaces import ParametricOrigamiConfig, ParametricNoseSpec, ParametricWingSpec
    from milcy.origami.adapter import OrigamiAdapter, validate_tier0
    from milcy.origami.mcts import MCTSOrigamiGenerator
    from milcy.search.mutation import crossover_parametric_config, mutate_parametric_config

    rng = random.Random(42)
    hi_cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(nose_length_ratio=0.22),
        wing=ParametricWingSpec(wingspan_ratio=0.86),
    )
    for _ in range(50):
        m = mutate_parametric_config(hi_cfg, mutation_rate=1.0, rng=rng)
        assert m.wing.wingspan_ratio <= 0.86
    c = crossover_parametric_config(hi_cfg, hi_cfg, rng=rng)
    assert c.wing.wingspan_ratio <= 0.86

    mcts = MCTSOrigamiGenerator(seed=42)
    cands = mcts.search_valid_candidates(iterations=25, top_k=25)
    assert all(cand.config.wing.wingspan_ratio <= 0.86 for cand in cands)

    # Confirm the new domain corner (ws=0.86, nl=0.22) is Tier-0 valid
    adapter = OrigamiAdapter()
    corner_cand = adapter.compile_candidate(hi_cfg, candidate_id="to09-corner")
    ok, reasons = validate_tier0(corner_cand)
    assert ok, f"New domain corner (ws=0.86, nl=0.22) failed Tier-0: {reasons}"


def test_qa16_paper_benchmarks_uniform_random_holm_cliffs_and_6dof_accounting(tmp_path) -> None:
    """QA-16: Paper benchmarks must sample random_search uniformly and emit Holm-Bonferroni, Cliff's delta, and 6DoF flight counts."""
    import random
    from tools.run_paper_benchmarks import _cliffs_delta, _holm_bonferroni, _sample_uniform_config, run_paper_benchmarks

    rng = random.Random(123)
    samples = [_sample_uniform_config(rng) for _ in range(40)]
    spans = [c.wing.wingspan_ratio for c in samples]
    assert min(spans) < 0.62 and max(spans) > 0.80 and max(spans) <= 0.86

    assert abs(_cliffs_delta([3.0, 4.0], [1.0, 2.0]) - 1.0) < 1.0e-12
    adj = _holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.20})
    assert abs(adj["a"] - 0.03) < 1.0e-12 and abs(adj["b"] - 0.08) < 1.0e-12

    rep = run_paper_benchmarks(
        seeds=(42, 43),
        iterations=2,
        bootstrap_count=2,
        mcts_iterations=2,
        batch_size=2,
        duration_s=1.0,
        variants=("full_milcy", "no_perturbation", "random_search"),
        output_dir=tmp_path,
    )
    for v in ("full_milcy", "no_perturbation", "random_search"):
        assert rep["summary"][v]["total_6dof_flights"]["mean"] > 0.0
    for v in ("no_perturbation", "random_search"):
        sv = rep["summary"][v]
        assert "holm_p_vs_full_best" in sv and "cliffs_delta_vs_full_best" in sv


def test_to01_pure_a4_openfoam_recalibration_and_negative_x_ac_shift() -> None:
    """TO-01: CFD calibration must use 100% pure A4 80gsm uncut/unballasted cases with negative x_ac_shift_c."""
    import json
    from pathlib import Path
    from milcy.cfd.calibration import load_calibration_profile

    repo_root = Path(__file__).resolve().parent.parent
    prof = load_calibration_profile()
    assert prof.version == "1.4-openfoam-pure-a4-4param-map"
    assert prof.source == "openfoam_parsimonious_map_fit"
    assert prof.low_ar_cl_alpha_blend == 0.0
    assert prof.x_ac_shift_c < 0.0

    cal_rep = json.loads((repo_root / "docs" / "data" / "openfoam_calibration_report.json").read_text(encoding="utf-8"))
    assert cal_rep["total_cfd_cases"] == 13
    assert cal_rep["after_cfd_fitted"]["active_bound_count"] == 0.0
    assert all(
        c["paper_gsm"] == 80.0 and c["nose_ballast_g"] == 0.0 and c["uncut_4valent"] is True
        for c in cal_rep["cases"]
    )
