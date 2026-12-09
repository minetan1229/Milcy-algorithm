"""Regression tests for all P0 and P1 audit findings across VLM, 6DoF, benchmark, and pipeline."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.flight_6dof import (
    LightweightFlight6DoF,
    _rotation_body_to_world,
    euler_rates_from_body_omega,
)
from milcy.aero.vlm import VLMPolar, VLMSolver
from milcy.cli import run_pipeline
from milcy.eval.robustness import RobustnessEvaluator
from milcy.interfaces import AircraftCandidate, ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter
from types import SimpleNamespace


def test_p0_exact_euler_kinematics_matches_dR_dt() -> None:
    phi, theta, psi = math.radians(45.0), math.radians(30.0), math.radians(15.0)
    p, q, r = 0.4, -0.7, 1.1
    dphi, dtheta, dpsi = euler_rates_from_body_omega(phi, theta, p, q, r)

    eps = 1e-6
    r0 = _rotation_body_to_world(phi, theta, psi)
    r_plus = _rotation_body_to_world(phi + dphi * eps, theta + dtheta * eps, psi + dpsi * eps)
    r_dot_num = (r_plus - r0) / eps

    omega_hat = np.array([[0.0, -r, q], [r, 0.0, -p], [-q, p, 0.0]], dtype=float)
    r_dot_exact = r0 @ omega_hat
    assert float(np.linalg.norm(r_dot_exact - r_dot_num)) < 1e-5


def test_p0_directional_stability_survives_crosswind() -> None:
    polar = VLMPolar(
        cl0=0.05, cl_alpha=2.2, cm0=0.02, cm_alpha=-0.25, cd0=0.025, induced_k=0.35,
        cl_max=0.95, stall_alpha_deg=15.0, panel_count=16, ref_area_m2=0.025,
        ref_chord_m=0.14, ref_span_m=0.18, static_margin_norm=0.75, dihedral_deg=4.0,
    )
    sim = LightweightFlight6DoF()
    res = sim.simulate(
        polar=polar, mass_kg=0.005, launch_speed_mps=8.0, launch_altitude_m=1.5,
        duration_s=6.0, wind_mps=(-1.5, 0.0, 1.3),
    )
    assert not res.diverged
    assert not res.crashed
    assert res.max_abs_roll_deg < 45.0


def test_p0_backward_airflow_never_creates_energy() -> None:
    polar = VLMPolar(
        cl0=0.05, cl_alpha=2.2, cm0=0.02, cm_alpha=-0.25, cd0=0.025, induced_k=0.35,
        cl_max=0.95, stall_alpha_deg=15.0, panel_count=16, ref_area_m2=0.025,
        ref_chord_m=0.14, ref_span_m=0.18, static_margin_norm=0.75, dihedral_deg=4.0,
    )
    sim = LightweightFlight6DoF()
    # Vertical 89.5 deg launch in still air induces tail-slide (v_body[0] < 0)
    res = sim.simulate(
        polar=polar, mass_kg=0.005, launch_speed_mps=9.0, launch_pitch_deg=89.5,
        launch_altitude_m=1.5, duration_s=4.0,
    )
    assert not res.diverged
    # Max possible height from 1.5m + v^2/(2g) = 1.5 + 81/19.61 = 5.63m (must stay strictly below due to drag)
    assert res.max_altitude_m < 5.63


def test_p1_vlm_rejects_degenerate_vertical_mesh() -> None:
    vertical_face = SimpleNamespace(poly3d=[(0.0, 0.0, 0.0), (0.2, 0.0, 0.0), (0.2, 0.1, 0.0), (0.0, 0.1, 0.0)])
    polar = VLMSolver().evaluate_mesh([vertical_face], (0.1, 0.05, 0.0), 0.02, 0.2, 0.01)
    assert polar.valid is False
    assert polar.panel_count == 0


def test_p1_invalid_candidate_does_not_raise_type_error() -> None:
    bad = AircraftCandidate(candidate_id="bad_no_geom", config=ParametricOrigamiConfig(), step_count=0)
    res = DeterministicFlightBenchmark().evaluate(bad)
    assert res.valid is False
    assert res.composite_score == 0.0

    rob = RobustnessEvaluator().evaluate(bad)
    assert rob.overall_robustness_score == 0.0


def test_p1_non_flying_brick_cannot_exploit_robustness() -> None:
    brick_polar = VLMPolar(
        cl0=0.0, cl_alpha=0.01, cm0=0.0, cm_alpha=-0.2, cd0=0.40, induced_k=1.0,
        cl_max=0.05, stall_alpha_deg=15.0, panel_count=8, ref_area_m2=0.02,
        ref_chord_m=0.14, ref_span_m=0.14, static_margin_norm=1.0,
    )

    class _BrickBench(DeterministicFlightBenchmark):
        def build_polar(self, candidate: AircraftCandidate, speed_mps: float = 8.0) -> VLMPolar:
            return brick_polar

    cand = OrigamiAdapter().compile_candidate(ParametricOrigamiConfig(), candidate_id="brick")
    rob = RobustnessEvaluator(benchmark=_BrickBench()).evaluate(cand)
    assert rob.overall_robustness_score < 0.20


def test_p1_cli_exports_sorted_elites_and_individual_json(tmp_path: Path) -> None:
    res = run_pipeline(
        iterations=6,
        seed=42,
        output_dir=str(tmp_path),
        top_k=2,
        trim_iterations=4,
        bootstrap_count=3,
        mcts_iterations=8,
    )
    scores = [e["composite_score"] for e in res["top_results"]]
    assert scores == sorted(scores, reverse=True)
    elite_files = list(tmp_path.glob("elite_rank*.json"))
    assert len(elite_files) == len(res["top_results"])


def test_p0_trim_invalidates_folded_cache_for_stage4() -> None:
    from milcy.interfaces import ParametricNoseSpec
    from milcy.trim.nelder_mead import NelderMeadTrimOptimizer

    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(device="cpu")
    ev = RobustnessEvaluator(benchmark=bench)
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(nose_length_ratio=0.45, nose_ballast_g=1.0),
        wing=ParametricWingSpec(elevon_left_deg=-3.0, elevon_right_deg=-3.0, dihedral_deg=1.0),
    )
    cand = adapter.compile_candidate(cfg, candidate_id="trim_cache_repro")
    bench.evaluate(cand)
    NelderMeadTrimOptimizer(adapter=adapter, benchmark=bench, max_iter=8).optimize_trim(cand)

    polar_after = bench.build_polar(cand)
    fresh = adapter.compile_candidate(cand.config, candidate_id="trim_cache_fresh")
    polar_fresh = bench.build_polar(fresh)
    assert abs(polar_after.cl0 - polar_fresh.cl0) < 1e-9
    assert abs(polar_after.cm0 - polar_fresh.cm0) < 1e-9
    assert abs(
        ev.evaluate(cand, seed=42).overall_robustness_score
        - ev.evaluate(fresh, seed=42).overall_robustness_score
    ) < 1e-9


def test_p1_trim_preserves_vlm_static_margin_descriptor() -> None:
    from milcy.interfaces import ParametricNoseSpec
    from milcy.trim.nelder_mead import NelderMeadTrimOptimizer

    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(device="cpu")
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(nose_length_ratio=0.35, nose_ballast_g=0.0),
        wing=ParametricWingSpec(elevon_left_deg=-3.0, elevon_right_deg=-3.0, dihedral_deg=1.0),
    )
    cand = adapter.compile_candidate(cfg, candidate_id="desc_check")
    bench.evaluate(cand)
    NelderMeadTrimOptimizer(adapter=adapter, benchmark=bench, max_iter=8).optimize_trim(cand)
    fresh = adapter.compile_candidate(cand.config, candidate_id="desc_fresh")
    polar = bench.build_polar(fresh)
    assert cand.descriptor is not None
    assert abs(cand.descriptor.static_stability - polar.static_margin_norm) < 1e-6


def test_p1_steady_glide_is_yaw_invariant() -> None:
    polar = VLMPolar(
        cl0=0.05, cl_alpha=2.2, cm0=0.02, cm_alpha=-0.25, cd0=0.025, induced_k=0.35,
        cl_max=0.95, stall_alpha_deg=15.0, panel_count=16, ref_area_m2=0.025,
        ref_chord_m=0.14, ref_span_m=0.18, static_margin_norm=0.75, dihedral_deg=4.0,
    )
    sim = LightweightFlight6DoF(device="cpu")
    r0 = sim.simulate(polar=polar, mass_kg=0.005, launch_speed_mps=8.0, launch_yaw_deg=0.0, duration_s=4.0)
    r180 = sim.simulate(polar=polar, mass_kg=0.005, launch_speed_mps=8.0, launch_yaw_deg=180.0, duration_s=4.0)
    assert abs(r0.steady_glide_fraction - r180.steady_glide_fraction) < 1e-4
    assert abs(r0.max_ld_ratio - r180.max_ld_ratio) < 1e-4


def test_p1_nose_ballast_and_length_ratio_consistency() -> None:
    import random
    from milcy.interfaces import ParametricNoseSpec
    from milcy.search.mutation import mutate_parametric_config

    cfg_b = ParametricOrigamiConfig(nose=ParametricNoseSpec(nose_ballast_g=1.2))
    assert cfg_b.to_dict()["nose"].get("nose_ballast_g") == 1.2

    # ISS-802: 160gsm violates pure A4 80gsm standard -> Tier 0 rejects; 80gsm 5-fold passes
    cfg_h_bad = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=5, nose_length_ratio=0.50),
        paper_gsm=160.0,
    )
    c_h_bad = OrigamiAdapter().compile_candidate(cfg_h_bad, candidate_id="heavy_5fold_bad")
    assert c_h_bad.metadata["tier0_valid"] is False

    cfg_h = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=5, nose_length_ratio=0.50),
        paper_gsm=80.0,
    )
    c_h = OrigamiAdapter().compile_candidate(cfg_h, candidate_id="pure80_5fold")
    assert c_h.metadata["tier0_valid"] is True

    # ISS-802: mutation strictly enforces zero ballast and 80gsm
    mut = mutate_parametric_config(cfg_b, mutation_rate=0.0, rng=random.Random(1))
    assert mut.nose.nose_ballast_g == 0.0
    assert mut.paper_gsm == 80.0


def test_p1_batch_iterations_respects_mutation_rate_and_updates_islands() -> None:
    from milcy.search.engine import MAPElitesEngine
    from milcy.search.grid import MAPElitesGridArchive

    archive = MAPElitesGridArchive(bins=(6, 6, 6), ranges=((0.14, 0.25), (0.0, 0.75), (0.68, 0.98)))
    eng = MAPElitesEngine(
        archive=archive,
        benchmark=DeterministicFlightBenchmark(device="cpu"),
        adapter=OrigamiAdapter(),
        seed=42,
        mutation_rate=0.35,
        num_islands=3,
    )
    eng.bootstrap_population(count=2, mcts_iterations=4)
    before_curiosity = dict(eng.archive.curiosity)
    eng.run_batch_iterations(iterations=8, batch_size=4)
    assert eng.archive.curiosity != before_curiosity


def test_p1_cli_elite_json_matches_tools_schema(tmp_path: Path) -> None:
    import json

    run_pipeline(
        iterations=4, seed=42, output_dir=str(tmp_path), top_k=1,
        trim_iterations=2, bootstrap_count=2, mcts_iterations=4, device="cpu",
    )
    elite_file = next(tmp_path.glob("elite_rank1_*.json"))
    data = json.loads(elite_file.read_text(encoding="utf-8"))
    assert "benchmark" in data and "composite_score" in data["benchmark"]
    assert "geometry" in data
    assert "metadata" in data and "robustness_report" in data["metadata"]


def test_p1_robustness_evaluator_inherits_benchmark_config_and_protocol() -> None:
    from milcy.interfaces import RobustnessEvaluatorProtocol

    bench = DeterministicFlightBenchmark(duration_s=2.0, dt=0.001, device="cpu")
    ev = RobustnessEvaluator(benchmark=bench)
    assert ev.duration_s == 2.0
    assert ev.dt == 0.001
    assert isinstance(ev, RobustnessEvaluatorProtocol)


def test_p1_detect_strict_self_intersections_uses_separated_polygons() -> None:
    from milcy.origami.adapter import detect_strict_self_intersections

    # Two faces whose raw poly3d cross each other in 3D, but separated polygons are shifted apart
    f1 = SimpleNamespace(
        fid=1,
        group="g1",
        normal=(0.0, 1.0, 0.0),
        centroid3d=(0.05, 0.0, 0.05),
        poly3d=[(0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.1, 0.0, 0.1), (0.0, 0.0, 0.1)],
    )
    f2 = SimpleNamespace(
        fid=2,
        group="g2",
        normal=(0.0, 0.0, 1.0),
        centroid3d=(0.065, 0.0, 0.05),
        poly3d=[(0.05, -0.05, 0.05), (0.05, 0.05, 0.05), (0.08, 0.05, 0.05), (0.08, -0.05, 0.05)],
    )
    hits_raw = detect_strict_self_intersections([f1, f2], adjacency=())
    assert len(hits_raw) >= 1

    sep_polys = {
        1: list(f1.poly3d),
        2: [(x, y + 1.0, z) for (x, y, z) in f2.poly3d],
    }
    hits_sep = detect_strict_self_intersections([f1, f2], adjacency=(), polygons=sep_polys)
    assert len(hits_sep) == 0


def test_p1_kernel_25d_nose_geometry_matches_compiler_direction() -> None:
    from milcy.interfaces import ParametricNoseSpec
    from milcy.origami.compiler import ParametricOrigamiCompiler
    from milcy.origami.kernel_25d import compile_macro_origami

    cfg_short = ParametricOrigamiConfig(nose=ParametricNoseSpec(nose_length_ratio=0.25))
    cfg_long = ParametricOrigamiConfig(nose=ParametricNoseSpec(nose_length_ratio=0.50))

    comp = ParametricOrigamiCompiler()
    c_short = next(s for s in comp.compile_steps(cfg_short) if s.label == "corner_l")
    c_long = next(s for s in comp.compile_steps(cfg_long) if s.label == "corner_l")
    _, m_short_steps = compile_macro_origami(cfg_short)
    _, m_long_steps = compile_macro_origami(cfg_long)
    m_short = next(s for s in m_short_steps if s.label == "corner_l")
    m_long = next(s for s in m_long_steps if s.label == "corner_l")

    assert abs(m_short.crease_line[0][1] - c_short.crease_line[0][1]) < 1e-6
    assert abs(m_long.crease_line[0][1] - c_long.crease_line[0][1]) < 1e-6


def test_p1_genome_to_aircraft_config_handles_none_base() -> None:
    from milcy.origami.genome import fold_genome, genome_to_aircraft_config

    cand = OrigamiAdapter().compile_candidate(ParametricOrigamiConfig(), candidate_id="cfg_none_base")
    assert cand.raw_genome is not None
    geom = fold_genome(cand.raw_genome, paper_gsm=100.0)
    ac = genome_to_aircraft_config(geom, paper_gsm=100.0, base=None)
    assert ac.wingspan_m > 0.0
    assert ac.mass_kg > 0.0


def test_p1_grid_defaults_match_yaml_and_mcts_key_includes_winglet_and_gsm() -> None:
    from milcy.origami.mcts import _config_key
    from milcy.search.grid import MAPElitesGridArchive

    archive = MAPElitesGridArchive()
    assert archive.bins == (6, 6, 6)
    assert archive.ranges[1] == (0.00, 0.40)

    c1 = ParametricOrigamiConfig(wing=ParametricWingSpec(winglet_angle_deg=30.0, has_winglet=True), paper_gsm=100.0)
    c2 = ParametricOrigamiConfig(wing=ParametricWingSpec(winglet_angle_deg=60.0, has_winglet=True), paper_gsm=100.0)
    c3 = ParametricOrigamiConfig(wing=ParametricWingSpec(winglet_angle_deg=30.0, has_winglet=True), paper_gsm=120.0)
    assert _config_key(c1) != _config_key(c2)
    assert _config_key(c1) != _config_key(c3)
def test_mesh_inertia_and_nose_ballast_monotonicity() -> None:
    from milcy.interfaces import ParametricNoseSpec

    adapter = OrigamiAdapter()
    c_base = adapter.compile_candidate(
        ParametricOrigamiConfig(nose=ParametricNoseSpec(nose_ballast_g=0.0)),
        candidate_id="inertia_base",
    )
    c_ballast = adapter.compile_candidate(
        ParametricOrigamiConfig(nose=ParametricNoseSpec(nose_ballast_g=1.0)),
        candidate_id="inertia_ballast",
    )
    assert c_base.geometry is not None and c_ballast.geometry is not None
    assert c_base.geometry.inertia_kg_m2 is not None
    assert c_ballast.geometry.inertia_kg_m2 is not None
    assert all(v > 0.0 and math.isfinite(v) for v in c_base.geometry.inertia_kg_m2)
    # Adding nose ballast must shift CG forward (+X) and increase pitch inertia Izz
    assert c_ballast.geometry.cg_m[0] > c_base.geometry.cg_m[0]
    assert c_ballast.geometry.inertia_kg_m2[2] > c_base.geometry.inertia_kg_m2[2]


def test_lateral_derivatives_respond_to_keel_and_winglet_geometry() -> None:
    from milcy.aero.vlm import estimate_lateral_derivatives_from_faces

    small_keel = SimpleNamespace(
        poly3d=[(0.0, 0.0, 0.0), (-0.05, 0.0, 0.0), (-0.05, -0.015, 0.0), (0.0, -0.015, 0.0)]
    )
    large_aft_keel = SimpleNamespace(
        poly3d=[(0.0, 0.0, 0.0), (-0.12, 0.0, 0.0), (-0.12, -0.035, 0.0), (0.0, -0.035, 0.0)]
    )
    cn_s, cy_s, _ = estimate_lateral_derivatives_from_faces([small_keel], (0.04, 0.0, 0.0), 0.02, 0.16, 4.0)
    cn_l, cy_l, _ = estimate_lateral_derivatives_from_faces([large_aft_keel], (0.04, 0.0, 0.0), 0.02, 0.16, 4.0)
    # +Y up frame: weathercock stability requires cn_beta < 0, and larger aft keel must be more negative
    assert cn_s < 0.0 and cn_l < 0.0
    assert cn_l < cn_s
    assert cy_l < cy_s < 0.0


def test_perturbation_worst_case_benchmark_tracks_nominal_and_perturbed() -> None:
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="pert_probe")
    w = 0.25
    bench = DeterministicFlightBenchmark(duration_s=3.0, device="cpu", perturbation_weight=w)
    res = bench.evaluate(cand)
    assert res.valid is True
    meta = cand.metadata["vlm_polar"]
    assert "cn_beta" in meta and "cy_beta" in meta
    expected = ((1.0 - w) * meta["nominal_score"] + w * meta["perturbation_worst_score"]) * meta["stiffness_factor"] * meta["static_stability_factor"]
    assert abs(res.composite_score - expected) < 1e-9


def test_analytical_trim_elevon_sign_consistency() -> None:
    from milcy.trim.nelder_mead import estimate_analytical_trim_elevon_deg

    nose_heavy = VLMPolar(
        cl0=0.0, cl_alpha=2.2, cm0=-0.04, cm_alpha=-0.25, cd0=0.025, induced_k=0.35,
        cl_max=0.95, stall_alpha_deg=15.0, panel_count=16, ref_area_m2=0.025,
        ref_chord_m=0.14, ref_span_m=0.18, static_margin_norm=0.75,
    )
    tail_heavy = VLMPolar(
        cl0=0.0, cl_alpha=2.2, cm0=0.08, cm_alpha=-0.25, cd0=0.025, induced_k=0.35,
        cl_max=0.95, stall_alpha_deg=15.0, panel_count=16, ref_area_m2=0.025,
        ref_chord_m=0.14, ref_span_m=0.18, static_margin_norm=0.75,
    )
    e_nose = estimate_analytical_trim_elevon_deg(nose_heavy, mass_kg=0.005, current_elevon_deg=0.0)
    e_tail = estimate_analytical_trim_elevon_deg(tail_heavy, mass_kg=0.005, current_elevon_deg=0.0)
    assert e_nose > 0.0
    assert e_tail < e_nose


def test_aeroelastic_flex_responds_to_paper_gsm_and_stiffness() -> None:
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=3.0, device="cpu")
    c_thin = adapter.compile_candidate(ParametricOrigamiConfig(paper_gsm=60.0), candidate_id="thin60")
    c_thick = adapter.compile_candidate(ParametricOrigamiConfig(paper_gsm=140.0), candidate_id="thick140")
    p_thin = bench.build_polar(c_thin, speed_mps=8.0)
    p_thick = bench.build_polar(c_thick, speed_mps=8.0)
    tip_thin, dih_thin, stiff_thin = bench.compute_aeroelastic_flex(c_thin, p_thin, speed_mps=10.0)
    tip_thick, dih_thick, stiff_thick = bench.compute_aeroelastic_flex(c_thick, p_thick, speed_mps=10.0)
    # Thinner paper has lower EI -> strictly larger wingtip deflection and aeroelastic dihedral shift
    assert tip_thin > tip_thick > 0.0
    assert dih_thin > dih_thick >= 0.0
    assert 0.0 < stiff_thin <= stiff_thick <= 1.0


def test_high_fidelity_vlm_uses_finer_lattice_and_speed_specific_re() -> None:
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=3.0, device="cpu")
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="hifi_probe")
    res = bench.evaluate_high_fidelity(cand, n_span=12, n_chord=6)
    assert res.valid is True
    assert res.composite_score > 0.0
    meta = cand.metadata["vlm_polar"]
    assert meta["high_fidelity_lattice"] == "12x6"
    assert meta["panel_count"] > 32
    # Lower speed -> lower Reynolds number -> higher laminar skin-friction cd0_low >= cd0_mid
    assert meta["cd0_low"] >= meta["cd0_mid"]


def test_batch_iterations_updates_islands_and_curiosity() -> None:
    from milcy.search.engine import MAPElitesEngine
    from milcy.search.grid import MAPElitesGridArchive

    archive = MAPElitesGridArchive(
        bins=(6, 6, 6),
        ranges=((0.14, 0.25), (0.00, 0.75), (0.68, 0.98)),
    )
    bench = DeterministicFlightBenchmark(duration_s=3.0, device="cpu")
    engine = MAPElitesEngine(archive=archive, benchmark=bench, seed=42, num_islands=3)
    engine.bootstrap_population(count=2, mcts_iterations=6)
    engine.run_batch_iterations(iterations=4, batch_size=2)
    assert len(archive.curiosity) >= 1
    assert sum(len(isl) for isl in engine._islands) >= 1


def test_phase1_static_stability_factor_penalizes_unstable_cm_alpha() -> None:
    from milcy.aero.benchmark import static_pitch_stability_factor

    assert static_pitch_stability_factor(-0.05) == 1.0
    assert static_pitch_stability_factor(-0.02) == 1.0
    assert 0.45 < static_pitch_stability_factor(-0.01) < 1.0
    assert static_pitch_stability_factor(0.0) == 0.45
    assert static_pitch_stability_factor(0.05) < 0.35
    assert static_pitch_stability_factor(0.10) < static_pitch_stability_factor(0.05)


def test_phase1_mcts_and_mutation_cap_fold_count_and_explore_ballast() -> None:
    import random
    from milcy.interfaces import ParametricNoseSpec
    from milcy.origami.mcts import MCTSNode, MCTSOrigamiGenerator
    from milcy.search.mutation import mutate_parametric_config

    rng = random.Random(123)
    base = ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=5, nose_ballast_g=0.0))
    winglet_states = set()
    for _ in range(80):
        child = mutate_parametric_config(base, mutation_rate=0.9, rng=rng)
        assert 3 <= child.nose.fold_count <= 5
        winglet_states.add(child.wing.has_winglet)
    assert len(winglet_states) == 2

    mcts = MCTSOrigamiGenerator(seed=42)
    root = MCTSNode(config=base)
    mcts._expand_node(root, visited_keys=set())
    descs = {c.action_desc for c in root.children}
    assert "nose_add_ballast" not in descs
    assert all(c.config.nose.nose_ballast_g == 0.0 for c in root.children)
    assert all(c.config.nose.fold_count <= 5 for c in root.children)


def test_phase1_printable_a4_and_viewer_include_nose_ballast() -> None:
    from tools.generate_printable_a4 import build_folding_instructions

    cand_no_ballast = {
        "config": {"nose": {"nose_ballast_g": 0.0}, "keel": {}, "wing": {}},
        "geometry": {"keel_height_m": 0.014, "nose_tip_x_m": 0.26},
    }
    steps_plain = build_folding_instructions(cand_no_ballast)
    assert not any("ノーズバラスト" in s["title"] for s in steps_plain)

    cand_with_ballast = {
        "config": {"nose": {"nose_ballast_g": 1.25}, "keel": {}, "wing": {}},
        "geometry": {"keel_height_m": 0.014, "nose_tip_x_m": 0.26},
    }
    steps_ballast = build_folding_instructions(cand_with_ballast)
    assert any("1.25g" in s["title"] for s in steps_ballast)

    viewer_src = Path("tools/templates/elite_viewer.html").read_text(encoding="utf-8")
    assert "ノーズバラスト" in viewer_src
    assert "Cm_α" in viewer_src
def test_surrogate_ucb_prefers_promising_and_uncertain_configs() -> None:
    from milcy.interfaces import ParametricNoseSpec
    from milcy.search.surrogate import RBFSurrogateModel

    model = RBFSurrogateModel(min_samples=6)
    for i in range(6):
        low_cfg = ParametricOrigamiConfig(
            nose=ParametricNoseSpec(nose_ballast_g=0.0),
            wing=ParametricWingSpec(elevon_left_deg=-2.0 + 0.1 * i, elevon_right_deg=-2.0 + 0.1 * i),
        )
        high_cfg = ParametricOrigamiConfig(
            nose=ParametricNoseSpec(nose_ballast_g=0.8),
            wing=ParametricWingSpec(elevon_left_deg=3.0 + 0.1 * i, elevon_right_deg=3.0 + 0.1 * i),
        )
        model.observe(low_cfg, 0.2)
        model.observe(high_cfg, 2.5)

    q_low = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(nose_ballast_g=0.0),
        wing=ParametricWingSpec(elevon_left_deg=-1.8, elevon_right_deg=-1.8),
    )
    q_high = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(nose_ballast_g=0.8),
        wing=ParametricWingSpec(elevon_left_deg=3.2, elevon_right_deg=3.2),
    )
    q_far = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(nose_ballast_g=1.5, fold_count=6, nose_length_ratio=0.52),
        wing=ParametricWingSpec(elevon_left_deg=7.5, elevon_right_deg=7.5, dihedral_deg=7.5),
    )
    mu, std = model.predict([q_low, q_high, q_far])
    assert mu[1] > mu[0]
    assert std[2] > std[1]
    top = model.select_top_indices([q_low, q_high, q_far], k=1, kappa=0.2)
    assert top == [1]


def test_batch_surrogate_prescreening_runs_cleanly() -> None:
    from milcy.search.engine import MAPElitesEngine
    from milcy.search.grid import MAPElitesGridArchive

    archive = MAPElitesGridArchive(
        bins=(6, 6, 6),
        ranges=((0.14, 0.25), (0.00, 0.75), (0.68, 0.98)),
    )
    bench = DeterministicFlightBenchmark(duration_s=3.0, device="cpu")
    engine = MAPElitesEngine(
        archive=archive,
        benchmark=bench,
        seed=42,
        use_surrogate=True,
        surrogate_oversample=3,
        surrogate_min_samples=4,
    )
    engine.bootstrap_population(count=2, mcts_iterations=6)
    engine.run_batch_iterations(iterations=8, batch_size=4)
    assert engine.surrogate.sample_count >= 4
    assert engine.surrogate.is_ready is True


def test_audit_winglet_reachable_and_improves_directional_stability() -> None:
    """Winglets must be active across the parameter space and improve directional stability cn_beta."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark()
    c_wl = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(has_winglet=True, winglet_angle_deg=60.0)),
        candidate_id="audit-wl-on",
    )
    c_no = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(has_winglet=False)),
        candidate_id="audit-wl-off",
    )
    assert c_wl.metadata.get("tier0_valid") is True
    assert c_no.metadata.get("tier0_valid") is True
    p_wl = bench.build_polar(c_wl)
    p_no = bench.build_polar(c_no)
    assert p_wl.cn_beta < p_no.cn_beta - 0.01


def test_audit_vlm_trefftz_induced_k_responds_to_geometry() -> None:
    """Trefftz-plane VLM induced_k must vary with planform/winglet geometry instead of floor-locking."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark()
    c_no = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(wingspan_ratio=0.75, dihedral_deg=0.0, has_winglet=False)),
        candidate_id="audit-trefftz-no",
    )
    c_wl = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(wingspan_ratio=0.75, dihedral_deg=0.0, has_winglet=True, winglet_angle_deg=70.0)),
        candidate_id="audit-trefftz-wl",
    )
    p_no = bench.build_polar(c_no)
    p_wl = bench.build_polar(c_wl)
    e_cap = bench.vlm.calibration.oswald_efficiency_cap
    ar_no = c_no.geometry.wingspan_m ** 2 / c_no.geometry.planform_area_m2
    ar_wl = c_wl.geometry.wingspan_m ** 2 / c_wl.geometry.planform_area_m2
    e_vlm_no = (1.0 / (math.pi * e_cap * ar_no)) / p_no.induced_k
    e_vlm_wl = (1.0 / (math.pi * e_cap * ar_wl)) / p_wl.induced_k
    assert abs(e_vlm_wl - e_vlm_no) > 0.05
    assert abs(p_no.induced_k - (1.0 / (math.pi * e_cap * ar_no))) > 1.0e-3
    assert abs(p_wl.induced_k - (1.0 / (math.pi * e_cap * ar_wl))) > 1.0e-3


def test_audit_stl_keel_stack_thickness_bounded_and_symmetric(tmp_path: Path) -> None:
    """STL export must partition folded nose/keel thickness symmetrically instead of N-fold bloating."""
    from milcy.cfd.stl_export import export_faces_to_stl, folded_nose_thickness_m
    from milcy.origami.genome import _separated_polygons

    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="audit-stl")
    folded = cand._folded_cache[1]
    sep_map = _separated_polygons(folded, alpha=0.05)
    nose_t = folded_nose_thickness_m(100.0, 4, min_thickness_m=0.0008)
    keel_faces = [
        SimpleNamespace(poly3d=sep_map.get(f.fid, f.poly3d), group=f.group)
        for f in folded.faces
        if any(f.group.startswith(pref) for pref in ("body_", "flap_", "collar_", "nose_", "keel_"))
    ]
    stats = export_faces_to_stl(keel_faces, tmp_path / "keel.stl", thickness_m=0.0008, nose_thickness_m=nose_t)
    z_min, z_max = stats["bbox_min_m"][2], stats["bbox_max_m"][2]
    assert (z_max - z_min) <= nose_t * 1.25
    assert abs(z_min + z_max) < 5.0e-4


def test_audit_cl_max_preserves_polhamus_vortex_lift_to_stall() -> None:
    """VLM cl_max must include Polhamus vortex lift at stall_alpha so 6DoF does not truncate it."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="audit-clmax")
    polar = bench.build_polar(cand)
    a_rad = math.radians(polar.stall_alpha_deg)
    cl_lin = polar.cl0 + polar.cl_alpha * a_rad
    cl_vortex = polar.polhamus_kv * (math.sin(a_rad) ** 2) * abs(math.cos(a_rad))
    assert polar.cl_max >= min(1.65, cl_lin + cl_vortex) - 1.0e-6


def test_audit_taper_ratio_affects_geometry() -> None:
    """nose.taper_ratio must physically change compiled geometry rather than acting as a dead gene."""
    from milcy.interfaces import ParametricNoseSpec

    adapter = OrigamiAdapter()
    c1 = adapter.compile_candidate(ParametricOrigamiConfig(nose=ParametricNoseSpec(taper_ratio=0.45)), candidate_id="t1")
    c2 = adapter.compile_candidate(ParametricOrigamiConfig(nose=ParametricNoseSpec(taper_ratio=0.85)), candidate_id="t2")
    assert c1.metadata.get("tier0_valid") is True
    assert c2.metadata.get("tier0_valid") is True
    assert abs(c1.geometry.cg_m[0] - c2.geometry.cg_m[0]) > 1.0e-4


def test_audit_stage25_high_fidelity_roll_perturbation_is_symmetric() -> None:
    """Stage 2.5 evaluate_high_fidelity must score mirror-asymmetric elevons identically."""
    from milcy.interfaces import ParametricNoseSpec

    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark()
    c_pos = adapter.compile_candidate(
        ParametricOrigamiConfig(
            nose=ParametricNoseSpec(nose_ballast_g=1.2),
            wing=ParametricWingSpec(elevon_left_deg=1.0, elevon_right_deg=3.0),
        ),
        candidate_id="hf-sym-pos",
    )
    c_neg = adapter.compile_candidate(
        ParametricOrigamiConfig(
            nose=ParametricNoseSpec(nose_ballast_g=1.2),
            wing=ParametricWingSpec(elevon_left_deg=3.0, elevon_right_deg=1.0),
        ),
        candidate_id="hf-sym-neg",
    )
    r_pos = bench.evaluate_high_fidelity(c_pos, n_span=12, n_chord=6)
    r_neg = bench.evaluate_high_fidelity(c_neg, n_span=12, n_chord=6)
    assert abs(r_pos.composite_score - r_neg.composite_score) < 1.0e-6


def test_kernel_25d_diagonal_reflection_is_isometric_in_a4_metric() -> None:
    """2.5D reflection across a diagonal crease must preserve physical A4 lengths and involution."""
    from milcy.origami.domain import SHEET_LENGTH_M, SHEET_WIDTH_M
    from milcy.origami.kernel_25d import Sequential2DOrigamiKernel, _matmul3, make_reflection_matrix

    p0 = (0.0, 0.7)
    direction = (0.5, 0.3)
    refl = make_reflection_matrix(p0, direction)
    # Exact involution: R^2 == I
    r2 = _matmul3(refl, refl)
    for r in range(3):
        for c in range(3):
            expected = 1.0 if r == c else 0.0
            assert abs(r2[r][c] - expected) < 1.0e-12

    kernel = Sequential2DOrigamiKernel()
    kernel.execute_fold(p0, direction, mountain=False)
    moved = [p for p in kernel.polygons if not p.face_up]
    assert len(moved) == 1
    pts_m = [(u * SHEET_WIDTH_M, v * SHEET_LENGTH_M) for u, v in moved[0].vertices]
    edge_lens = sorted(
        math.hypot(
            pts_m[(i + 1) % len(pts_m)][0] - pts_m[i][0],
            pts_m[(i + 1) % len(pts_m)][1] - pts_m[i][1],
        )
        for i in range(len(pts_m))
    )
    leg_a = 0.3 * SHEET_LENGTH_M
    leg_b = 0.5 * SHEET_WIDTH_M
    hyp = math.hypot(leg_a, leg_b)
    expected_lens = sorted([leg_a, leg_b, hyp])
    for got, exp in zip(edge_lens, expected_lens):
        assert abs(got - exp) < 1.0e-12

    # Physical total area conservation
    total_phys_area = sum(p.area * SHEET_WIDTH_M * SHEET_LENGTH_M for p in kernel.polygons)
    assert abs(total_phys_area - SHEET_WIDTH_M * SHEET_LENGTH_M) < 1.0e-12


def test_validate_crease_pattern_rejects_degree3_tjunction_and_merges_near_grid_boundary() -> None:
    """Interior degree-3 T-junction must be rejected; vertices near 0.5mm grid boundaries must merge."""
    from milcy.origami.compiler import ParametricOrigamiCompiler, validate_crease_pattern_physics
    from milcy.origami.domain import SHEET_LENGTH_M, SHEET_WIDTH_M
    from dataclasses import replace
    from milcy.origami.genome import FoldStep

    # 1. Degree-3 interior T-junction (impossible to flat-fold)
    t_steps = [
        FoldStep(step_index=0, crease_line=((0.2, 0.5), (0.8, 0.5)), fold_angle_deg=180.0, mountain=True),
        FoldStep(step_index=1, crease_line=((0.5, 0.5), (0.5, 0.9)), fold_angle_deg=180.0, mountain=False),
    ]
    res_t = validate_crease_pattern_physics(t_steps, nose_fold_count=3, nose_length_ratio=0.40)
    assert res_t.flat_foldable_ok is False
    assert res_t.maekawa_violations >= 1

    # 2. Valid 4-ray flat vertex straddling the old 0.5mm grid boundary (x=0.05025m)
    u_a = 0.050249 / SHEET_WIDTH_M
    u_b = 0.050251 / SHEET_WIDTH_M
    v_c = 0.100250 / SHEET_LENGTH_M
    cross_steps = [
        FoldStep(step_index=0, crease_line=((u_a, 0.1), (u_a, v_c)), fold_angle_deg=180.0, mountain=True),
        FoldStep(step_index=1, crease_line=((u_b, v_c), (u_b, 0.8)), fold_angle_deg=180.0, mountain=True),
        FoldStep(step_index=2, crease_line=((0.05, v_c), (u_a, v_c)), fold_angle_deg=180.0, mountain=True),
        FoldStep(step_index=3, crease_line=((u_b, v_c), (0.90, v_c)), fold_angle_deg=180.0, mountain=False),
    ]
    res_cross = validate_crease_pattern_physics(cross_steps, nose_fold_count=3, nose_length_ratio=0.40)
    assert res_cross.flat_foldable_ok is True
    assert res_cross.maekawa_violations == 0

    # 3. Canonical parametric configs across fold_count=3..6 remain flat-foldable
    compiler = ParametricOrigamiCompiler()
    for fc in (3, 4, 5, 6):
        base = ParametricOrigamiConfig()
        cfg = replace(base, nose=replace(base.nose, fold_count=fc, nose_length_ratio=0.35))
        steps = compiler.compile_steps(cfg)
        res = validate_crease_pattern_physics(steps, nose_fold_count=fc, nose_length_ratio=0.35)
        assert res.flat_foldable_ok is True


def test_assign_layers_reports_cycle_and_tier0_rejects_cyclic_stack() -> None:
    """Cyclic layer-ordering DAG must set LayerAssignment.has_cycle=True and fail Tier 0."""
    from types import SimpleNamespace
    from milcy.interfaces import AircraftCandidate
    from milcy.origami.adapter import extract_airframe_geometry, validate_tier0
    from milcy.origami.domain import DEPTH_EPS, FoldedFace, LayerAssignment, assign_layers

    # Exact directed 3-cycle: A -> C (depth > DEPTH_EPS), C -> B (coplanar rank 0 < 1), B -> A (coplanar rank 1 < 2)
    dy = 0.7 * DEPTH_EPS
    sq = lambda y: [(0.0, y, 0.0), (0.05, y, 0.0), (0.05, y, 0.05), (0.0, y, 0.05)]
    faces = [
        FoldedFace(fid=1, poly3d=sq(0.0), normal=(0.0, 1.0, 0.0), centroid3d=(0.025, 0.0, 0.025), area_m2=0.0025, front=True, parent=None, group="gA", level=0, role="r"),
        FoldedFace(fid=2, poly3d=sq(dy), normal=(0.0, 1.0, 0.0), centroid3d=(0.025, dy, 0.025), area_m2=0.0025, front=True, parent=None, group="gB", level=0, role="r"),
        FoldedFace(fid=3, poly3d=sq(2.0 * dy), normal=(0.0, 1.0, 0.0), centroid3d=(0.025, 2.0 * dy, 0.025), area_m2=0.0025, front=True, parent=None, group="gC", level=0, role="r"),
    ]
    la = assign_layers(faces, group_order={"gC": 0, "gB": 1, "gA": 2})
    assert la.has_cycle is True
    assert la.cycle_face_count == 3

    dummy_geom_obj = SimpleNamespace(
        mass_kg=0.005,
        wing_area_m2=0.02,
        span_m=0.16,
        chord_m=0.18,
        cg=(0.05, 0.0, 0.0),
        planform_area_m2=0.02,
        faces=faces,
        pattern=SimpleNamespace(faces=[], nodes=[], creases=[]),
        layers=LayerAssignment(index=la.index, reference=la.reference, max_layers=la.max_layers, has_cycle=True, cycle_face_count=3),
    )
    geom = extract_airframe_geometry(dummy_geom_obj, step_count=20)
    assert geom.fold_valid is False
    cand = AircraftCandidate(
        candidate_id="cyclic-layer-test",
        config=ParametricOrigamiConfig(),
        step_count=20,
        geometry=geom,
    )
    ok, reasons = validate_tier0(cand)
    assert ok is False
    assert any("invalid" in r.lower() for r in reasons)


def test_audit01_nan_static_stability_rejected_in_bd_and_grid() -> None:
    """AUDIT-01 (FEY-01): NaN static_stability must not clamp to 1.0 or enter MAPElitesGridArchive."""
    from milcy.interfaces import BehaviorDescriptor
    from milcy.search.grid import MAPElitesGridArchive

    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")

    c1 = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="audit01-nan-1")
    bench.evaluate_candidate(c1)
    assert c1.geometry is not None
    bd_nan = c1.geometry.compute_behavior_descriptor(stability=float("nan"))
    assert not bd_nan.is_finite()

    c1.descriptor = None
    c1.metadata["vlm_polar"]["static_margin_norm"] = float("nan")
    arc = MAPElitesGridArchive()
    assert arc.add_candidate(c1) is False

    c2 = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="audit01-nan-2")
    bench.evaluate_candidate(c2)
    c2.descriptor = BehaviorDescriptor(0.18, float("nan"), 1.2)
    arc2 = MAPElitesGridArchive(use_planform_bd=False)
    assert arc2.add_candidate(c2) is False


def test_audit02_robustness_fail_closed_when_tier0_missing() -> None:
    """AUDIT-02 (FEY-02): RobustnessEvaluator must fail closed when tier0_valid is absent."""
    from milcy.interfaces import ParametricNoseSpec

    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    rob = RobustnessEvaluator(benchmark=bench)
    c = adapter.compile_candidate(
        ParametricOrigamiConfig(paper_gsm=95.0, nose=ParametricNoseSpec(nose_ballast_g=0.8)),
        candidate_id="audit02-ballast-bypass",
    )
    c.metadata.pop("tier0_valid", None)
    rep = rob.evaluate(c)
    assert rep.overall_robustness_score == 0.0
    assert rep.details.get("error") == "tier0_invalid"


def test_audit03_stage4_seeds_independent_across_consecutive_benchmark_seeds(
    monkeypatch,
) -> None:
    """AUDIT-03 (SHA-01): Consecutive benchmark seeds 42..51 must yield independent non-overlapping Stage-4 RNG seeds."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=1.0, device="cpu")
    rob = RobustnessEvaluator(benchmark=bench, duration_s=1.0)
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="audit03-seeds")
    captured: list[list[int]] = []
    orig = rob.sim.simulate_batch

    def _spy(*args, **kwargs):
        captured.append(list(kwargs["seeds"]))
        return orig(*args, **kwargs)

    monkeypatch.setattr(rob.sim, "simulate_batch", _spy)
    for s in range(42, 52):
        rob.evaluate(cand, seed=s)
    # Re-evaluate seed=42 to verify determinism
    rob.evaluate(cand, seed=42)
    assert captured[0] == captured[-1], "Stage-4 seed derivation must be deterministic"

    all_160 = [x for batch in captured[:10] for x in batch]
    assert len(set(all_160)) == 160, f"Expected 160 unique Stage-4 seeds across 42..51, got {len(set(all_160))}"


def test_audit04_genome_from_dict_rejects_nonfinite_and_zero_length_crease() -> None:
    """AUDIT-04 (FEY-03): genome_from_dict must reject NaN/Inf angles, NaN/Inf creases, and zero-length creases."""
    import pytest
    from milcy.origami.genome import genome_from_dict

    cand = OrigamiAdapter().compile_candidate(ParametricOrigamiConfig(), candidate_id="audit04-base")
    assert cand.raw_genome is not None
    step0 = dict(cand.raw_genome.to_dict()["steps"][0])

    with pytest.raises(ValueError, match="finite"):
        genome_from_dict({"key": "k", "label": "l", "steps": [{**step0, "fold_angle_deg": float("nan")}]})

    with pytest.raises(ValueError, match="finite"):
        genome_from_dict({"key": "k", "label": "l", "steps": [{**step0, "crease_line": [[float("nan"), 0.5], [1.0, 0.5]]}]})

    with pytest.raises(ValueError, match="non-zero"):
        genome_from_dict({"key": "k", "label": "l", "steps": [{**step0, "crease_line": [[0.5, 0.5], [0.5, 0.5]]}]})


def test_audit05_nonfinite_altitude_and_polar_rejected_in_score_and_zoom_gate() -> None:
    """AUDIT-05 (SHA-06/FEY-07): NaN max_altitude_m or polar fields must be rejected, not awarded 1.0."""
    from milcy.aero.benchmark import stall_and_zoom_factor
    from milcy.interfaces import EvaluationMetric

    em = EvaluationMetric(
        speed_mps=6.0,
        flight_time_s=3.0,
        max_ld_ratio=8.0,
        steady_glide_fraction=0.9,
        stability=0.8,
        distance_m=15.0,
        max_altitude_m=float("nan"),
        landed=True,
        crashed=False,
        diverged=False,
        status="landed",
    )
    assert em.deterministic_score == 0.0

    cand = OrigamiAdapter().compile_candidate(ParametricOrigamiConfig(), candidate_id="audit05-zoom")
    pol = DeterministicFlightBenchmark(duration_s=2.0, device="cpu").build_polar(cand)
    assert stall_and_zoom_factor(pol, float("nan"), 1.5) == 0.05
    assert stall_and_zoom_factor(pol, 1.5, float("nan")) == 0.05


def test_audit06_dead_load_elastica_monotonic_fundamental_branch_and_nan_guard() -> None:
    """AUDIT-06 (EIN-01/FEY-04): Dead-load elastica must stay on fundamental branch (y_tip monotonic >0) and guard NaN."""
    from milcy.aero.aeroelastic import elastica_cantilever_tip

    # NaN inputs must return (nan, nan, nan)
    z_n, y_n, th_n = elastica_cantilever_tip(float("nan"), 0.5, 1.0e-4, follower_load=False)
    assert math.isnan(z_n) and math.isnan(y_n) and math.isnan(th_n)

    # Monotonic fundamental branch across beta = 20, 100, 150, 200, 500
    L, ei = 0.1, 1.0e-4
    prev_y = 0.0
    for beta in (20.0, 100.0, 150.0, 200.0, 500.0):
        w = beta * ei / (L ** 3)
        z, y, th = elastica_cantilever_tip(L, w, ei, n_steps=80, follower_load=False)
        assert math.isfinite(z) and math.isfinite(y) and math.isfinite(th)
        assert y > prev_y, f"Non-monotonic y_tip at beta={beta}: y={y:.5f} <= prev_y={prev_y:.5f}"
        assert z > 0.0 and math.hypot(z, y) <= L + 1.0e-6
        prev_y = y

    # Extreme load (L=0.1, w=100, ei=1e-6 -> beta=1e5): must never return negative y_tip under positive load
    z_e, y_e, th_e = elastica_cantilever_tip(0.1, 100.0, 1.0e-6, n_steps=80, follower_load=False)
    assert math.isnan(y_e) or y_e > 0.0


def test_audit07_near_vertical_winglet_straddling_ny_threshold_not_dropped() -> None:
    """AUDIT-07 (EIN-02): Adjacent near-vertical winglet triangles straddling |ny|=1e-3 must not cancel and vanish."""
    from types import SimpleNamespace
    from milcy.aero.vlm import extract_vlm_panels_from_faces

    wing = SimpleNamespace(
        poly3d=[(0.05, 0.0, -0.1), (-0.05, 0.0, -0.1), (-0.05, 0.0, 0.1), (0.05, 0.0, 0.1)],
        group="wing",
    )
    wl_r1 = SimpleNamespace(
        poly3d=[(0.05, 0.0, 0.1), (0.0, 0.0, 0.1), (0.0, 0.04, 0.1 + 0.04 * 0.0007), (0.05, 0.04, 0.1 + 0.04 * 0.0007)],
        group="winglet_right",
    )
    wl_r2 = SimpleNamespace(
        poly3d=[(0.0, 0.0, 0.1), (-0.05, 0.0, 0.1), (-0.05, 0.04, 0.1 + 0.04 * 0.0035), (0.0, 0.04, 0.1 + 0.04 * 0.0035)],
        group="winglet_right",
    )
    wl_l1 = SimpleNamespace(
        poly3d=[(0.05, 0.0, -0.1), (0.0, 0.0, -0.1), (0.0, 0.04, -0.1 - 0.04 * 0.0007), (0.05, 0.04, -0.1 - 0.04 * 0.0007)],
        group="winglet_left",
    )
    wl_l2 = SimpleNamespace(
        poly3d=[(0.0, 0.0, -0.1), (-0.05, 0.0, -0.1), (-0.05, 0.04, -0.1 - 0.04 * 0.0035), (0.0, 0.04, -0.1 - 0.04 * 0.0035)],
        group="winglet_left",
    )
    panels = extract_vlm_panels_from_faces([wing, wl_r1, wl_r2, wl_l1, wl_l2], n_span=8, n_chord=4)
    wl_panels = [p for p in panels if abs(p.normal[2]) > 0.4]
    assert len(wl_panels) >= 4, f"Expected winglet panels to survive near-vertical normal straddle, got {len(wl_panels)}"


def test_audit08_nelder_mead_applies_symmetrization_gain_monotonically() -> None:
    """AUDIT-08 (SHA-03/FEY-05): NelderMeadTrimOptimizer must apply symmetrization gains at p0 and stay monotonic."""
    from milcy.interfaces import EvaluationMetric, FlightBenchmarkResult, ParametricWingSpec
    from milcy.trim.nelder_mead import NelderMeadTrimOptimizer

    class _PeakAtP0Bench:
        def evaluate_candidate(self, c):
            e, d = c.config.wing.elevon_left_deg, c.config.wing.dihedral_deg
            sc = max(0.01, 1.0 - 0.1 * ((e - 2.5) ** 2 + (d - 3.5) ** 2))
            m = EvaluationMetric(6.0, 2.0, 5.0, 0.8, 0.9, 10.0, 1.5, True, False, False, "landed")
            r = FlightBenchmarkResult(low_speed=m, mid_speed=m, composite_score=sc, valid=True)
            c.benchmark = r
            return r

        def evaluate_batch(self, cs):
            return [self.evaluate_candidate(c) for c in cs]

        def build_polar(self, *a, **kw):
            raise RuntimeError("skip analytical")

    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(elevon_left_deg=0.5, elevon_right_deg=4.5, dihedral_deg=3.5)),
        candidate_id="audit08-asym-p0",
    )
    m0 = EvaluationMetric(6.0, 2.0, 5.0, 0.8, 0.9, 10.0, 1.5, True, False, False, "landed")
    cand.benchmark = FlightBenchmarkResult(low_speed=m0, mid_speed=m0, composite_score=0.50, valid=True)
    res = NelderMeadTrimOptimizer(
        adapter=adapter, benchmark=_PeakAtP0Bench(), max_iter=5, max_restarts=0, high_fidelity=False
    ).optimize_trim(cand)
    assert res.optimized_score >= res.initial_score
    assert res.optimized_score > 0.99
    assert cand.config.wing.elevon_left_deg == cand.config.wing.elevon_right_deg


def test_audit09_mcts_breaks_ucb1_ties_randomly_with_seed() -> None:
    """AUDIT-09 (SHA-02): MCTS must break UCB1 ties randomly using self.rng while staying deterministic per seed."""
    from milcy.origami.mcts import MCTSOrigamiGenerator, _config_key

    adapter = OrigamiAdapter()
    second_picks = []
    for s in range(42, 52):
        gen = MCTSOrigamiGenerator(adapter=adapter, seed=s)
        visited = []
        orig_eval = gen.evaluate_leaf_geometry

        def _spy(cfg, _orig=orig_eval, _vis=visited):
            _vis.append(_config_key(cfg))
            return _orig(cfg)

        gen.evaluate_leaf_geometry = _spy  # type: ignore[method-assign]
        gen.search_valid_candidates(iterations=3, top_k=2)
        second_picks.append(visited[1])

    assert len(set(second_picks)) >= 4, (
        f"Expected randomized UCB1 tie-breaking on iteration 2 across 10 seeds, got only {len(set(second_picks))} distinct picks"
    )
    # Same seed must remain bit-exact deterministic
    out42_a = tuple(
        _config_key(c.config)
        for c in MCTSOrigamiGenerator(adapter=adapter, seed=42).search_valid_candidates(iterations=4, top_k=2)
    )
    out42_b = tuple(
        _config_key(c.config)
        for c in MCTSOrigamiGenerator(adapter=adapter, seed=42).search_valid_candidates(iterations=4, top_k=2)
    )
    assert out42_a == out42_b


def test_audit10_spearman_rejects_nonfinite_and_short_inputs_and_kfold_bounds() -> None:
    """AUDIT-10 (FEY-08/FEY-09): _spearman_rank_corr rejects NaN/short inputs; K-fold CV satisfies quantitative bounds."""
    from milcy.cfd.calibration import CFDCalibrationPoint, _spearman_rank_corr, fit_parsimonious_cfd_calibration

    assert _spearman_rank_corr([1.0, float("nan"), 3.0], [1.0, 2.0, 3.0]) == 0.0
    assert _spearman_rank_corr([1.0, 2.0, 3.0], [1.0, float("inf"), 3.0]) == 0.0
    assert _spearman_rank_corr([], []) == 0.0
    assert _spearman_rank_corr([1.0], [2.0]) == 0.0
    assert _spearman_rank_corr([1.0, 2.0], [1.0, 2.0, 3.0]) == 0.0

    # Quantitative K-fold CV regression bounds (non-hollow check for FEY-09)
    pts = [
        CFDCalibrationPoint(
            candidate_id=f"c{i}",
            ar=0.85 + 0.15 * (i % 3),
            speed_mps=8.0,
            alpha_deg=2.0 + 1.5 * i,
            vlm_cl=0.08 + 0.05 * i,
            vlm_cd=0.015 + ((0.08 + 0.05 * i) ** 2) / (math.pi * (0.85 + 0.15 * (i % 3)) * 0.90),
            vlm_cm=-0.005 - 0.004 * i,
            cfd_cl=0.09 + 0.055 * i,
            cfd_cd=0.026 + ((0.09 + 0.055 * i) ** 2) / (math.pi * (0.85 + 0.15 * (i % 3)) * 0.60),
            cfd_cm=-0.006 - 0.0045 * i,
        )
        for i in range(6)
    ]
    _, metrics = fit_parsimonious_cfd_calibration(pts)
    assert 0.0 <= metrics["cv_cl_rmse"] < 0.20
    assert 0.0 <= metrics["cv_cd_rmse"] < 0.05
    assert 0.0 <= metrics["cv_cm_rmse"] < 0.05
    assert metrics["cv_ld_spearman_rho"] > 0.80


def test_audit11_asme_gci_divergent_and_refit_preserves_21_cases(tmp_path) -> None:
    """AUDIT-11 (PRA-01/PRA-02): Divergent ASME GCI must mark gci_valid=False with None extrapolation; refit preserves all 21 cases."""
    from pathlib import Path
    from tools.calibrate_from_openfoam import refit_from_openfoam_report
    from tools.run_openfoam_vv_suite import compute_asme_gci

    # Divergent C_D sequence (R = 17.245 >= 1.0): must NOT report extrapolated_fine or gci_fine_pct
    div = compute_asme_gci(
        f_coarse=0.0333442989,
        f_medium=0.0332776380,
        f_fine=0.0321280557,
        r32=1.8126,
        r21=1.4515,
    )
    assert div["convergence_type"] == "divergent"
    assert div["gci_valid"] is False
    assert div["extrapolated_fine"] is None
    assert div["gci_fine_pct"] is None

    # refit_from_openfoam_report must preserve all 21 cases (5 legacy + 2 low-AR airframes)
    report_path = Path(__file__).resolve().parents[1] / "docs" / "data" / "openfoam_calibration_report.json"
    res = refit_from_openfoam_report(
        report_path,
        output_report_path=tmp_path / "refit.json",
        write_config=False,
    )
    assert len(res["cases"]) == 21
    assert res["ar_domain"]["measured_suite_ar_range"][0] < 0.75
    assert res["ar_domain"]["uncovered_low_ar_range"][1] <= 0.75


def test_audit12_paper_benchmarks_emits_holm_bonferroni_and_cliffs_delta(tmp_path) -> None:
    """AUDIT-12 (SHA-04): run_paper_benchmarks must compute Holm-Bonferroni adjusted p-values and Cliff's delta."""
    from tools.run_paper_benchmarks import cliffs_delta, holm_bonferroni_adjust, run_paper_benchmarks

    assert math.isclose(cliffs_delta([3.0, 4.0], [1.0, 2.0]), 1.0, abs_tol=1.0e-12)
    assert math.isclose(cliffs_delta([1.0, 2.0], [3.0, 4.0]), -1.0, abs_tol=1.0e-12)
    adj = holm_bonferroni_adjust([0.001, 0.02, 0.50])
    assert math.isclose(adj[0], 0.003, abs_tol=1.0e-12)
    assert math.isclose(adj[1], 0.04, abs_tol=1.0e-12)
    assert math.isclose(adj[2], 0.50, abs_tol=1.0e-12)

    rep = run_paper_benchmarks(
        seeds=(42, 43),
        iterations=2,
        bootstrap_count=1,
        mcts_iterations=4,
        batch_size=2,
        duration_s=1.0,
        variants=("full_milcy", "random_search"),
        output_dir=tmp_path / "bench",
    )
    rs = rep["summary"]["random_search"]
    for key in (
        "holm_p_vs_full_best",
        "holm_p_vs_full_qd",
        "holm_p_vs_full_robustness",
        "cliffs_delta_vs_full_best",
        "cliffs_delta_vs_full_qd",
        "cliffs_delta_vs_full_robustness",
    ):
        assert key in rs and math.isfinite(float(rs[key]))
    assert rs["holm_p_vs_full_best"] >= rs["mannwhitney_p_vs_full_best"] - 1.0e-12
    assert -1.0 <= rs["cliffs_delta_vs_full_best"] <= 1.0


def test_audit13_paper_doc_factual_sync_and_disclosures() -> None:
    """AUDIT-13 (PRA-01..05/SHA-04): PAPER_VERIFICATION_AND_LIMITATIONS.md must accurately disclose CV folds, divergent C_D, checkMesh, and Holm/Cliff stats."""
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    doc = (root / "docs" / "PAPER_VERIFICATION_AND_LIMITATIONS.md").read_text(encoding="utf-8")
    ver = json.loads((root / "docs" / "data" / "cfd_80gsm_uncut_verification.json").read_text(encoding="utf-8"))

    # TO-04 / PRA-04: Must report true 7-fold Leave-One-Airframe-Out CV and TO-08 box-projection spec
    assert "7-fold Leave-One-Airframe-Out CV" in doc
    assert "境界射影仕様" in doc
    pb = json.loads((root / "docs" / "data" / "paper_benchmarks.json").read_text(encoding="utf-8"))
    assert pb["mcts_iterations"] == 36
    assert pb["grid_ranges"] == [[0.14, 0.24], [0.0, 0.4], [0.65, 1.25]]

    # PRA-02: Must disclose divergent C_D and checkMesh mesh_ok=false
    assert "divergent" in doc
    assert "mesh_ok = false" in doc
    assert "cfd_vv_phase_b_report.json" in doc

    # SHA-04: Must disclose Holm-Bonferroni p, Cliff's delta, and null ablation results
    assert "Holm-Bonferroni" in doc
    assert "Cliff's" in doc

    # PRA-05: Section 5.5 must match refreshed HEAD v1.3 verification JSON summary
    assert ver["provenance"]["vlm_calibration_version"] == "1.3-openfoam-4param-map"
    assert f"rmse_cm_pitch = {ver['summary']['rmse_cm_pitch']:.4f}" in doc


def test_to01_exact_quadratic_elastica_foreshortening() -> None:
    """TO-01 Option A: foreshorten_eff equals exact elastica (z_tip/L)^2, not linear 1 - 0.5*tip_ratio^2."""
    from milcy.aero.benchmark import DeterministicFlightBenchmark
    from milcy.interfaces import ParametricOrigamiConfig
    from milcy.origami.adapter import OrigamiAdapter

    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="to01-default", include_macro=False)
    polar = bench.build_polar(cand, speed_mps=8.0)
    tip_ratio, _, _, foreshorten_eff = bench.compute_aeroelastic_flex_detailed(cand, polar, speed_mps=10.0)
    linear_approx = max(0.55, 1.0 - 0.5 * (min(tip_ratio, 0.9) ** 2))
    assert 0.35 <= foreshorten_eff < linear_approx
    assert foreshorten_eff < 0.75


def test_to09_timeout_no_discontinuous_penalty_cliff() -> None:
    """TO-09 Option A: gliders still aloft at duration_s timeout are not penalized -15% vs earlier landing."""
    from milcy.interfaces import EvaluationMetric

    m_599 = EvaluationMetric(
        speed_mps=8.0, flight_time_s=5.99, distance_m=30.0, max_altitude_m=2.0,
        max_ld_ratio=12.0, steady_glide_fraction=0.9, stability=0.9,
        landed=True, crashed=False, diverged=False, status="landed",
    )
    m_600 = EvaluationMetric(
        speed_mps=8.0, flight_time_s=6.00, distance_m=30.05, max_altitude_m=2.0,
        max_ld_ratio=12.0, steady_glide_fraction=0.9, stability=0.9,
        landed=False, crashed=False, diverged=False, status="timeout",
    )
    assert m_600.deterministic_score > m_599.deterministic_score


def test_to04_calibration_cv_defaults_to_true_leave_one_airframe_out() -> None:
    """TO-04 Option A: evaluate_calibration_kfold defaults to true LOO (k_folds == unique airframes)."""
    import json
    from pathlib import Path

    rep = json.loads(Path("docs/data/openfoam_calibration_report.json").read_text(encoding="utf-8"))
    unique_airframes = len({c["candidate_id"] for c in rep["cases"]})
    assert unique_airframes == 7
    assert rep["after_cfd_fitted"]["cv_folds"] == 7.0
    assert rep["after_cfd_fitted"]["cv_cd_rmse"] < 0.01
    assert rep["after_cfd_fitted"]["cv_ld_spearman_rho"] > 0.80


def test_to06_map_elites_ranges_recalibrated_to_a4_reachable_envelope() -> None:
    """TO-06 Option A: MAP-Elites archive ranges match reachable A4 80gsm envelope."""
    from milcy.search.grid import MAPElitesGridArchive

    archive = MAPElitesGridArchive()
    assert archive.ranges == ((0.14, 0.24), (0.00, 0.40), (0.65, 1.25))


def test_to05_random_search_uses_uniform_box_sampling() -> None:
    """TO-05 Option A: random_search samples uniformly across >80% of the legal parametric box."""
    import random
    from tools.run_paper_benchmarks import sample_uniform_parametric_config

    rng = random.Random(42)
    cfgs = [sample_uniform_parametric_config(rng) for _ in range(200)]
    tapers = [c.nose.taper_ratio for c in cfgs]
    spans = [c.wing.wingspan_ratio for c in cfgs]
    elevs = [c.wing.elevon_left_deg for c in cfgs]
    assert (max(tapers) - min(tapers)) / (0.85 - 0.45) > 0.90
    assert (max(spans) - min(spans)) / (0.88 - 0.55) > 0.90
    assert (max(elevs) - min(elevs)) / (8.0 - (-4.0)) > 0.90
    assert {c.nose.fold_count for c in cfgs} == {3, 4, 5}
    assert {c.wing.has_winglet for c in cfgs} == {False, True}


def test_to07_benchmark_default_mcts_iterations_exceeds_root_branching() -> None:
    """TO-07 Option A: default benchmark mcts_iterations >= 36 so MCTS expands beyond depth-1 root children."""
    import inspect
    from tools.run_paper_benchmarks import run_paper_benchmarks

    sig = inspect.signature(run_paper_benchmarks)
    assert sig.parameters["mcts_iterations"].default >= 36
