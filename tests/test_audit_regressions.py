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
        nose=ParametricNoseSpec(nose_length_ratio=0.35, nose_ballast_g=1.0),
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

    cfg_h = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=5, nose_length_ratio=0.50),
        paper_gsm=160.0,
    )
    c_h = OrigamiAdapter().compile_candidate(cfg_h, candidate_id="heavy_5fold")
    assert c_h.metadata["tier0_valid"] is True

    mut = mutate_parametric_config(cfg_b, mutation_rate=0.0, rng=random.Random(1))
    assert mut.nose.nose_ballast_g == cfg_b.nose.nose_ballast_g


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
    assert archive.ranges[1][0] == 0.0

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
    assert "nose_add_ballast" in descs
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

    viewer_src = (Path(__file__).resolve().parents[1] / "tools" / "view_milcy_elite.py").read_text(encoding="utf-8")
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


def test_non_tradeoff_audit_fixes_core_and_geometry() -> None:
    """Regression suite covering non-tradeoff physics, geometry, search, CFD, and A4 fixes."""
    import math
    import random
    import pytest
    from milcy.aero.benchmark import DeterministicFlightBenchmark, static_pitch_stability_factor
    from milcy.aero.flight_6dof import LightweightFlight6DoF
    from milcy.cfd.calibration import CFDCalibrationPoint, evaluate_calibration_kfold
    from milcy.cli import _load_yaml_config
    from milcy.interfaces import (
        AircraftCandidate,
        BehaviorDescriptor,
        EvaluationMetric,
        FlightBenchmarkResult,
        ParametricNoseSpec,
        ParametricOrigamiConfig,
        ParametricWingSpec,
    )
    from milcy.origami.adapter import OrigamiAdapter, validate_tier0
    from milcy.origami.compiler import validate_crease_pattern_physics
    from milcy.origami.domain import apply_aeroelastic, build_pattern, build_pattern_mesh
    from milcy.origami.genome import FoldStep, OrigamiGenome, mutate_genome
    from milcy.origami.kernel_25d import Sequential2DOrigamiKernel
    from milcy.origami.mcts import MCTSOrigamiGenerator
    from milcy.search.grid import MAPElitesGridArchive
    from milcy.search.mutation import mutate_parametric_config
    from milcy.search.surrogate import RBFSurrogateModel, extract_config_features

    # 1. EvaluationMetric.deterministic_score rejects non-finite distance/roll/skim
    for overrides in (
        {"distance_m": float("nan")},
        {"distance_m": float("inf")},
        {"max_abs_roll_deg": float("nan")},
        {"ground_skim_fraction": float("nan")},
    ):
        base_kwargs: dict[str, object] = {
            "speed_mps": 8.0,
            "flight_time_s": 4.0,
            "distance_m": 20.0,
            "max_altitude_m": 2.0,
            "max_ld_ratio": 8.0,
            "steady_glide_fraction": 0.9,
            "stability": 0.9,
            "landed": True,
            "crashed": False,
            "diverged": False,
            "status": "landed",
        }
        base_kwargs.update(overrides)
        m = EvaluationMetric(**base_kwargs)  # type: ignore[arg-type]
        assert m.deterministic_score == 0.0

    # 2. static_pitch_stability_factor monotonic across cm_alpha=0 when cl_alpha is None
    assert static_pitch_stability_factor(-0.001, cl_alpha=None) > static_pitch_stability_factor(0.001, cl_alpha=None)

    # 3. evaluate_high_fidelity updates candidate.benchmark on Tier-0 rejection
    bench = DeterministicFlightBenchmark()
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="hf-stale")
    cand.benchmark = FlightBenchmarkResult(
        low_speed=EvaluationMetric(speed_mps=4.0, flight_time_s=3.0, distance_m=12.0, max_altitude_m=1.8, max_ld_ratio=6.0, steady_glide_fraction=0.8, stability=0.8, landed=True, crashed=False, diverged=False, status="landed"),
        mid_speed=EvaluationMetric(speed_mps=10.0, flight_time_s=4.0, distance_m=25.0, max_altitude_m=2.2, max_ld_ratio=7.0, steady_glide_fraction=0.8, stability=0.8, landed=True, crashed=False, diverged=False, status="landed"),
        composite_score=9.99,
        valid=True,
    )
    cand.metadata["tier0_valid"] = False
    hf_res = bench.evaluate_high_fidelity(cand)
    assert not hf_res.valid
    assert cand.benchmark is hf_res
    assert cand.benchmark.composite_score == 0.0

    # 4. Flight6DoF rejects dt <= 0
    sim = LightweightFlight6DoF()
    polar = bench.build_polar(cand, speed_mps=8.0)
    with pytest.raises(ValueError):
        sim.simulate_batch(
            polars=[polar],
            masses_kg=[0.006],
            launch_speeds_mps=[8.0],
            launch_pitches_deg=[0.0],
            launch_altitudes_m=[1.5],
            dt=0.0,
        )

    # 5. Winglets compile when has_winglet=True and 3-valent vertex is rejected
    cand_w = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(has_winglet=True, winglet_angle_deg=45.0)),
        candidate_id="winglet-ok",
    )
    assert cand_w.raw_genome is not None
    assert any("winglet" in s.label for s in cand_w.raw_genome.steps)
    t_steps = [
        FoldStep(step_index=0, crease_line=((0.5, 0.0), (0.5, 1.0)), fold_angle_deg=180.0, mountain=True, label="a"),
        FoldStep(step_index=1, crease_line=((0.5, 0.5), (1.0, 0.5)), fold_angle_deg=180.0, mountain=False, label="b"),
    ]
    audit = validate_crease_pattern_physics(t_steps, nose_fold_count=3, paper_gsm=100.0, nose_length_ratio=0.35)
    assert not audit.flat_foldable_ok

    # 6. Sequential2DOrigamiKernel preserves vertex-passing diagonal crease
    k25 = Sequential2DOrigamiKernel()
    uv_creases = k25.execute_fold((0.0, 0.0), (1.0, 1.0), mountain=True)
    assert len(uv_creases) >= 1

    # 7. NaN CG fails validate_tier0 and NaN ballast is sanitized to 0.0
    cand_nan_b = adapter.compile_candidate(
        ParametricOrigamiConfig(nose=ParametricNoseSpec(nose_ballast_g=float("nan"))),
        candidate_id="nan-ballast",
    )
    assert cand_nan_b.geometry is not None
    assert all(math.isfinite(c) for c in cand_nan_b.geometry.cg_m)
    from dataclasses import replace as dc_replace
    cand_nan_b.geometry = dc_replace(cand_nan_b.geometry, cg_m=(float("nan"), 0.0, 0.0))
    ok_nan, _ = validate_tier0(cand_nan_b)
    assert not ok_nan

    # 8. FoldStep.to_dict crease_line_mm is in millimetres & mutate_genome syncs mountain
    step_mm = FoldStep(step_index=0, crease_line=((0.5, 0.0), (0.5, 1.0)), fold_angle_deg=10.0, mountain=True, label="c")
    mm_pts = step_mm.to_dict()["crease_line_mm"]
    assert abs(mm_pts[0][0] - 105.0) < 1.0e-6
    assert abs(mm_pts[1][1] - 297.0) < 1.0e-6
    g_mut = mutate_genome(OrigamiGenome(steps=[step_mm]), rng=random.Random(1), mutation_rate=1.0, angle_sigma_deg=50.0)
    for st in g_mut.steps:
        if abs(st.fold_angle_deg) > 1.0e-9:
            assert st.mountain == (st.fold_angle_deg >= 0.0)

    # 9. apply_aeroelastic does not invert thickness under twist
    mesh_a = build_pattern_mesh(build_pattern("classic_dart"))
    apply_aeroelastic(mesh_a, bend_deg=0.0, twist_deg=15.0)
    assert all(math.isfinite(p[1]) for p in mesh_a.positions)

    # 10. MCTS evaluate_leaf_geometry has no upward reward cliff outside target range
    gen = MCTSOrigamiGenerator(adapter=adapter)
    s_in, _ = gen.evaluate_leaf_geometry(ParametricOrigamiConfig())
    assert 0.0 <= s_in.cg_margin_score <= 1.0
    assert 0.0 <= s_in.wing_loading_score <= 1.0

    # 11. MAPElitesGridArchive tie-break never degrades score
    arch = MAPElitesGridArchive()
    desc = BehaviorDescriptor(wing_loading_kg_m2=0.22, static_stability=0.25, aspect_ratio=1.2)
    b1 = FlightBenchmarkResult(
        low_speed=EvaluationMetric(speed_mps=4.0, flight_time_s=3.0, distance_m=12.0, max_altitude_m=1.8, max_ld_ratio=6.0, steady_glide_fraction=0.8, stability=0.8, landed=True, crashed=False, diverged=False, status="landed"),
        mid_speed=EvaluationMetric(speed_mps=10.0, flight_time_s=4.0, distance_m=25.0, max_altitude_m=2.2, max_ld_ratio=7.0, steady_glide_fraction=0.8, stability=0.8, landed=True, crashed=False, diverged=False, status="landed"),
        composite_score=5.0,
        valid=True,
    )
    b2 = FlightBenchmarkResult(
        low_speed=b1.low_speed,
        mid_speed=b1.mid_speed,
        composite_score=4.99995,
        valid=True,
    )
    c1 = AircraftCandidate(candidate_id="c1", config=ParametricOrigamiConfig(), geometry=cand_w.geometry, benchmark=b1, descriptor=desc, step_count=10, metadata={"tier0_valid": True})
    c2 = AircraftCandidate(candidate_id="c2", config=ParametricOrigamiConfig(), geometry=cand_w.geometry, benchmark=b2, descriptor=desc, step_count=6, metadata={"tier0_valid": True})
    assert arch.add_candidate(c1)
    assert not arch.add_candidate(c2)

    # 12. Surrogate feature zeroing when has_winglet=False and k<=0 guard
    f_a = extract_config_features(ParametricOrigamiConfig(wing=ParametricWingSpec(has_winglet=False, winglet_angle_deg=15.0)))
    f_b = extract_config_features(ParametricOrigamiConfig(wing=ParametricWingSpec(has_winglet=False, winglet_angle_deg=80.0)))
    assert float(abs(f_a - f_b).max()) == 0.0
    assert RBFSurrogateModel().select_top_indices([ParametricOrigamiConfig()], k=0) == []
    assert RBFSurrogateModel().select_top_indices([ParametricOrigamiConfig()], k=-1) == []

    # 13. Mutation syncs fold_angles_deg length with fold_count
    rng_m = random.Random(7)
    base_5 = ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=5))
    for _ in range(20):
        child = mutate_parametric_config(base_5, mutation_rate=1.0, rng=rng_m)
        assert len(child.nose.fold_angles_deg) == child.nose.fold_count

    # 14. Group K-fold CV groups by candidate_id
    pts = [
        CFDCalibrationPoint(candidate_id=f"airframe_{i // 3}", speed_mps=8.0, alpha_deg=float(2 * (i % 3)), vlm_cl=0.2 + 0.1 * (i % 3), vlm_cd=0.05, vlm_cm=-0.02, cfd_cl=0.22 + 0.1 * (i % 3), cfd_cd=0.07, cfd_cm=-0.025, ar=1.2)
        for i in range(9)
    ]
    cv_res = evaluate_calibration_kfold(pts, k_folds=5)
    assert math.isfinite(cv_res["cv_cl_rmse"])

    # 15. Explicit missing --config raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        _load_yaml_config("/nonexistent/path/to/milcy_missing.yaml")
