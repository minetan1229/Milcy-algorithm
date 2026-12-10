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


def test_p1_cli_exports_sorted_elites_and_individual_json(shared_cli_pipeline_run) -> None:
    out_dir, res = shared_cli_pipeline_run
    scores = [e["composite_score"] for e in res["top_results"]]
    assert scores == sorted(scores, reverse=True)
    elite_files = list(out_dir.glob("elite_rank*.json"))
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


def test_p1_cli_elite_json_matches_tools_schema(shared_cli_pipeline_run) -> None:
    import json

    out_dir, _ = shared_cli_pipeline_run
    elite_file = next(out_dir.glob("elite_rank1_*.json"))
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
    assert archive.ranges[1] == (0.10, 0.65)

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


def test_t01_paper_verification_doc_factual_parity() -> None:
    """T-01: PAPER_VERIFICATION_AND_LIMITATIONS.md must match JSON facts and disclose CV/ablation/checkMesh limits."""
    import json
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    doc = (repo_root / "docs" / "PAPER_VERIFICATION_AND_LIMITATIONS.md").read_text(encoding="utf-8")
    vv = json.loads((repo_root / "docs" / "data" / "cfd_vv_report.json").read_text(encoding="utf-8"))

    # Extract sections for targeted assertions
    s51_start = doc.index("### 5.1 ")
    s511_start = doc.index("#### 5.1.1 ")
    s52_start = doc.index("### 5.2 ")
    s53_start = doc.index("### 5.3 ")
    s54_start = doc.index("### 5.4 ")
    s55_start = doc.index("### 5.5 ")

    sec51 = doc[s51_start:s511_start]
    sec511 = doc[s511_start:s52_start]
    sec52 = doc[s52_start:s53_start]
    sec53 = doc[s53_start:s54_start]
    sec54 = doc[s54_start:s55_start]

    # 1. §5.1 discloses checkMesh mesh_ok=false for all 3 ASME GCI grids (incl. max_skewness 11.07 / 19.07)
    for key in ("grid_coarse_asme", "grid_medium_asme", "grid_yplus_refined"):
        assert vv["cases"][key]["checkMesh"]["mesh_ok"] is False
    assert "mesh_ok=false" in sec51.lower() or "mesh_ok = false" in sec51.lower()
    assert "11.07" in sec51
    assert "19.07" in sec51

    # 2. §5.1.1 matches §5.1 actual cell counts (no stale 1,528,654 or 320,268)
    assert "1,528,654" not in sec511
    assert "320,268" not in sec511
    assert f"{vv['cases']['grid_yplus_refined']['cells']:,}" in sec511
    assert f"{vv['cases']['a12_pimple_unsteady']['cells']:,}" in sec511

    # 3. §5.2 discloses legacy geometry provenance to avoid confusion with §5.1
    assert "旧仕様" in sec52

    # 4. §5.3 accurately states 5-fold group CV (matching milcy/cfd/calibration.py k_folds=5) and Cm limits
    assert "7-fold 機体グループ CV" not in sec53
    assert "（7-fold CV:" not in sec53
    assert "5-fold" in sec53
    assert "0.00454" in sec53
    assert "未識別" in sec53 or "統計的有意" in sec53

    # 5. §5.4 discloses non-significance vs ablations and paper_benchmarks.json legacy AR range
    assert "統計的有意差" in sec54 and ("未達" in sec54 or "ない" in sec54)
    assert "[0.75, 1.85]" in sec54


def test_t02_elastica_nan_and_high_load_guards() -> None:
    """T-02: elastica_cantilever_tip must reject NaN, stay monotonic at high dead load, and respect hypot<L on follower buckling."""
    import math
    import pytest
    from milcy.aero.aeroelastic import elastica_cantilever_tip

    # 1. NaN inputs must raise ValueError in both dead-load and follower-load modes
    for follower in (False, True):
        with pytest.raises(ValueError):
            elastica_cantilever_tip(0.1, float("nan"), 1.0e-3, follower_load=follower)
        with pytest.raises(ValueError):
            elastica_cantilever_tip(float("nan"), 1.0, 1.0e-3, follower_load=follower)
        with pytest.raises(ValueError):
            elastica_cantilever_tip(0.1, 1.0, float("nan"), follower_load=follower)

    # 2. Dead load at high dimensionless load (lambda >= 180..1e5) must stay positive, monotonic, and inextensible
    L, ei = 0.1, 1.0e-3
    prev_y = 0.0
    for lam in (10.0, 50.0, 100.0, 180.0, 200.0, 500.0, 2000.0, 100000.0):
        w = lam * ei / (L ** 3)
        z, y, th = elastica_cantilever_tip(L, w, ei, n_steps=80, follower_load=False)
        assert math.isfinite(z) and math.isfinite(y) and math.isfinite(th)
        assert z > 0.0 and y > 0.0 and 0.0 < th <= 0.5 * math.pi + 1.0e-9
        assert math.hypot(z, y) <= L + 1.0e-12
        assert y >= prev_y - 1.0e-9, f"Non-monotonic dead-load y at lambda={lam}: {y} < {prev_y}"
        prev_y = y
    assert prev_y > 0.99 * L

    # 3. Follower load extreme/infinite fallback must satisfy buckling gate AND strict Cauchy-Schwarz (hypot < L when curled)
    for w_ext in (1.0e6, float("inf")):
        z_f, y_f, th_f = elastica_cantilever_tip(0.15, w_ext, 1.0e-7, n_steps=40, follower_load=True)
        assert math.isfinite(z_f) and math.isfinite(y_f) and math.isfinite(th_f)
        assert (z_f <= 0.0) or (abs(th_f) > 0.5 * math.pi)
        assert math.hypot(z_f, y_f) < 0.15


def test_t03_flight_6dof_rejects_negative_drag_and_invalid_static_margin() -> None:
    """T-03: 6DoF scalar and batch paths must reject negative drag, non-finite/extreme static_margin_norm, and non-finite aero params."""
    from dataclasses import replace
    from milcy.aero.flight_6dof import LightweightFlight6DoF
    from milcy.aero.vlm import VLMPolar

    sim = LightweightFlight6DoF(device="cpu")
    base = VLMPolar(
        cl0=0.1,
        cl_alpha=2.5,
        cm0=0.02,
        cm_alpha=-0.3,
        cd0=0.04,
        induced_k=0.15,
        cl_max=0.9,
        stall_alpha_deg=15.0,
        panel_count=32,
        ref_area_m2=0.02,
        ref_chord_m=0.15,
        ref_span_m=0.16,
        static_margin_norm=0.4,
    )

    # Sanity check: valid polar lands cleanly
    ok_res = sim.simulate(base, mass_kg=0.005, launch_speed_mps=8.0)
    assert ok_res.status != "invalid_input" and not ok_res.diverged

    invalid_polars = [
        replace(base, static_margin_norm=float("nan")),
        replace(base, static_margin_norm=float("inf")),
        replace(base, static_margin_norm=1.0e6),
        replace(base, static_margin_norm=-1.0e6),
        replace(base, cd0=-0.05),
        replace(base, induced_k=-0.1),
        replace(base, cd0=-0.05, induced_k=-0.1),
        replace(base, dihedral_deg=float("nan")),
        replace(base, cl_beta=float("inf")),
        replace(base, cm_q=float("nan")),
        replace(base, cl_p=float("nan")),
        replace(base, cn_r=float("nan")),
        replace(base, polhamus_kv=float("nan")),
    ]

    # Scalar path (B=1)
    for bad in invalid_polars:
        r = sim.simulate(bad, mass_kg=0.005, launch_speed_mps=8.0)
        assert r.status == "invalid_input", f"Expected invalid_input for {bad}, got {r}"
        assert r.diverged and r.crashed and not r.landed and r.stability == 0.0 and r.distance_m == 0.0

    # Mixed batch path (B=66 -> vectorized path with valid + invalid entries)
    batch_polars = [base] * 52 + invalid_polars
    batch_res = sim.simulate_batch(batch_polars, [0.005] * len(batch_polars), [8.0] * len(batch_polars))
    assert batch_res[0].status != "invalid_input"
    for r in batch_res[52:]:
        assert r.status == "invalid_input"
        assert r.diverged and r.crashed and not r.landed and r.stability == 0.0 and r.distance_m == 0.0


def test_t04_calibration_kfold_and_finite_point_guards() -> None:
    """T-04: evaluate_calibration_kfold and fit_parsimonious_cfd_calibration must reject k_folds<2, empty folds, and non-finite points."""
    from dataclasses import replace
    import pytest
    from milcy.cfd.calibration import (
        CFDCalibrationPoint,
        evaluate_calibration_kfold,
        fit_parsimonious_cfd_calibration,
    )

    pts = [
        CFDCalibrationPoint(
            candidate_id="c1", ar=2.0, speed_mps=8.0, alpha_deg=0.0,
            vlm_cl=0.0, vlm_cd=0.02, vlm_cm=0.0, cfd_cl=0.01, cfd_cd=0.025, cfd_cm=-0.005,
        ),
        CFDCalibrationPoint(
            candidate_id="c2", ar=2.0, speed_mps=8.0, alpha_deg=6.0,
            vlm_cl=0.3, vlm_cd=0.04, vlm_cm=-0.02, cfd_cl=0.28, cfd_cd=0.05, cfd_cm=-0.025,
        ),
    ]

    # 1. k_folds < 2 (0, 1, -1, bool) must raise ValueError, never ZeroDivisionError or fake 0.0 RMSE
    for bad_k in (0, 1, -2, True):
        with pytest.raises(ValueError):
            evaluate_calibration_kfold(pts, k_folds=bad_k)

    # 2. Fewer than 2 points cannot be cross-validated -> ValueError (not fake 0.0 RMSE)
    with pytest.raises(ValueError):
        evaluate_calibration_kfold(pts[:1], k_folds=2)

    # 3. Non-finite fields must raise clear ValueError in both kfold and fit_parsimonious
    for field_name in ("vlm_cl", "vlm_cd", "vlm_cm", "cfd_cl", "cfd_cd", "cfd_cm", "ar", "speed_mps", "alpha_deg"):
        bad_pts = [replace(pts[0], **{field_name: float("nan")}), pts[1]]
        with pytest.raises(ValueError, match="Non-finite"):
            evaluate_calibration_kfold(bad_pts, k_folds=2)
        with pytest.raises(ValueError, match="Non-finite"):
            fit_parsimonious_cfd_calibration(bad_pts, _run_cv=False)

    # 4. Normal finite points with k_folds >= 2 remain valid
    cv = evaluate_calibration_kfold(pts, k_folds=2)
    assert cv["cv_cl_rmse"] >= 0.0 and cv["cv_cd_rmse"] >= 0.0


def test_t05_openfoam_case_input_validation_and_convergence_gate(tmp_path: Path) -> None:
    """T-05: generate_openfoam_case must reject invalid inputs; parse_openfoam_force_coeffs must reject NaN, zero/neg Cd, extreme Cl, and oscillating Cm."""
    import pytest
    from milcy.cfd.openfoam_case import generate_openfoam_case, parse_openfoam_force_coeffs

    stl_path = tmp_path / "dummy.stl"
    stl_path.write_text(
        "solid dummy\n  facet normal 0 1 0\n    outer loop\n"
        "      vertex 0 0 0\n      vertex 0.1 0 0\n      vertex 0 0 0.1\n"
        "    endloop\n  endfacet\nendsolid dummy\n",
        encoding="utf-8",
    )

    # 1. Invalid inputs to generate_openfoam_case must raise ValueError
    invalid_cases = [
        dict(speed_mps=-5.0),
        dict(speed_mps=0.0),
        dict(speed_mps=float("nan")),
        dict(ref_area_m2=0.0),
        dict(ref_chord_m=-0.1),
        dict(alpha_deg=float("nan")),
        dict(nu_m2_s=0.0),
    ]
    for idx, kw in enumerate(invalid_cases):
        with pytest.raises(ValueError):
            generate_openfoam_case(stl_path=stl_path, case_dir=tmp_path / f"bad_{idx}", **kw)

    # 2. Unconverged / unphysical forceCoeffs files must produce converged == 0.0
    bad_dats = {
        "neg_cd_osc_cm": (
            "# Time Cd Cs Cl CmRoll CmPitch CmYaw\n"
            "100 -0.5 0.0 12.5 0.0 9.999 0.0\n"
            "101 -0.5 0.0 12.5 0.0 -9.999 0.0\n"
            "102 -0.5 0.0 12.5 0.0 9.999 0.0\n"
            "103 -0.5 0.0 12.5 0.0 -9.999 0.0\n"
        ),
        "osc_cm_only": (
            "# Time Cd Cs Cl CmRoll CmPitch CmYaw\n"
            "100 0.03 0.0 0.15 0.0 0.5 0.0\n"
            "101 0.03 0.0 0.15 0.0 -0.5 0.0\n"
            "102 0.03 0.0 0.15 0.0 0.5 0.0\n"
            "103 0.03 0.0 0.15 0.0 -0.5 0.0\n"
        ),
        "extreme_cl": (
            "# Time Cd Cs Cl CmRoll CmPitch CmYaw\n"
            "100 0.03 0.0 6.0 0.0 -0.01 0.0\n"
            "101 0.03 0.0 6.0 0.0 -0.01 0.0\n"
            "102 0.03 0.0 6.0 0.0 -0.01 0.0\n"
            "103 0.03 0.0 6.0 0.0 -0.01 0.0\n"
        ),
        "nan_row": (
            "# Time Cd Cs Cl CmRoll CmPitch CmYaw\n"
            "100 nan 0.0 0.10 0.0 -0.01 0.0\n"
            "101 0.03 0.0 0.10 0.0 -0.01 0.0\n"
            "102 0.03 0.0 0.10 0.0 -0.01 0.0\n"
            "103 0.03 0.0 0.10 0.0 -0.01 0.0\n"
        ),
        "all_zero": (
            "# Time Cd Cs Cl CmRoll CmPitch CmYaw\n"
            "100 0.0 0.0 0.0 0.0 0.0 0.0\n"
            "101 0.0 0.0 0.0 0.0 0.0 0.0\n"
            "102 0.0 0.0 0.0 0.0 0.0 0.0\n"
            "103 0.0 0.0 0.0 0.0 0.0 0.0\n"
        ),
    }
    for name, body in bad_dats.items():
        p = tmp_path / f"{name}.dat"
        p.write_text(body, encoding="utf-8")
        res = parse_openfoam_force_coeffs(p, tail_fraction=1.0)
        assert res["converged"] == 0.0, f"Expected converged=0.0 for {name}, got {res}"

    # 3. Clean converged data still passes
    good_p = tmp_path / "good.dat"
    good_p.write_text(
        "# Time Cd Cs Cl CmRoll CmPitch CmYaw\n"
        "100 0.031 0.0 0.150 0.0 -0.010 0.0\n"
        "101 0.031 0.0 0.151 0.0 -0.010 0.0\n"
        "102 0.031 0.0 0.150 0.0 -0.011 0.0\n"
        "103 0.031 0.0 0.151 0.0 -0.010 0.0\n",
        encoding="utf-8",
    )
    res_good = parse_openfoam_force_coeffs(good_p, tail_fraction=1.0)
    assert res_good["converged"] == 1.0


def test_t06_deterministic_score_guards_and_anchor() -> None:
    """T-06: deterministic_score must reject NaN max_altitude, excess energy height, bad status, and preserve exact anchor."""
    from milcy.interfaces import EvaluationMetric

    base_kw = dict(
        speed_mps=6.0,
        flight_time_s=3.0,
        max_ld_ratio=8.0,
        steady_glide_fraction=1.0,
        stability=1.0,
        distance_m=15.0,
        max_altitude_m=1.6,
        landed=True,
        crashed=False,
        diverged=False,
        status="landed",
        launch_altitude_m=1.5,
    )

    # 1. Exact quantitative anchor (prevents silent scaling drift; QS-08)
    m_ok = EvaluationMetric(**base_kw)
    h_energy = 1.5 + (6.0 ** 2) / (2.0 * 9.80665)
    expected_ok = 3.0 * math.sqrt(min(8.0, 15.0 / h_energy, 25.0))
    assert abs(m_ok.deterministic_score - expected_ok) < 1e-12

    # Timeout status remains valid with 0.85 penalty
    m_timeout = EvaluationMetric(**{**base_kw, "landed": False, "status": "timeout"})
    assert abs(m_timeout.deterministic_score - expected_ok * 0.85) < 1e-12

    # 2. NaN / Inf / negative max_altitude_m and NaN bounce_count / negative launch_altitude_m
    for bad_ov in (
        {"max_altitude_m": float("nan")},
        {"max_altitude_m": float("inf")},
        {"max_altitude_m": -0.1},
        {"launch_altitude_m": -100.0},
        {"bounce_count": float("nan")},
    ):
        assert EvaluationMetric(**{**base_kw, **bad_ov}).deterministic_score == 0.0

    # 3. Perpetual-motion excess altitude (> h_energy + 0.5)
    assert EvaluationMetric(**{**base_kw, "max_altitude_m": 50.0}).deterministic_score == 0.0

    # 4. Non-normal statuses rejected
    for bad_status in ("rejected", "degenerate_mesh", "aeroelastic_buckled", "unknown_error"):
        assert EvaluationMetric(**{**base_kw, "status": bad_status}).deterministic_score == 0.0


def test_t07_validate_tier0_rejects_non_finite_all_config_fields() -> None:
    """T-07: validate_tier0 must reject NaN/Inf across all ParametricOrigamiConfig fields including deprecated/tuple fields."""
    import json
    from milcy.interfaces import ParametricKeelSpec, ParametricNoseSpec
    from milcy.search.grid import MAPElitesGridArchive

    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(device="cpu")

    # Sanity check: default config remains valid and strictly JSON-compliant
    c_ok = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="t07-ok")
    assert c_ok.metadata.get("tier0_valid") is True
    json.dumps(c_ok.to_dict(), allow_nan=False)

    bad_cases = [
        ("lock_fold_nan", ParametricOrigamiConfig(keel=ParametricKeelSpec(has_lock_fold=True, lock_fold_angle_deg=float("nan")))),
        ("lock_fold_inf", ParametricOrigamiConfig(keel=ParametricKeelSpec(has_lock_fold=True, lock_fold_angle_deg=float("inf")))),
        ("keel_layers_nan", ParametricOrigamiConfig(keel=ParametricKeelSpec(keel_layers=float("nan")))),
        ("keel_layers_ninf", ParametricOrigamiConfig(keel=ParametricKeelSpec(keel_layers=float("-inf")))),
        ("fold_angles_nan", ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_angles_deg=(float("nan"), 180.0)))),
        ("fold_angles_inf", ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_angles_deg=(180.0, float("inf"))))),
    ]
    for label, cfg in bad_cases:
        arc = MAPElitesGridArchive()
        cand = adapter.compile_candidate(cfg, candidate_id=f"t07-{label}")
        assert cand.metadata.get("tier0_valid") is False, f"{label} should fail Tier 0"
        cand.benchmark = bench.evaluate(cand)
        assert cand.benchmark.valid is False, f"{label} should fail benchmark"
        assert arc.add_candidate(cand) is False, f"{label} must not enter archive"


def test_t08_stl_export_thickness_symmetry_and_coplanar_overlap(tmp_path: Path) -> None:
    """T-08: STL export must reject invalid thickness, preserve Z-mirror symmetry, and cluster only positive-area coplanar overlaps."""
    import pytest
    from milcy.cfd.stl_export import export_candidate_to_stl, export_faces_to_stl

    # 1. Invalid thickness_m (<= 0, NaN, Inf) must raise ValueError
    sq = SimpleNamespace(poly3d=[(0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.1, 0.0, 0.1), (0.0, 0.0, 0.1)], group="wing_r")
    cand = OrigamiAdapter().compile_candidate(
        ParametricOrigamiConfig(
            wing=ParametricWingSpec(dihedral_deg=5.0, elevon_left_deg=2.0, elevon_right_deg=2.0, has_winglet=True, winglet_angle_deg=60.0)
        ),
        candidate_id="t08-sym",
    )
    for bad_t in (0.0, -0.001, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            export_faces_to_stl([sq], tmp_path / "bad_faces.stl", thickness_m=bad_t)
        with pytest.raises(ValueError):
            export_candidate_to_stl(cand, tmp_path / "bad_cand", thickness_m=bad_t)

    # 2. Symmetric aircraft STL vertices must be Z-mirror symmetric (< 0.1 mm)
    stl_path, _ = export_candidate_to_stl(cand, tmp_path / "sym_out", thickness_m=0.0008)
    verts = [
        [float(x) for x in line.split()[1:4]]
        for line in stl_path.read_text(encoding="utf-8").splitlines()
        if line.strip().startswith("vertex ")
    ]
    V = np.unique(np.round(np.asarray(verts, dtype=float), 7), axis=0)
    Vm = V.copy()
    Vm[:, 2] *= -1.0
    max_mirror_err = float(np.max(np.min(np.linalg.norm(V[:, None, :] - Vm[None, :, :], axis=2), axis=1)))
    assert max_mirror_err < 1.0e-4, f"Z-mirror asymmetry {max_mirror_err*1e3:.4f} mm >= 0.1 mm"

    # 3a. Axis-aligned coplanar overlapping faces must be separated (4 distinct Y planes)
    f_outer = SimpleNamespace(poly3d=[(0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.1, 0.0, 0.1), (0.0, 0.0, 0.1)], group="wing_r")
    f_inner = SimpleNamespace(poly3d=[(0.02, 0.0, 0.02), (0.08, 0.0, 0.02), (0.08, 0.0, 0.08), (0.02, 0.0, 0.08)], group="flap_extra")
    p_ov = tmp_path / "coplanar_overlap.stl"
    export_faces_to_stl([f_outer, f_inner], p_ov, thickness_m=0.001)
    ys_ov = sorted({round(float(l.split()[2]), 6) for l in p_ov.read_text(encoding="utf-8").splitlines() if l.strip().startswith("vertex ")})
    assert len(ys_ov) == 4, f"Expected 4 separated Y planes for coplanar overlap, got {ys_ov}"

    # 3b. Edge-adjacent non-overlapping coplanar faces must NOT be merged/shifted apart (2 Y planes)
    f_left = SimpleNamespace(poly3d=[(0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.1, 0.0, -0.1), (0.0, 0.0, -0.1)], group="wing_l")
    p_adj = tmp_path / "coplanar_adjacent.stl"
    export_faces_to_stl([f_outer, f_left], p_adj, thickness_m=0.001)
    ys_adj = sorted({round(float(l.split()[2]), 6) for l in p_adj.read_text(encoding="utf-8").splitlines() if l.strip().startswith("vertex ")})
    assert ys_adj == [-0.0005, 0.0005], f"Edge-adjacent wings were erroneously shifted: {ys_adj}"


def test_t09_nelder_mead_asymmetric_boundary_and_max_iter_zero() -> None:
    """T-09: Fix asymmetric elevon score inversion (S-03), projected boundary cost (S-07), and max_iter=0 / zero-width bounds (QF-05)."""
    import pytest
    from milcy.interfaces import EvaluationMetric, FlightBenchmarkResult
    from milcy.trim.nelder_mead import NelderMeadTrimOptimizer

    class _MockTrimBench(DeterministicFlightBenchmark):
        def __init__(self) -> None:
            super().__init__(device="cpu")

        def _score_cand(self, cand: AircraftCandidate) -> FlightBenchmarkResult:
            m = EvaluationMetric(6.0, 2.0, 5.0, 0.8, 0.8, 10.0, 1.5, True, False, False, "landed")
            e = 0.5 * (cand.config.wing.elevon_left_deg + cand.config.wing.elevon_right_deg)
            d = cand.config.wing.dihedral_deg
            asym = abs(cand.config.wing.elevon_left_deg - cand.config.wing.elevon_right_deg)
            sc = max(0.0, 0.85 - 0.05 * ((e - 2.0) ** 2 + (d - 4.0) ** 2) - 0.5 * asym)
            res = FlightBenchmarkResult(m, m, composite_score=sc, valid=True)
            cand.benchmark = res
            return res

        def evaluate_candidate(self, cand: AircraftCandidate) -> FlightBenchmarkResult:
            return self._score_cand(cand)

        def evaluate_batch(self, cands):
            return [self._score_cand(c) for c in cands]

    adapter = OrigamiAdapter()
    bench = _MockTrimBench()

    # 1. S-03: Asymmetric elevon input with high_fidelity=False must apply symmetric optimum without score inversion
    c_asym = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(elevon_left_deg=1.0, elevon_right_deg=3.0, dihedral_deg=4.0)),
        candidate_id="t09-asym",
    )
    c_asym.benchmark = FlightBenchmarkResult(
        EvaluationMetric(6.0, 2.0, 5.0, 0.8, 0.8, 10.0, 1.5, True, False, False, "landed"),
        EvaluationMetric(6.0, 2.0, 5.0, 0.8, 0.8, 10.0, 1.5, True, False, False, "landed"),
        composite_score=0.0,
        valid=False,
    )
    nm = NelderMeadTrimOptimizer(adapter=adapter, benchmark=bench, max_iter=5, high_fidelity=False)
    tr_asym = nm.optimize_trim(c_asym)
    assert tr_asym.optimized_score >= tr_asym.initial_score
    assert tr_asym.optimized_score == pytest.approx(0.85, abs=1.0e-9)
    assert (c_asym.config.wing.elevon_left_deg, c_asym.config.wing.elevon_right_deg) == (2.0, 2.0)

    # 2. S-07: Projected out-of-bounds evaluation must return pure feasible cost (-score), matching boundary evaluation
    nm_bnd = NelderMeadTrimOptimizer(
        adapter=adapter, benchmark=bench, max_iter=5, elevon_bounds=(-4.0, 8.0), dihedral_bounds=(0.0, 8.0)
    )
    c_bnd, pt_bnd, _ = nm_bnd._evaluate_point(8.0, 4.0, c_asym)
    c_oob, pt_oob, _ = nm_bnd._evaluate_point(12.0, 4.0, c_asym)
    assert pt_bnd == pt_oob == (8.0, 4.0)
    assert c_oob == pytest.approx(c_bnd, abs=1.0e-12)

    # 3a. QF-05: max_iter=0 must execute 0 iterations and preserve monotonicity
    c_zero = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(elevon_left_deg=2.0, elevon_right_deg=2.0, dihedral_deg=4.0)),
        candidate_id="t09-maxiter0",
    )
    nm_zero = NelderMeadTrimOptimizer(adapter=adapter, benchmark=bench, max_iter=0)
    tr_zero = nm_zero.optimize_trim(c_zero)
    assert tr_zero.iterations == 0
    assert tr_zero.optimized_score >= tr_zero.initial_score

    # 3b. QF-05: Zero-width bounds with out-of-bounds initial config must evaluate single feasible point cleanly
    c_zw = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(elevon_left_deg=45.0, elevon_right_deg=45.0, dihedral_deg=20.0)),
        candidate_id="t09-zerowidth",
    )
    c_zw.benchmark = FlightBenchmarkResult(
        EvaluationMetric(6.0, 2.0, 5.0, 0.8, 0.8, 10.0, 1.5, True, False, False, "landed"),
        EvaluationMetric(6.0, 2.0, 5.0, 0.8, 0.8, 10.0, 1.5, True, False, False, "landed"),
        composite_score=0.0,
        valid=False,
    )
    nm_zw = NelderMeadTrimOptimizer(
        adapter=adapter, benchmark=bench, max_iter=5, elevon_bounds=(2.0, 2.0), dihedral_bounds=(4.0, 4.0)
    )
    tr_zw = nm_zw.optimize_trim(c_zw)
    assert tr_zw.optimized_score >= tr_zw.initial_score
    assert tr_zw.optimized_score == pytest.approx(0.85, abs=1.0e-9)
    assert (c_zw.config.wing.elevon_left_deg, c_zw.config.wing.elevon_right_deg, c_zw.config.wing.dihedral_deg) == (2.0, 2.0, 4.0)


def test_t10_asme_gci_rejects_nonfinite_and_divergent_extrapolation() -> None:
    """T-10: compute_asme_gci must not fabricate Richardson extrapolation or GCI on NaN/Inf, invalid ratios, or divergent grids (F-06, QP-09)."""
    import json
    from tools.run_openfoam_vv_suite import compute_asme_gci

    # 1. F-06: NaN/Inf input must return convergence_type='invalid' with None outputs and valid strict JSON (no NaN)
    res_nan = compute_asme_gci(float("nan"), 0.52, 0.55, 1.5, 1.5)
    assert res_nan["convergence_type"] == "invalid"
    assert res_nan["coarse"] is None
    assert res_nan["p_obs"] is None
    assert res_nan["p_used"] is None
    assert res_nan["extrapolated_fine"] is None
    assert res_nan["gci_fine_pct"] is None
    json.dumps(res_nan, allow_nan=False)

    res_inf = compute_asme_gci(0.50, float("inf"), 0.55, 1.5, 1.5)
    assert res_inf["convergence_type"] == "invalid"
    assert res_inf["extrapolated_fine"] is None
    assert res_inf["gci_fine_pct"] is None
    json.dumps(res_inf, allow_nan=False)

    # 1b. Invalid refinement ratio (r <= 1.0) must return 'invalid' cleanly (batch survival contract)
    res_ratio = compute_asme_gci(0.50, 0.52, 0.55, 1.0, 1.5)
    assert res_ratio["convergence_type"] == "invalid"
    assert res_ratio["extrapolated_fine"] is None
    assert res_ratio["gci_fine_pct"] is None

    # 2. QP-09: Monotonic divergence (R >= 1.0) must NOT fabricate Richardson extrapolation or GCI
    res_div = compute_asme_gci(0.50, 0.52, 0.58, 1.5, 1.5)
    assert res_div["convergence_type"] == "divergent"
    assert math.isclose(res_div["R"], 3.0, rel_tol=1.0e-12)
    assert res_div["p_obs"] is None
    assert res_div["p_used"] is None
    assert res_div["extrapolated_fine"] is None
    assert res_div["gci_fine_pct"] is None
    json.dumps(res_div, allow_nan=False)

# =============================================================================
# Paper Review Audit Regressions (T-01 .. T-11)
# =============================================================================

def test_t01_sim_to_real_design_level_mwu_speed_confound_and_guards(tmp_path: Path) -> None:
    """T-01: design-level MWU, Q25/CVaR20, speed-confounding flag, 80gsm default, MAPE zero guard, NaN rejection."""
    import csv
    import math
    import pytest
    from tools.analyze_sim_to_real import CSV_FIELDNAMES, _config_from_dict, analyze_trials

    # 1. _config_from_dict default paper_gsm=80.0 and grain_angle_deg preservation
    cfg = _config_from_dict({"grain_angle_deg": 15.0})
    assert math.isclose(cfg.paper_gsm, 80.0, abs_tol=1e-9)
    assert math.isclose(cfg.grain_angle_deg, 15.0, abs_tol=1e-9)

    # 2. NaN CSV input must raise ValueError instead of poisoning JSON
    csv_nan = tmp_path / "nan_trials.csv"
    with csv_nan.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(CSV_FIELDNAMES))
        w.writeheader()
        for did, m in [("d1", "nan"), ("d2", "5.0")]:
            w.writerow({
                "design_id": did, "trial_idx": 1, "launch_speed_class": "low_6ms",
                "sim_distance_m": "5.0", "measured_distance_m": m,
            })
    with pytest.raises(ValueError, match="(?i)finite|nan"):
        analyze_trials(csv_nan, bootstrap=50, seed=42)

    # 3. Design-level MWU (4 vs 4), Q25/CVaR20, zero-distance MAPE guard, and multi-speed confounding flag
    csv_ok = tmp_path / "design_level.csv"
    with csv_ok.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(CSV_FIELDNAMES))
        w.writeheader()
        rows = [
            ("ref_1", "low_6ms", 5.0, [0.0, 4.0, 5.0, 6.0, 5.5]),
            ("ref_2", "low_6ms", 6.0, [5.5, 6.0, 6.2, 5.8, 6.1]),
            ("ref_3", "low_6ms", 7.0, [6.5, 7.0, 7.2, 6.8, 7.1]),
            ("ref_4", "low_6ms", 8.0, [7.5, 8.0, 8.2, 7.8, 8.1]),
            ("elite_1", "low_6ms", 10.0, [10.0, 10.2, 9.8, 10.1, 9.9]),
            ("elite_2", "low_6ms", 11.0, [11.0, 11.2, 10.8, 11.1, 10.9]),
            ("elite_3", "low_6ms", 12.0, [12.0, 12.2, 11.8, 12.1, 11.9]),
            ("elite_4", "low_6ms", 13.0, [13.0, 13.2, 12.8, 13.1, 12.9]),
            ("ref_1", "mid_10ms", 9.0, [9.0, 9.2]),
            ("elite_1", "mid_10ms", 15.0, [15.0, 15.2]),
        ]
        for did, sc, sim_d, meas in rows:
            for idx, m in enumerate(meas, start=1):
                w.writerow({
                    "design_id": did, "trial_idx": idx, "launch_speed_class": sc,
                    "sim_distance_m": f"{sim_d:.4f}", "measured_distance_m": f"{m:.4f}",
                    "launch_height_m": "1.50",
                })
    out_json = tmp_path / "out.json"
    rep = analyze_trials(csv_ok, output_json=out_json, bootstrap=50, seed=42)
    assert rep["agreement"]["pooled_speed_confounded"] is True
    low = rep["by_speed_class"]["low_6ms"]
    assert low["agreement"]["pooled_speed_confounded"] is False
    assert "speed_scaling_bias_ratio" in low["agreement"]
    assert "measured_q25_m" in low["per_design"]["ref_1"]
    assert "measured_cvar20_m" in low["per_design"]["ref_1"]
    # Zero-distance trial must not explode trial MAPE to 1e11%
    assert low["agreement"]["errors_trial"]["mape_pct"] < 100.0
    dmw = low["agreement"]["elite_vs_reference_design_level_mannwhitney"]
    assert dmw is not None
    assert dmw["elite_design_n"] == 4
    assert dmw["reference_design_n"] == 4
    assert dmw["p_value"] < 0.05
    assert "cliffs_delta" in dmw


def test_t02_calibration_loao_cv_and_7airframe_suite() -> None:
    """T-02: Default group CV must use all unique airframes (7-fold for 7 airframes) and default suite must include 7 airframes (21 cases)."""
    from milcy.cfd.calibration import CFDCalibrationPoint, evaluate_calibration_kfold
    from tools.calibrate_from_openfoam import _default_calibration_suite

    suite = _default_calibration_suite()
    cids = [item[0] for item in suite]
    assert len(suite) == 7
    assert "cal_low_ar_dart_070" in cids
    assert "cal_low_ar_dart_080" in cids
    assert sum(len(item[2]) for item in suite) == 21

    # 7 distinct airframes x 2 points = 14 points -> default k_folds=None must run 7-fold LOAO CV
    pts = [
        CFDCalibrationPoint(
            candidate_id=f"airframe_{i}",
            speed_mps=8.0,
            alpha_deg=4.0 + 4.0 * j,
            vlm_cl=0.10 * (j + 1),
            vlm_cd=0.015 * (j + 1),
            vlm_cm=-0.005 * (j + 1),
            cfd_cl=0.12 * (j + 1),
            cfd_cd=0.028 * (j + 1),
            cfd_cm=-0.006 * (j + 1),
            ar=0.70 + 0.08 * i,
        )
        for i in range(7)
        for j in range(2)
    ]
    cv = evaluate_calibration_kfold(pts, parsimonious=True)
    assert cv.get("cv_folds_used") == 7.0


def test_t03_stage4_vlm_grid_ssot_and_disjoint_dryden_seeds() -> None:
    """T-03: Stage 4 VLM grid SSOT must match cli/tools (12x6) and adjacent experiment seeds must have 0% Dryden seed overlap."""
    from milcy.eval.robustness import RobustnessEvaluator, STAGE4_DEFAULT_N_SPAN, STAGE4_DEFAULT_N_CHORD, derive_stage4_flight_seeds

    ev = RobustnessEvaluator()
    assert ev.n_span == STAGE4_DEFAULT_N_SPAN == 12
    assert ev.n_chord == STAGE4_DEFAULT_N_CHORD == 6

    # Adjacent experiment seeds 42..51 must share zero Dryden turbulence seeds (indices 0..4)
    seen = set()
    for s in range(42, 52):
        flight_seeds = derive_stage4_flight_seeds(s)
        assert len(flight_seeds) == 16
        dryden = set(flight_seeds[:5])
        assert len(dryden) == 5
        assert seen.isdisjoint(dryden), f"Overlap detected for seed {s}"
        seen.update(dryden)


def test_t04_paper_benchmarks_uniform_random_archive_ssot_and_holm_effects() -> None:
    """T-04: _make_archive uses ARCHIVE_BINS/RANGES, uniform random sampler spans full bounds, and Holm/Cliff's delta are computed."""
    import random
    from tools.run_paper_benchmarks import (
        ARCHIVE_BINS,
        ARCHIVE_RANGES,
        _cliffs_delta,
        _holm_bonferroni,
        _make_archive,
        _sample_uniform_config,
    )

    arch = _make_archive()
    assert arch.bins == ARCHIVE_BINS
    assert arch.ranges == ARCHIVE_RANGES

    # Uniform random sampler must cover both low and high wingspan/fold_count/dihedral bounds
    rng = random.Random(42)
    samples = [_sample_uniform_config(rng) for _ in range(200)]
    fold_counts = {c.nose.fold_count for c in samples}
    spans = [c.wing.wingspan_ratio for c in samples]
    assert {3, 4, 5, 6}.issubset(fold_counts)
    assert min(spans) < 0.50 and max(spans) > 0.85

    # Cliff's delta and Holm-Bonferroni
    assert abs(_cliffs_delta([10.0, 11.0, 12.0], [1.0, 2.0, 3.0]) - 1.0) < 1e-12
    adj = _holm_bonferroni([0.01, 0.04, 0.03])
    assert abs(adj[0] - 0.03) < 1e-12
    assert abs(adj[2] - 0.06) < 1e-12
    assert abs(adj[1] - 0.06) < 1e-12


def test_t05_surrogate_6dof_failure_feasibility_and_nelder_mead_unprojected_coords() -> None:
    """T-05: 6DoF failure must register feasible=False in surrogate, and Nelder-Mead must keep unprojected coords for penalized out-of-box points."""
    from milcy.interfaces import FlightBenchmarkResult, EvaluationMetric, ParametricOrigamiConfig
    from milcy.origami.adapter import OrigamiAdapter
    from milcy.search.engine import MAPElitesEngine
    from milcy.search.grid import MAPElitesGridArchive
    from milcy.trim.nelder_mead import NelderMeadTrimOptimizer

    class _Fail6DoFBenchmark:
        def evaluate_candidate(self, cand):
            bad = EvaluationMetric(speed_mps=6.0, distance_m=0.0, flight_time_s=0.1, max_ld_ratio=1.0, steady_glide_fraction=0.0, stability=0.0, max_altitude_m=1.5, landed=False, crashed=True, diverged=False, status="crashed")
            cand.benchmark = FlightBenchmarkResult(low_speed=bad, mid_speed=bad, composite_score=0.0, valid=False)
            return cand.benchmark

    arch = MAPElitesGridArchive()
    engine = MAPElitesEngine(archive=arch, adapter=OrigamiAdapter(), benchmark=_Fail6DoFBenchmark(), seed=42, use_surrogate=True)
    # Seed archive with one dummy valid elite so run_iterations mutates and evaluates
    base = OrigamiAdapter().compile_candidate(ParametricOrigamiConfig(), candidate_id="seed-0")
    ok_m = EvaluationMetric(speed_mps=6.0, distance_m=8.0, flight_time_s=2.0, max_ld_ratio=5.0, steady_glide_fraction=0.8, stability=0.9, max_altitude_m=1.5, landed=True, crashed=False, diverged=False, status="landed")
    base.benchmark = FlightBenchmarkResult(low_speed=ok_m, mid_speed=ok_m, composite_score=0.5, valid=True)
    arch.add_candidate(base)
    engine.run_iterations(3)
    # Every failed 6DoF evaluation must be observed with feasible=False (label 0.0)
    assert len(engine.surrogate._feas_ys) > 0
    assert any(v == 0.0 for v in engine.surrogate._feas_ys)

    # Nelder-Mead: out-of-bounds point must return unprojected coordinate matching its penalized cost
    opt = NelderMeadTrimOptimizer(
        adapter=OrigamiAdapter(),
        benchmark=_Fail6DoFBenchmark(),
        elevon_bounds=(-4.0, 8.0),
        dihedral_bounds=(0.0, 8.0),
        high_fidelity=False,
    )
    cost_oob, pt_oob, _ = opt._evaluate_point(10.0, 2.0, base)
    cost_bnd, pt_bnd, _ = opt._evaluate_point(8.0, 2.0, base)
    assert pt_oob == (8.0, 2.0)
    assert pt_bnd == (8.0, 2.0)
    assert cost_oob == cost_bnd


def test_t06_deterministic_score_allowlist_and_tier0_grain_angle_zero() -> None:
    """T-06: deterministic_score must reject inf max_altitude, negative launch_altitude, and non-allowlisted statuses; validate_tier0 must enforce grain_angle_deg==0."""
    from milcy.interfaces import EvaluationMetric, ParametricOrigamiConfig
    from milcy.origami.adapter import OrigamiAdapter, validate_tier0

    base_kw = dict(
        speed_mps=8.0, distance_m=10.0, flight_time_s=2.0, max_ld_ratio=6.0,
        steady_glide_fraction=0.8, stability=0.9, max_altitude_m=1.6,
        landed=True, crashed=False, diverged=False, status="landed", launch_altitude_m=1.5,
    )
    assert EvaluationMetric(**base_kw).deterministic_score > 0.0
    assert EvaluationMetric(**{**base_kw, "max_altitude_m": float("inf")}).deterministic_score == 0.0
    assert EvaluationMetric(**{**base_kw, "launch_altitude_m": -10.0}).deterministic_score == 0.0
    for bad_status in ("rejected", "aeroelastic_buckled", "degenerate_mesh", "unknown_anomaly"):
        assert EvaluationMetric(**{**base_kw, "status": bad_status}).deterministic_score == 0.0

    # Tier-0 must reject grain_angle_deg=90.0 (strict longitudinal grain 0 deg SSOT)
    cand90 = OrigamiAdapter().compile_candidate(ParametricOrigamiConfig(grain_angle_deg=90.0), candidate_id="grain-90")
    ok, reasons = validate_tier0(cand90)
    assert ok is False
    assert any("grain_angle_deg" in r for r in reasons)


def test_t07_aeroelastic_nonfinite_and_deadload_guard_and_stl_thickness_validation(tmp_path: Path) -> None:
    """T-07: elastica_cantilever_tip must handle inf/nan and high dead-load without ValueError/NaN/negative z_tip; export_faces_to_stl must reject thickness_m<=0."""
    import math
    import pytest
    from milcy.aero.aeroelastic import elastica_cantilever_tip
    from milcy.cfd.stl_export import export_candidate_to_stl
    from milcy.interfaces import ParametricOrigamiConfig
    from milcy.origami.adapter import OrigamiAdapter

    # 1. Dead-load inf/nan and extreme load lambda=2000 must return finite values with z_tip >= 0
    z_inf, y_inf, th_inf = elastica_cantilever_tip(0.10, float("inf"), 1.0e-4, follower_load=False)
    assert all(math.isfinite(v) for v in (z_inf, y_inf, th_inf)) and 0.0 <= z_inf <= 1.0e-6
    assert abs(th_inf - 0.5 * math.pi) < 1.0e-6
    with pytest.raises(ValueError):
        elastica_cantilever_tip(float("nan"), 1.0, 1.0e-4, follower_load=False)
    z_hi, y_hi, th_hi = elastica_cantilever_tip(0.10, 20.0, 1.0e-5, follower_load=False)
    assert all(math.isfinite(v) for v in (z_hi, y_hi, th_hi)) and 0.0 <= z_hi < 0.02
    assert th_hi > 1.5 and math.hypot(z_hi, y_hi) < 0.10

    # 2. export_faces_to_stl must reject negative/zero/non-finite thickness_m instead of returning false negative metadata
    cand = OrigamiAdapter().compile_candidate(ParametricOrigamiConfig(), candidate_id="stl-thick")
    with pytest.raises(ValueError, match="(?i)thickness"):
        export_candidate_to_stl(cand, tmp_path, thickness_m=-0.005)
    with pytest.raises(ValueError, match="(?i)thickness"):
        export_candidate_to_stl(cand, tmp_path, thickness_m=0.0)


def test_t08_openfoam_cm_tail_std_convergence_gate_and_stl_cli_default(tmp_path: Path) -> None:
    """T-08: parse_openfoam_force_coeffs must compute cm_tail_std and reject oscillating Cm; export_origami_stl CLI default must be 0.8 mm."""
    from milcy.cfd.openfoam_case import parse_openfoam_force_coeffs

    fc = tmp_path / "coefficient.dat"
    lines = ["# Time Cd Cs Cl CmRoll CmPitch CmYaw\n"]
    for i in range(1, 21):
        cm = 0.50 if i % 2 == 0 else -0.50
        lines.append(f"{i} 0.030 0.000 0.160 0.000 {cm:.4f} 0.000\n")
    fc.write_text("".join(lines), encoding="utf-8")
    parsed = parse_openfoam_force_coeffs(fc)
    assert "cm_tail_std" in parsed
    assert parsed["cm_tail_std"] > 0.4
    assert parsed["converged"] == 0.0

    src = Path("tools/export_origami_stl.py").read_text(encoding="utf-8")
    assert "default=0.8" in src


def test_t09_field_test_kit_median_quantiles_design_mwu_and_nose_crease_clip(tmp_path: Path, shared_field_test_kit) -> None:
    """T-09: prepare_field_test_kit --analyze must emit median/IQR/Q25/CVaR20, median Spearman, and design-level MWU; nose_reinforce clipping must not cross main wing."""
    import csv
    from tools.generate_printable_a4 import _clip_nose_crease_segment
    from tools.prepare_field_test_kit import analyze_field_test_results

    # 1. Nose reinforce crease clipping must stay within nose band (v >= 1 - nose_length_ratio - 0.05), never crossing down to v=0
    p0, p1 = _clip_nose_crease_segment((0.35, 0.85), (0.20, 0.65), is_left=True, nose_length_ratio=0.30)
    assert min(p0[1], p1[1]) >= 0.60 - 1e-6

    # 2. Field test kit analysis must report median/IQR/Q25/CVaR20, median Spearman, and design-level MWU
    kit_dir, manifest = shared_field_test_kit
    pred_by_id = {p["plane_id"]: float(p["pred_distance_m"]) for p in manifest["planes"]}
    csv_in = kit_dir / "field_test_log_template.csv"
    rows = list(csv.DictReader(csv_in.open("r", encoding="utf-8", newline="")))
    for r in rows:
        d = pred_by_id[r["plane_id"]]
        r["distance_m"] = f"{d + 0.2:.3f}"
        r["flight_time_s"] = "1.50"
        r["crashed"] = "0"
    filled = tmp_path / "filled.csv"
    with filled.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    res = analyze_field_test_results(filled, kit_dir / "manifest.json")
    assert "spearman_distance_median_rho" in res
    assert "elite_vs_reference_design_level_mannwhitney" in res
    first_plane = res["per_plane"][0]
    for k in ("obs_distance_median_m", "obs_distance_iqr_m", "obs_distance_q25_m", "obs_distance_cvar20_m"):
        assert k in first_plane


def test_t12_cycle2_elastica_root_residual_and_multispeed_design_mwu_guard(tmp_path: Path) -> None:
    """T-12: elastica dead-load w=500 must not slip past root BC residual; multi-speed top-level design MWU must not double-count designs."""
    import csv
    import math
    from milcy.aero.aeroelastic import elastica_cantilever_tip
    from tools.analyze_sim_to_real import analyze_trials

    # 1. Dead-load shooting at w=500 N/m (lambda=500) must satisfy inextensible arc-length envelope
    z500, y500, th500 = elastica_cantilever_tip(0.10, 500.0, 1.0e-3, follower_load=False)
    assert all(math.isfinite(v) for v in (z500, y500, th500))
    assert 0.0 <= z500 < 0.02 and th500 > 1.5
    assert 0.90 * 0.10 <= math.hypot(z500, y500) < 0.10

    # 2. Multi-speed CSV with 2v2 designs must NOT double-count to 4v4 in top-level design-level MWU
    csv_path = tmp_path / "multi_speed.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["design_id", "launch_speed_class", "trial_idx", "sim_distance_m", "measured_distance_m", "flight_time_s"])
        for did, base in [("elite_1", 10.0), ("elite_2", 9.5), ("ref_1", 7.0), ("ref_2", 6.5)]:
            for sc, mult in [("low_6mps", 1.0), ("mid_10mps", 1.5)]:
                for tidx in range(1, 4):
                    w.writerow([did, sc, tidx, f"{base * mult:.2f}", f"{base * mult + 0.1:.2f}", "1.5"])
    rep = analyze_trials(csv_path, bootstrap=100, seed=42)
    assert rep["agreement"]["pooled_speed_confounded"] is True
    assert rep["agreement"]["elite_vs_reference_design_level_mannwhitney"] is None
    assert rep["by_speed_class"]["low_6mps"]["agreement"]["elite_vs_reference_design_level_mannwhitney"]["elite_design_n"] == 2


def test_to_g07_exact_inextensible_elastica_foreshortening_z_tip_sq() -> None:
    """TO-G07 (#84): compute_aeroelastic_flex_detailed must use exact (z_tip/L)^2 foreshortening and strictly exceed linear approx at large flex."""
    from milcy.aero.benchmark import DeterministicFlightBenchmark
    from milcy.origami.adapter import OrigamiAdapter
    from milcy.interfaces import ParametricOrigamiConfig, ParametricWingSpec

    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    cand = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(wingspan_ratio=0.78, has_winglet=False), paper_gsm=80.0),
        candidate_id="tog07-exact-ztip",
    )
    pol = bench.build_polar(cand, speed_mps=8.0)
    tip_r, dih, stiff, f_eff = bench.compute_aeroelastic_flex_detailed(cand, pol, speed_mps=10.0)
    assert bench.compute_aeroelastic_flex(cand, pol, speed_mps=10.0) == (tip_r, dih, stiff)
    assert 0.55 <= f_eff < 1.0
    linear_approx = max(0.55, 1.0 - 0.5 * (min(tip_r, 0.9) ** 2))
    assert f_eff < linear_approx


def test_iss84_elastica_foreshortening_small_large_and_monotonicity() -> None:
    """#84: confirm small-deflection (z_tip/L)^2 scaling, bounded large-deflection projection, and monotonic flex scaling."""
    from milcy.aero.benchmark import DeterministicFlightBenchmark
    from milcy.interfaces import ParametricOrigamiConfig, ParametricWingSpec
    from milcy.origami.adapter import OrigamiAdapter

    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")

    # 1. Small deflection (stiff wing, low speed): second-order foreshortening close to 1.0
    stiff_cand = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(wingspan_ratio=0.60, has_winglet=False), paper_gsm=160.0),
        candidate_id="iss84-small",
    )
    stiff_pol = bench.build_polar(stiff_cand, speed_mps=4.0)
    tip_s, dih_s, _, f_small = bench.compute_aeroelastic_flex_detailed(stiff_cand, stiff_pol, speed_mps=4.0)
    assert 0.0 <= tip_s < 0.10
    assert 0.98 < f_small <= 1.0

    # 2. Large deflection / buckling (thin wing, high speed): bounded projection at floor 0.55
    flex_cand = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(wingspan_ratio=0.80, has_winglet=False), paper_gsm=45.0),
        candidate_id="iss84-large",
    )
    flex_pol = bench.build_polar(flex_cand, speed_mps=10.0)
    tip_l, dih_l, _, f_large = bench.compute_aeroelastic_flex_detailed(flex_cand, flex_pol, speed_mps=16.0)
    assert tip_l > tip_s
    assert dih_l >= dih_s
    assert 0.55 <= f_large < f_small

    # 3. Monotonic induced-drag scaling (1/f_eff) and effective dihedral shift across decreasing paper stiffness
    prev_dih = -1.0
    prev_inv_f = 0.0
    for gsm in (160.0, 100.0, 80.0, 60.0):
        cand = adapter.compile_candidate(
            ParametricOrigamiConfig(wing=ParametricWingSpec(wingspan_ratio=0.72, has_winglet=False), paper_gsm=gsm),
            candidate_id=f"iss84-gsm-{int(gsm)}",
        )
        pol = bench.build_polar(cand, speed_mps=8.0)
        _, dih, _, f_eff = bench.compute_aeroelastic_flex_detailed(cand, pol, speed_mps=10.0)
        assert 0.55 <= f_eff <= 1.0
        inv_f = 1.0 / f_eff
        assert dih >= prev_dih - 1e-9
        assert inv_f >= prev_inv_f - 1e-9
        prev_dih = dih
        prev_inv_f = inv_f


def test_iss112_componentwise_cd0_re_scaling_and_ref_wide_glider_box() -> None:
    """#112: 6DoF cd0_dyn must scale laminar (Re^-0.5), form (Re^-exp), and pressure (Re^0) components separately with scalar/vec parity, and ref_wide_glider must fit the [3, 5] search box."""
    import random
    import pytest
    from milcy.aero.benchmark import DeterministicFlightBenchmark
    from milcy.aero.flight_6dof import LightweightFlight6DoF
    from milcy.aero.vlm import VLMPolar
    from milcy.interfaces import ParametricOrigamiConfig
    from milcy.origami.adapter import OrigamiAdapter, validate_tier0
    from tools.run_paper_benchmarks import _sample_uniform_random_config, reference_hand_designs

    # 1. VLM populates component-wise cd0 fields summing to cd0
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss112-vlm")
    pol = bench.build_polar(cand, speed_mps=8.0)
    assert pol.cd0_lam is not None and pol.cd0_re_form is not None and pol.cd0_const is not None
    assert max(pol.cd0_lam + pol.cd0_re_form + pol.cd0_const, 0.008) == pytest.approx(pol.cd0, rel=1e-9, abs=1e-9)

    # 2. Pure laminar (Re^-0.5) vs pure pressure (Re^0) at low launch speed (4 m/s < ref 10 m/s)
    base_kw = dict(
        cl0=0.05, cl_alpha=2.2, cm0=0.03, cm_alpha=-0.25, cd0=0.04, induced_k=0.35,
        cl_max=0.95, stall_alpha_deg=18.0, panel_count=32, ref_area_m2=0.025,
        ref_chord_m=0.14, ref_span_m=0.18, static_margin_norm=0.25,
        ref_speed_mps=10.0, cd0_re_exp=0.35,
    )
    pol_lam = VLMPolar(**base_kw, cd0_lam=0.04, cd0_re_form=0.0, cd0_const=0.0)
    pol_const = VLMPolar(**base_kw, cd0_lam=0.0, cd0_re_form=0.0, cd0_const=0.04)
    sim_vec = LightweightFlight6DoF(device="cpu")
    sim_vec._SCALAR_FASTPATH_MAX_BATCH = 0
    res_vec = sim_vec.simulate_batch(
        [pol_lam, pol_const], [0.005, 0.005], [4.0, 4.0],
        duration_s=2.0, dt=0.002,
    )
    sim_sca = LightweightFlight6DoF(device="cpu")
    sim_sca._SCALAR_FASTPATH_MAX_BATCH = 64
    res_sca = sim_sca.simulate_batch(
        [pol_lam, pol_const], [0.005, 0.005], [4.0, 4.0],
        duration_s=2.0, dt=0.002,
    )
    # Re^0 pressure-only polar does not suffer Re^-0.5 low-speed drag increase, so it flies farther
    assert res_sca[1].distance_m > res_sca[0].distance_m + 0.05
    for r_v, r_s in zip(res_vec, res_sca):
        assert r_v.distance_m == pytest.approx(r_s.distance_m, abs=1e-9)
        assert r_v.flight_time_s == pytest.approx(r_s.flight_time_s, abs=1e-9)

    # 3. ref_wide_glider and uniform sampler align with [3, 5] search box
    designs = reference_hand_designs()
    rwg = designs["ref_wide_glider"]
    assert 3 <= rwg.nose.fold_count <= 5
    cand_rwg = adapter.compile_candidate(rwg, candidate_id="ref_wide_glider")
    ok, reasons = validate_tier0(cand_rwg)
    assert ok is True, f"ref_wide_glider failed Tier 0: {reasons}"
    rng = random.Random(123)
    for _ in range(40):
        cfg = _sample_uniform_random_config(rng)
        assert 3 <= cfg.nose.fold_count <= 5


def test_iss96_vlm_grid_convergence_artifact_and_stage_grid_ssot() -> None:
    """#96: docs/data/vlm_grid_convergence.json must archive 8x4..24x12 sweep across 3 refs + 10 elites with rho >= 0.95 threshold identification and Stage 2/4 SSOT."""
    import json
    import math
    from pathlib import Path
    from milcy.eval.robustness import STAGE4_DEFAULT_N_CHORD, STAGE4_DEFAULT_N_SPAN
    from tools.run_vlm_grid_convergence import spearman_rho

    repo_root = Path(__file__).resolve().parents[1]
    artifact = repo_root / "docs" / "data" / "vlm_grid_convergence.json"
    assert artifact.exists(), "docs/data/vlm_grid_convergence.json is missing"
    data = json.loads(artifact.read_text(encoding="utf-8"))

    assert data["issue"] == "#96"
    assert data["grids"] == ["8x4", "12x6", "16x8", "20x10", "24x12"]
    assert data["reference_grid"] == "24x12"
    assert data["reference_count"] == 3
    assert data["elite_count"] == 10
    assert data["airframe_count"] == 13
    assert data["stage_grid_ssot"]["stage4_default"] == f"{STAGE4_DEFAULT_N_SPAN}x{STAGE4_DEFAULT_N_CHORD}"

    required_metrics = ("CL", "CD", "Cm", "SM", "distance_m", "robustness_score")
    for g in data["grids"]:
        rows = data["results_by_grid"][g]
        assert len(rows) == 13
        for row in rows:
            for k in required_metrics:
                assert math.isfinite(float(row[k])), f"Non-finite {k} in {g}/{row['airframe_id']}"
        corrs = data["rank_correlations_vs_reference"][g]
        for k in required_metrics:
            assert -1.0 <= float(corrs[k]) <= 1.0 + 1e-9

    assert data["min_resolution_achieving_threshold"]["flight_and_robustness"] in data["grids"]
    for k in required_metrics:
        assert data["min_resolution_achieving_threshold"]["per_metric"][k] in data["grids"]
    # Tie-aware Spearman helper sanity check
    assert spearman_rho([1.0, 2.0, 2.0, 4.0], [1.0, 2.0, 2.0, 4.0]) == 1.0


def test_iss113_shared_e2e_fixtures_preserve_artifacts(shared_cli_pipeline_run, shared_field_test_kit) -> None:
    """#113: session-scoped E2E fixtures must expose complete CLI pipeline and field-test-kit outputs without duplication."""
    out_dir, res = shared_cli_pipeline_run
    kit_dir, manifest = shared_field_test_kit
    assert (out_dir / "summary.json").exists()
    assert len(res["top_results"]) >= 1
    assert (kit_dir / "manifest.json").exists()
    assert len(manifest["planes"]) == 5
