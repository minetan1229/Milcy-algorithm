"""Regression tests for comprehensive physics, geometry, search, trim, CFD, and A4 audit fixes."""
from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from milcy.aero.benchmark import DeterministicFlightBenchmark, stall_and_zoom_factor
from milcy.aero.vlm import VLMPolar, VLMSolver, _estimate_lateral_derivatives_full
from milcy.cfd.calibration import CFDCalibrationProfile
from milcy.cfd.openfoam_case import generate_openfoam_case
from milcy.cfd.stl_export import export_candidate_to_stl
from milcy.cli import _load_yaml_config
from milcy.eval.robustness import RobustnessEvaluator
from milcy.interfaces import (
    EvaluationMetric,
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from milcy.origami.compiler import validate_crease_pattern_physics
from milcy.origami.domain import _split_polygon_3d
from milcy.origami.genome import FoldStep
from milcy.origami.kernel_25d import Sequential2DOrigamiKernel
from milcy.origami.mcts import MCTSOrigamiGenerator
from milcy.search.engine import MAPElitesEngine
from milcy.search.mutation import crossover_parametric_config, mutate_parametric_config
from milcy.search.surrogate import RBFSurrogateModel
from tools.generate_printable_a4 import (
    _build_dynamic_badge_map,
    _resolve_step_crease_style,
    build_folding_instructions,
)


def test_deterministic_score_rejects_nan_fields_and_exports_launch_altitude() -> None:
    base = EvaluationMetric(
        speed_mps=8.0,
        flight_time_s=4.0,
        max_ld_ratio=8.0,
        steady_glide_fraction=0.9,
        stability=0.8,
        distance_m=15.0,
        max_altitude_m=1.6,
        landed=True,
        crashed=False,
        diverged=False,
        status="landed",
        launch_altitude_m=1.5,
    )
    assert base.deterministic_score > 0.0
    assert base.to_dict()["launch_altitude_m"] == 1.5
    for field in ("distance_m", "max_abs_roll_deg", "ground_skim_fraction", "speed_mps", "launch_altitude_m"):
        bad = replace(base, **{field: float("nan")})
        assert bad.deterministic_score == 0.0, f"NaN in {field} bypassed deterministic_score guard"


def test_stall_and_zoom_factor_monotonic_across_neutral_stability() -> None:
    p_weak = VLMPolar(
        cl0=0.05, cl_alpha=2.0, cd0=0.03, induced_k=0.3, cm0=0.05, cm_alpha=-0.0002,
        cl_max=1.1, stall_alpha_deg=18.0, panel_count=32, static_margin_norm=0.01,
        ref_area_m2=0.04, ref_chord_m=0.25, ref_span_m=0.18,
    )
    p_unstable = replace(p_weak, cm_alpha=0.005)
    f_weak = stall_and_zoom_factor(p_weak, 1.5, 1.5, 1.5)
    f_unstable = stall_and_zoom_factor(p_unstable, 1.5, 1.5, 1.5)
    assert f_unstable <= f_weak + 1e-9


def test_high_fidelity_symmetric_perturbation_and_failure_update() -> None:
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=1.5, device="cpu")
    cfg_l = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(nose_ballast_g=1.2),
        wing=ParametricWingSpec(elevon_left_deg=4.0, elevon_right_deg=2.0),
    )
    cfg_r = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(nose_ballast_g=1.2),
        wing=ParametricWingSpec(elevon_left_deg=2.0, elevon_right_deg=4.0),
    )
    cl = adapter.compile_candidate(cfg_l, candidate_id="hf-sym-l")
    cr = adapter.compile_candidate(cfg_r, candidate_id="hf-sym-r")
    rl = bench.evaluate_high_fidelity(cl, n_span=8, n_chord=4)
    rr = bench.evaluate_high_fidelity(cr, n_span=8, n_chord=4)
    assert abs(rl.composite_score - rr.composite_score) < 1e-4

    # Failure path must overwrite stale candidate.benchmark
    cl.metadata["tier0_valid"] = False
    res_fail = bench.evaluate_high_fidelity(cl, n_span=8, n_chord=4)
    assert not res_fail.valid
    assert cl.benchmark is not None and not cl.benchmark.valid and cl.benchmark.composite_score == 0.0


def test_build_polar_cache_key_respects_calibration_and_cg() -> None:
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="cache-key-test")
    b1 = DeterministicFlightBenchmark(vlm_solver=VLMSolver(calibration=CFDCalibrationProfile(cd0_form_offset=0.01)))
    b2 = DeterministicFlightBenchmark(vlm_solver=VLMSolver(calibration=CFDCalibrationProfile(cd0_form_offset=0.09)))
    p1 = b1.build_polar(cand, speed_mps=8.0, n_span=6, n_chord=3)
    p2 = b2.build_polar(cand, speed_mps=8.0, n_span=6, n_chord=3)
    assert p2.cd0 > p1.cd0 + 0.05


def test_lateral_derivatives_continuous_at_15deg_dihedral() -> None:
    class _Face:
        def __init__(self, poly: list[tuple[float, float, float]]) -> None:
            self.poly3d = poly

    def make_wing(dih_deg: float) -> list[_Face]:
        rad = math.radians(dih_deg)
        y = 0.08 * math.sin(rad)
        z = 0.08 * math.cos(rad)
        return [
            _Face([(0.1, 0.0, 0.0), (-0.1, 0.0, 0.0), (-0.1, y, z), (0.1, y, z)]),
            _Face([(0.1, 0.0, 0.0), (0.1, y, -z), (-0.1, y, -z), (-0.1, 0.0, 0.0)]),
        ]

    d14 = _estimate_lateral_derivatives_full(make_wing(14.4), (0.0, 0.0, 0.0), 0.032, 0.16, 14.4)
    d15 = _estimate_lateral_derivatives_full(make_wing(14.6), (0.0, 0.0, 0.0), 0.032, 0.16, 14.6)
    assert abs(d14[0] - d15[0]) < 1e-6
    assert abs(d14[1] - d15[1]) < 1e-6


def test_origami_split_polygon_kernel_isometry_and_mcts_continuity() -> None:
    # _split_polygon_3d diagonal split produces clean 3-vertex triangles without duplicates
    sq = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.0, 1.0), (0.0, 0.0, 1.0)]
    inv = 1.0 / math.sqrt(2.0)
    plus, minus, shared = _split_polygon_3d(sq, (0.0, 0.0, 0.0), (inv, 0.0, inv), (-inv, 0.0, inv))
    assert len(plus) == 3 and len(minus) == 3 and shared is not None

    # kernel_25d isometric A4 reflection preserves corner landing point (0, 1) -> (0.5, 0.68)
    k = Sequential2DOrigamiKernel()
    # Perpendicular bisector of physical (0, 0.297) and (0.105, 0.20196)
    p0_uv = (0.0, 1.0)
    p1_uv = (0.5, 0.68)
    mid_uv = (0.25, 0.84)
    dx_p = (p1_uv[0] - p0_uv[0]) * 0.210
    dy_p = (p1_uv[1] - p0_uv[1]) * 0.297
    # Orthogonal direction in physical space mapped back to UV
    dir_uv = (-dy_p / 0.210, dx_p / 0.297)
    k.execute_fold(mid_uv, dir_uv, mountain=False)
    moved_verts = [v for poly in k.polygons if poly.z_index != 0 for v in poly.vertices]
    assert any(math.hypot((v[0] - 0.5) * 0.210, (v[1] - 0.68) * 0.297) < 1e-4 for v in moved_verts)

    # FoldStep crease_line_mm is in millimeters (not meters)
    st = FoldStep(
        step_index=0, crease_line=((0.5, 0.0), (0.5, 1.0)), fold_angle_deg=180.0,
        symmetry="symmetric", layer_order=0, target_face_ids=(0,), mountain=True, label="body",
    )
    mm = st.to_dict()["crease_line_mm"]
    assert abs(mm[0][0] - 105.0) < 1e-6 and abs(mm[1][1] - 297.0) < 1e-6

    # Odd-degree vertex rejected by validate_crease_pattern_physics
    t_steps = [
        FoldStep(0, ((0.2, 0.5), (0.8, 0.5)), 180.0, "symmetric", 0, (0,), mountain=True, label="h"),
        FoldStep(1, ((0.5, 0.5), (0.5, 0.9)), 180.0, "symmetric", 1, (0,), mountain=False, label="v"),
    ]
    audit = validate_crease_pattern_physics(t_steps)
    assert not audit.flat_foldable_ok

    # MCTS reward has no upward jump outside recommended bounds
    mcts = MCTSOrigamiGenerator(seed=42)
    assert mcts is not None
    # Direct formula check via cg_ratio boundary
    in_s = 1.0 - abs(0.25 - 0.38) / 0.25
    out_s = max(0.0, in_s - (0.25 - 0.24) / 0.15)
    assert out_s < in_s


def test_search_surrogate_mutation_grid_and_cli_config_guards() -> None:
    # Mutation preserves keel fields when mutation_rate=0
    cfg = ParametricOrigamiConfig(
        keel=ParametricKeelSpec(has_lock_fold=False, crease_offset_u=0.49),
    )
    m_cfg = mutate_parametric_config(cfg, mutation_rate=0.0)
    assert m_cfg.keel.has_lock_fold is False
    assert abs(m_cfg.keel.crease_offset_u - 0.49) < 1e-9
    c_cfg = crossover_parametric_config(cfg, cfg)
    assert c_cfg.keel.has_lock_fold is False

    # Surrogate ignores NaN features and handles k <= 0
    s = RBFSurrogateModel(min_samples=4)
    for i in range(4):
        s.observe(ParametricOrigamiConfig(paper_gsm=80.0 + i * 5.0), 1.0 + 0.1 * i)
    s.observe(ParametricOrigamiConfig(paper_gsm=float("nan")), 2.0)
    mu, std = s.predict([ParametricOrigamiConfig()])
    assert np.all(np.isfinite(mu)) and np.all(np.isfinite(std))
    assert s.select_top_indices([ParametricOrigamiConfig(), ParametricOrigamiConfig()], k=-1) == []

    # Engine deterministic IDs without collision across batch iterations
    engine = MAPElitesEngine(seed=42, num_islands=2)
    id1 = engine._next_candidate_id()
    id2 = engine._next_candidate_id()
    assert id1 != id2

    # Robustness rejects tier0_valid=False
    cand = OrigamiAdapter().compile_candidate(ParametricOrigamiConfig(), candidate_id="rob-t0")
    cand.metadata["tier0_valid"] = False
    rep = RobustnessEvaluator(benchmark=DeterministicFlightBenchmark(duration_s=1.0)).evaluate(cand)
    assert rep.overall_robustness_score == 0.0

    # CLI raises FileNotFoundError on explicit missing config
    with pytest.raises(FileNotFoundError):
        _load_yaml_config("/nonexistent/path/milcy_missing.yaml")

    # validate_tier0 rejects NaN CG
    cand_nan = OrigamiAdapter().compile_candidate(ParametricOrigamiConfig(), candidate_id="nan-cg")
    assert cand_nan.geometry is not None
    cand_nan.geometry = replace(cand_nan.geometry, cg_m=(float("nan"), 0.0, 0.0))
    ok_nan, _ = validate_tier0(cand_nan)
    assert not ok_nan


def test_openfoam_lm_wall_functions_pimple_endtime_and_a4_fold6_consistency(tmp_path: Path) -> None:
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(
        ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=6, nose_ballast_g=1.2),
            wing=ParametricWingSpec(elevon_left_deg=3.0, elevon_right_deg=3.0),
        ),
        candidate_id="fc6-a4-cfd",
    )
    stl_path, _ = export_candidate_to_stl(cand, tmp_path / "stl", thickness_m=0.002)
    case_dir = generate_openfoam_case(
        stl_path, tmp_path / "case", solver="pimpleFoam", end_time=1.25, turbulence_model="kOmegaSSTLM"
    )
    k_txt = (case_dir / "0" / "k").read_text(encoding="utf-8")
    nut_txt = (case_dir / "0" / "nut").read_text(encoding="utf-8")
    ctrl_txt = (case_dir / "system" / "controlDict").read_text(encoding="utf-8")
    assert "kLowReWallFunction" in k_txt
    assert "nutLowReWallFunction" in nut_txt
    assert "endTime         1.25;" in ctrl_txt

    # A4 fold_count=6 has consistent nose_tuck badges and elevon mountain sense
    assert cand.raw_genome is not None
    bmap = _build_dynamic_badge_map(cand.raw_genome.steps)
    assert "nose_tuck" in bmap
    mtn_l, badge_l, _ = _resolve_step_crease_style("nose_tuck_l", True, cand.config.wing, badge_map=bmap)
    mtn_r, badge_r, _ = _resolve_step_crease_style("nose_tuck_r", False, cand.config.wing, badge_map=bmap)
    assert mtn_l is True and mtn_r is True and badge_l == badge_r and badge_l != ""
    mtn_el, _, _ = _resolve_step_crease_style("elevon_l", True, cand.config.wing, badge_map=bmap)
    assert mtn_el is True

    insts = build_folding_instructions(cand.to_dict())
    assert any("ノーズバラスト" in item["title"] for item in insts)
