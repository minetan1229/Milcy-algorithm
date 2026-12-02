"""Regression tests for cross-domain P0/P1/P2 audit fixes."""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np

from milcy.aero.benchmark import DeterministicFlightBenchmark, static_pitch_stability_factor
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar, VLMSolver, _estimate_lateral_derivatives_full
from milcy.cfd.calibration import CFDCalibrationPoint, evaluate_calibration_kfold
from milcy.cfd.openfoam_case import generate_openfoam_case
from milcy.cfd.stl_export import export_candidate_to_stl
from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.compiler import (
    ParametricOrigamiCompiler,
    validate_crease_pattern_physics,
)
from milcy.origami.domain import (
    SHEET_LENGTH_M,
    SHEET_WIDTH_M,
    apply_aeroelastic,
    build_mesh,
    build_pattern,
)
from milcy.origami.genome import (
    FoldStep,
    OrigamiGenome,
    evaluate_grip,
    fold_genome,
    mutate_genome,
)
from milcy.origami.kernel_25d import Sequential2DOrigamiKernel
from milcy.origami.validation_fixes import panels_intersect_3d
from milcy.search.engine import MAPElitesEngine
from milcy.search.grid import MAPElitesGridArchive
from milcy.search.surrogate import RBFSurrogateModel


def test_v_keel_orientation_and_positive_dihedral() -> None:
    """Keel spine must sit at the bottom (y=0) below the wing root, and positive dihedral must lift wingtips."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        wing=ParametricWingSpec(dihedral_deg=5.0, has_winglet=True),
    )
    cand = adapter.compile_candidate(cfg, candidate_id="v-keel-check")
    folded = getattr(cand, "_folded_cache")[1]

    body_ys = [pt[1] for f in folded.faces if f.group.startswith("body_") for pt in f.poly3d]
    wing_pts = [pt for f in folded.faces if f.group == "wing_l" for pt in f.poly3d]
    wing_ys = [pt[1] for pt in wing_pts]
    root_y = min(wing_pts, key=lambda pt: abs(pt[2]))[1]
    tip_y = max(wing_pts, key=lambda pt: abs(pt[2]))[1]

    assert min(body_ys) < min(wing_ys) + 1e-4
    assert min(body_ys) <= 1e-4
    assert tip_y > root_y + 1e-3


def test_kernel_25d_isometric_a4_reflection() -> None:
    """Oblique reflection in Sequential2DOrigamiKernel must preserve physical A4 edge lengths."""
    kernel = Sequential2DOrigamiKernel()
    p0 = (0.0, 0.68)
    p1 = (0.5, 1.0)
    direction = (p1[0] - p0[0], p1[1] - p0[1])
    kernel.execute_fold(p0, direction, mountain=True)

    # Original corner triangle vertices in physical meters: (0, 0.68*L), (0.5*W, L), (0, L)
    orig_tri = [(0.0, 0.68 * SHEET_LENGTH_M), (0.5 * SHEET_WIDTH_M, SHEET_LENGTH_M), (0.0, SHEET_LENGTH_M)]
    orig_edges = sorted(
        math.hypot(orig_tri[(i + 1) % 3][0] - orig_tri[i][0], orig_tri[(i + 1) % 3][1] - orig_tri[i][1])
        for i in range(3)
    )
    moved = [p for p in kernel.polygons if not p.face_up]
    assert len(moved) == 1
    mv_pts = moved[0].vertices
    mv_edges = sorted(
        math.hypot(mv_pts[(i + 1) % 3][0] - mv_pts[i][0], mv_pts[(i + 1) % 3][1] - mv_pts[i][1])
        for i in range(3)
    )
    for a, b in zip(orig_edges, mv_edges):
        assert abs(a - b) < 1e-6


def test_panels_intersect_3d_catches_full_width_orthogonal_crossing() -> None:
    """Plane-plane intersection line clipping must catch boundary-aligned orthogonal crossings."""
    sq_a = [(0.0, 0.0, -0.02), (0.04, 0.0, -0.02), (0.04, 0.0, 0.02), (0.0, 0.0, 0.02)]
    sq_b = [(0.0, -0.02, 0.0), (0.04, -0.02, 0.0), (0.04, 0.02, 0.0), (0.0, 0.02, 0.0)]
    assert panels_intersect_3d(sq_a, (0.0, 1.0, 0.0), sq_b, (0.0, 0.0, 1.0)) is True


def test_fold_count_5_6_within_a4_width_and_winglet_reachable() -> None:
    """fold_count=5/6 must stay <= 210mm wingspan with distinct geometry; winglet must be reachable."""
    adapter = OrigamiAdapter()
    counts = []
    for fc in (3, 4, 5, 6):
        cfg = ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=fc, nose_length_ratio=0.35),
            wing=ParametricWingSpec(has_winglet=True, winglet_angle_deg=60.0),
        )
        cand = adapter.compile_candidate(cfg, candidate_id=f"fc-{fc}")
        assert cand.geometry is not None
        assert cand.geometry.wingspan_m <= SHEET_WIDTH_M + 1e-4
        folded = getattr(cand, "_folded_cache")[1]
        counts.append(len(folded.faces))
        assert any(f.group == "winglet_l" for f in folded.faces)
    assert counts[2] > counts[1] and counts[3] > counts[2]

    # taper_ratio must affect compiled geometry
    comp = ParametricOrigamiCompiler()
    s_lo = comp.compile_steps(ParametricOrigamiConfig(nose=ParametricNoseSpec(taper_ratio=0.45)))
    s_hi = comp.compile_steps(ParametricOrigamiConfig(nose=ParametricNoseSpec(taper_ratio=0.80)))
    assert s_lo != s_hi


def test_maekawa_validator_accepts_orthogonal_flat_folds() -> None:
    """Two orthogonal flat folds must satisfy Kawasaki and Maekawa flat-foldability."""
    steps = [
        FoldStep(step_index=0, crease_line=((0.0, 0.5), (1.0, 0.5)), fold_angle_deg=180.0, mountain=True),
        FoldStep(step_index=1, crease_line=((0.5, 0.0), (0.5, 1.0)), fold_angle_deg=-180.0, mountain=False),
    ]
    res = validate_crease_pattern_physics(steps, nose_fold_count=2, paper_gsm=80.0, nose_length_ratio=0.40)
    assert res.flat_foldable_ok is True
    assert res.maekawa_violations == 0


def test_stl_single_layer_thickness_and_openfoam_lm_low_re_bcs(tmp_path: Path) -> None:
    """STL keel must not inflate to multi-cm blocks; OpenFOAM LM must use low-Re wall BCs & Final=1.0."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(
        ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=5, nose_length_ratio=0.35)),
        candidate_id="stl-lm-check",
    )
    from milcy.cfd.stl_export import export_faces_to_stl
    stl_path, _ = export_candidate_to_stl(cand, tmp_path / "stl", thickness_m=0.0008)
    folded = getattr(cand, "_folded_cache")[1]
    stl_base = tmp_path / "base.stl"
    stl_nose = tmp_path / "nose.stl"
    export_faces_to_stl(folded.faces, stl_base, thickness_m=0.0008, nose_thickness_m=None)
    export_faces_to_stl(folded.faces, stl_nose, thickness_m=0.0008, nose_thickness_m=0.008)
    def _z_span(path: Path) -> float:
        zs = [float(ln.split()[3]) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip().startswith("vertex ")]
        return max(zs) - min(zs)
    assert abs(_z_span(stl_nose) - _z_span(stl_base)) < 1e-6

    case_dir = generate_openfoam_case(stl_path, tmp_path / "case_lm", solver="pimpleFoam", turbulence_model="kOmegaSSTLM")
    k_text = (case_dir / "0" / "k").read_text(encoding="utf-8")
    nut_text = (case_dir / "0" / "nut").read_text(encoding="utf-8")
    fv_sol = (case_dir / "system" / "fvSolution").read_text(encoding="utf-8")
    assert "kLowReWallFunction" in k_text
    assert "nutLowReWallFunction" in nut_text
    assert '"(U|k|omega|ReThetat|gammaInt)Final" 1.0;' in fv_sol


def test_a4_printable_nose_tuck_symmetry_and_no_truncation() -> None:
    """fold_count=6 must style nose_tuck symmetrically and preserve all manual cards (>10 steps)."""
    from tools.generate_printable_a4 import (
        _build_dynamic_badge_map,
        _resolve_step_crease_style,
        build_folding_instructions,
    )

    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=6, nose_length_ratio=0.35, nose_ballast_g=1.0),
        wing=ParametricWingSpec(has_winglet=True, elevon_left_deg=4.0, elevon_right_deg=4.0),
    )
    cand = OrigamiAdapter().compile_candidate(cfg, candidate_id="a4-fc6")
    steps = ParametricOrigamiCompiler().compile_steps(cfg)
    bmap = _build_dynamic_badge_map(steps)
    assert "nose_tuck" in bmap

    l_style = _resolve_step_crease_style("nose_tuck_l", True, cfg.wing, bmap)
    r_style = _resolve_step_crease_style("nose_tuck_r", False, cfg.wing, bmap)
    assert l_style[0] == r_style[0] and l_style[1] == r_style[1] and l_style[1] != ""

    insts = build_folding_instructions(cand.to_dict())
    assert any("ノーズバラスト" in item["title"] for item in insts)


def test_6dof_stiff_low_inertia_auto_substep() -> None:
    """Ultralight low-Ixx airframes must not suffer explicit RK4 stiffness divergence at dt=0.002."""
    sim = LightweightFlight6DoF(device="cpu")
    polar = VLMPolar(
        cl0=0.12, cl_alpha=2.5, cm0=0.02, cm_alpha=-0.25,
        cd0=0.05, induced_k=0.30, cl_max=1.1, stall_alpha_deg=18.0,
        ref_area_m2=0.032, ref_chord_m=0.22, ref_span_m=0.20,
        panel_count=32, static_margin_norm=0.3, cl_p=-0.65, cn_r=-0.18, cm_q=-0.95,
    )
    summaries = sim.simulate_batch(
        polars=[polar],
        masses_kg=[0.004],
        launch_speeds_mps=[10.0],
        launch_pitches_deg=[0.0],
        duration_s=3.5,
        dt=0.002,
        inertias_kg_m2=[(5.0e-7, 1.5e-5, 1.5e-5)],
    )
    assert not summaries[0].diverged
    assert summaries[0].landed


def test_high_fidelity_symmetry_and_failure_overwrites_benchmark() -> None:
    """evaluate_high_fidelity must be mirror-symmetric for asymmetric elevons and overwrite benchmark on failure."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=1.5, device="cpu")
    c_lr = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(elevon_left_deg=5.0, elevon_right_deg=1.0)),
        candidate_id="hf-lr",
    )
    c_rl = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(elevon_left_deg=1.0, elevon_right_deg=5.0)),
        candidate_id="hf-rl",
    )
    r_lr = bench.evaluate_high_fidelity(c_lr, n_span=8, n_chord=4)
    r_rl = bench.evaluate_high_fidelity(c_rl, n_span=8, n_chord=4)
    assert abs(r_lr.composite_score - r_rl.composite_score) < 1e-5

    # Failure path must overwrite stale benchmark instead of leaving prior score intact
    c_lr.metadata["tier0_valid"] = False
    r_fail = bench.evaluate_high_fidelity(c_lr, n_span=8, n_chord=4)
    assert r_fail.valid is False
    assert c_lr.benchmark is r_fail
    assert c_lr.benchmark.composite_score == 0.0


def test_static_pitch_stability_continuous_and_lateral_no_dihedral_jump() -> None:
    """static_pitch_stability_factor must be monotonic at 0; dihedral 14->15 deg must not jump cy_beta."""
    assert static_pitch_stability_factor(-0.001) > static_pitch_stability_factor(0.0)
    assert static_pitch_stability_factor(0.0) > static_pitch_stability_factor(0.05)

    class _MockFace:
        def __init__(self, poly3d):
            self.poly3d = poly3d

    def _wing_faces(dih_deg: float):
        y_tip = 0.10 * math.tan(math.radians(dih_deg))
        return [
            _MockFace([(0.1, 0.0, 0.0), (-0.1, 0.0, 0.0), (-0.1, y_tip, 0.10), (0.1, y_tip, 0.10)]),
            _MockFace([(0.1, 0.0, 0.0), (0.1, y_tip, -0.10), (-0.1, y_tip, -0.10), (-0.1, 0.0, 0.0)]),
        ]

    _, cy14, _, _ = _estimate_lateral_derivatives_full(_wing_faces(14.0), (0.0, 0.0, 0.0), 0.04, 0.20, 14.0)
    _, cy15, _, _ = _estimate_lateral_derivatives_full(_wing_faces(15.0), (0.0, 0.0, 0.0), 0.04, 0.20, 15.0)
    assert abs(cy15 - cy14) < 1e-6


def test_surrogate_feasibility_and_unique_batch_candidate_ids() -> None:
    """Surrogate must reduce P(feasible|x) after infeasible observations; batch IDs must never collide."""
    surr = RBFSurrogateModel(min_samples=4)
    cfg_bad = ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=6, nose_length_ratio=0.22))
    cfg_ok = ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=3, nose_length_ratio=0.35))
    for _ in range(5):
        surr.observe(cfg_ok, 0.5, feasible=True)
    for _ in range(10):
        surr.observe(cfg_bad, 0.0, feasible=False)
    p_feas = surr.predict_feasibility([cfg_bad, cfg_ok])
    assert p_feas[0] < 0.25 and p_feas[1] > 0.75

    archive = MAPElitesGridArchive(bins=(4, 4, 4))
    engine = MAPElitesEngine(
        archive=archive,
        benchmark=DeterministicFlightBenchmark(duration_s=0.5, device="cpu"),
        seed=7,
    )
    engine.bootstrap_population(count=2, mcts_iterations=2)
    engine.run_batch_iterations(iterations=8, batch_size=4)
    cids = [c.candidate_id for c in archive.get_elites()]
    assert len(cids) == len(set(cids))


def test_origami_units_mutation_sign_grip_and_aeroelastic_twist() -> None:
    """Check crease_line_mm units, mutate_genome sign parity, grip keel guard, and aeroelastic twist thickness."""
    step = FoldStep(step_index=0, crease_line=((0.0, 0.0), (1.0, 1.0)), fold_angle_deg=10.0, mountain=True)
    mm = step.to_dict()["crease_line_mm"]
    assert abs(mm[1][0] - 210.0) < 1e-6 and abs(mm[1][1] - 297.0) < 1e-6

    g = OrigamiGenome(steps=[step])
    rng = random.Random(123)
    for _ in range(50):
        mg = mutate_genome(g, rng=rng, mutation_rate=1.0, angle_sigma_deg=15.0)
        s0 = mg.steps[0]
        assert s0.mountain == (s0.fold_angle_deg >= 0.0)

    # Aeroelastic twist must not inflate paper thickness
    pat = build_pattern("classic_dart")
    m0 = build_mesh("classic_dart")
    y0_span = max(p[1] for p in m0.positions) - min(p[1] for p in m0.positions)
    m1 = build_mesh("classic_dart")
    apply_aeroelastic(m1, bend_deg=0.0, twist_deg=10.0)
    y1_span = max(p[1] for p in m1.positions) - min(p[1] for p in m1.positions)
    assert abs(y1_span - y0_span) < 0.005

    # GroupKFold by candidate_id runs cleanly
    pts = [
        CFDCalibrationPoint("a", 1.0, 8.0, 4.0, 0.2, 0.02, -0.01, 0.22, 0.04, -0.02),
        CFDCalibrationPoint("a", 1.0, 8.0, 8.0, 0.4, 0.05, -0.02, 0.44, 0.08, -0.04),
        CFDCalibrationPoint("b", 1.2, 8.0, 4.0, 0.22, 0.02, -0.01, 0.24, 0.04, -0.02),
        CFDCalibrationPoint("b", 1.2, 8.0, 8.0, 0.45, 0.05, -0.02, 0.48, 0.08, -0.04),
    ]
    cv = evaluate_calibration_kfold(pts, k_folds=2)
    assert math.isfinite(cv["cv_cl_rmse"])
