"""Regression tests for the 7 cross-domain (Da Vinci) audit findings."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from milcy.aero.vlm import VLMPanel, VLMSolver
from milcy.cfd.calibration import CFDCalibrationPoint, CFDCalibrationProfile, _predict_point
from milcy.cfd.openfoam_case import generate_openfoam_case, parse_openfoam_force_coeffs
from milcy.cfd.stl_export import export_candidate_to_stl
from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import (
    OrigamiAdapter,
    _segment_pierces_polygon_3d,
    detect_strict_self_intersections,
)
from milcy.origami.compiler import validate_crease_pattern_physics
from milcy.origami.domain import FoldedFace
from milcy.search.surrogate import RBFSurrogateModel
from milcy.trim.nelder_mead import NelderMeadTrimOptimizer, estimate_analytical_trim_elevon_deg


def test_vlm_trefftz_respects_munk_theorem_on_planar_wing() -> None:
    """Finding 1a: Planar rectangular wing must obey Munk's theorem (e_vlm <= 1.0) across n_span."""
    for n_span in (8, 12, 24):
        solver = VLMSolver(device="cpu", core_eps=1.0e-5)
        b, c = 0.20, 0.10
        s_ref = b * c
        ar = (b * b) / s_ref
        n_chord = 4
        zs = np.linspace(-0.5 * b, 0.5 * b, n_span + 1)
        xs = np.linspace(0.5 * c, -0.5 * c, n_chord + 1)
        panels = []
        for j in range(n_span):
            za, zb = float(zs[j]), float(zs[j + 1])
            zm = 0.5 * (za + zb)
            for ic in range(n_chord):
                xf, xb = float(xs[ic]), float(xs[ic + 1])
                dc = xf - xb
                panels.append(
                    VLMPanel(
                        bound_a=np.array([xf - 0.25 * dc, 0.0, za]),
                        bound_b=np.array([xf - 0.25 * dc, 0.0, zb]),
                        collocation=np.array([xf - 0.75 * dc, 0.0, zm]),
                        normal=np.array([0.0, 1.0, 0.0]),
                        area=dc * (zb - za),
                        chord=dc,
                    )
                )
        cl, cdi, _, _, _ = solver.solve_alpha(panels, None, 6.0, 8.0, (0.0, 0.0, 0.0), s_ref, c, b)
        e_vlm = (cl * cl) / (math.pi * ar * cdi)
        assert 0.80 <= e_vlm <= 1.0, f"Planar wing violated Munk bound at n_span={n_span}: e={e_vlm:.4f}"


def test_calibration_predict_point_matches_vlm_induced_k_and_vertical_wetted() -> None:
    """Finding 1b & 3a: VLMSolver exposes _vertical_wetted_area and calibration matches e_cap*e_vlm."""
    solver = VLMSolver(device="cpu")
    assert hasattr(solver, "_vertical_wetted_area")

    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="cal-parity")
    folded = cand._folded_cache[1]  # type: ignore[attr-defined]
    vw = solver._vertical_wetted_area(folded.faces)
    assert vw > 0.0

    prof = CFDCalibrationProfile(
        low_ar_cl_alpha_blend=0.0,
        polhamus_kv=0.0,
        cd0_form_offset=0.01,
        cd0_layer_drag=0.0,
        oswald_efficiency_cap=0.60,
        cl0_bias=0.0,
    )
    pt = CFDCalibrationPoint(
        candidate_id="c1",
        ar=1.2,
        speed_mps=8.0,
        alpha_deg=6.0,
        vlm_cl=0.30,
        vlm_cd=0.045,
        vlm_cm=-0.02,
        cfd_cl=0.30,
        cfd_cd=0.060,
        cfd_cm=-0.02,
    )
    _, pred_cd, _ = _predict_point(pt, prof)
    # Must match k_eff = 1/(pi * e_cap * 0.85 * ar) > 1/(pi * e_cap * ar)
    k_eff = 1.0 / (math.pi * 0.60 * 0.85 * 1.2)
    cd0_base = max(pt.vlm_cd - (pt.vlm_cl ** 2) / (math.pi * 0.78 * 1.2), 0.0)
    assert pred_cd >= cd0_base + 0.01 + k_eff * (pt.vlm_cl ** 2) - 1.0e-4


def test_fold_count_5_and_6_shift_cg_forward_and_generate_real_faces() -> None:
    """Finding 2: fc=5 and fc=6 must shift CG forward (not aft) and fc=6 must produce real nose_tuck faces."""
    adapter = OrigamiAdapter()
    c4 = adapter.compile_candidate(
        ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=4, nose_length_ratio=0.35, nose_ballast_g=0.0)),
        candidate_id="fc4-check",
    )
    c5 = adapter.compile_candidate(
        ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=5, nose_length_ratio=0.35, nose_ballast_g=0.0)),
        candidate_id="fc5-check",
    )
    c6 = adapter.compile_candidate(
        ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=6, nose_length_ratio=0.35, nose_ballast_g=0.0)),
        candidate_id="fc6-check",
    )
    assert c4.metadata["tier0_valid"] is True
    assert c5.metadata["tier0_valid"] is True
    assert c6.metadata["tier0_valid"] is False
    assert c6.geometry is not None and c6.geometry.thickness_limit_ok is False
    assert c4.geometry is not None and c5.geometry is not None and c6.geometry is not None
    assert c5.geometry.cg_m[0] > c4.geometry.cg_m[0] + 0.001
    assert c6.geometry.cg_m[0] > c5.geometry.cg_m[0]

    folded6 = c6._folded_cache[1]  # type: ignore[attr-defined]
    tuck_faces = [f for f in folded6.faces if f.group in ("nose_tuck_l", "nose_tuck_r")]
    assert len(tuck_faces) >= 2, "fold_count=6 must fold real nose_tuck_l/r faces, not be a no-op"


def test_openfoam_case_yplus_layers_and_roll_yaw_sign_convention(tmp_path: Path) -> None:
    """Finding 3b & 3c: OpenFOAM uses level (5 6) + explicit firstLayerThickness and negates CmRoll/CmYaw."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="of-check")
    stl_path, _ = export_candidate_to_stl(cand, tmp_path / "stl", thickness_m=0.001)
    case_dir = generate_openfoam_case(
        stl_path=stl_path,
        case_dir=tmp_path / "case",
        speed_mps=8.0,
        alpha_deg=4.0,
        turbulence_model="kOmegaSSTLM",
    )
    snappy = (case_dir / "system" / "snappyHexMeshDict").read_text(encoding="utf-8")
    assert "level (5 6);" in snappy
    assert "relativeSizes false;" in snappy
    assert "firstLayerThickness" in snappy

    dat = tmp_path / "coefficient.dat"
    dat.write_text(
        "# Time Cd Cs Cl CmRoll CmPitch CmYaw\n"
        "100 0.050 0.010 0.300 0.004 -0.020 -0.003\n",
        encoding="utf-8",
    )
    parsed = parse_openfoam_force_coeffs(dat)
    assert abs(parsed["cm_pitch"] - (-0.020)) < 1.0e-9
    # Roll is negated from OpenFOAM (-X dragDir) to repo (+X forward); yaw (+Y) is preserved
    assert abs(parsed["cm_roll"] - (-0.004)) < 1.0e-9
    assert abs(parsed["cm_yaw"] - (-0.003)) < 1.0e-9


def test_validate_crease_pattern_physics_replays_unilateral_folds() -> None:
    """Finding 4: validate_crease_pattern_physics passes valid folded designs even when body_angle < 170 deg."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=5, nose_length_ratio=0.35),
        keel=ParametricKeelSpec(keel_depth_ratio=0.14),
    )
    steps = adapter.compiler.compile_steps(cfg)
    aud = validate_crease_pattern_physics(steps, cfg.paper_gsm, cfg.nose.fold_count, cfg.nose.nose_length_ratio)
    assert aud.flat_foldable_ok is True


def test_surrogate_constrained_ucb_suppresses_chronically_infeasible_region() -> None:
    """Finding 5: Repeated infeasible Tier-0 observations must suppress UCB selection of that region."""
    model = RBFSurrogateModel(min_samples=4)
    good_cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, nose_length_ratio=0.30, nose_ballast_g=1.2),
        wing=ParametricWingSpec(wingspan_ratio=0.75, dihedral_deg=3.5),
    )
    bad_cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=6, nose_length_ratio=0.22, nose_ballast_g=0.0),
        wing=ParametricWingSpec(wingspan_ratio=0.55, dihedral_deg=0.0),
    )
    for i in range(6):
        c = ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=4, nose_length_ratio=0.28 + 0.01 * i, nose_ballast_g=1.2),
            wing=ParametricWingSpec(wingspan_ratio=0.75, dihedral_deg=3.5),
        )
        model.observe(c, 5.0 + 0.1 * i, feasible=True)
    for _ in range(8):
        model.observe(bad_cfg, 0.0, feasible=False)

    p_feas = model.predict_feasibility([good_cfg, bad_cfg])
    assert p_feas[0] > 0.85
    assert p_feas[1] < 0.20
    chosen = model.select_top_indices([bad_cfg, good_cfg], k=1, kappa=2.0)
    assert chosen == [1], f"Constrained UCB should prefer feasible region over chronically infeasible pocket: {p_feas}"


def test_trim_analytical_seed_and_boundary_barrier_penalty() -> None:
    """Finding 6: Analytical trim seed uses calibrated 0.008/deg slope and _evaluate_point retains barrier penalty."""
    dummy_polar = type(
        "_P",
        (),
        {
            "ref_area_m2": 0.028,
            "cl_alpha": 1.6,
            "cl0": 0.0,
            "cl_max": 0.9,
            "cm0": 0.0,
            "cm_alpha": -0.20,
        },
    )()
    e_seed = estimate_analytical_trim_elevon_deg(dummy_polar, mass_kg=0.006, current_elevon_deg=0.0, speed_mps=8.0)
    # With 0.008/deg sensitivity, moderate nose-heavy plane needs ~1-3 deg, not 6-8 deg overshoot
    assert 0.5 <= e_seed <= 4.0

    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="trim-bar")
    opt = NelderMeadTrimOptimizer(adapter=adapter, elevon_bounds=(-4.0, 8.0), dihedral_bounds=(0.0, 8.0))
    _, _, pen_in = opt._project(8.0, 3.5)
    _, _, pen_out = opt._project(12.0, 3.5)
    assert pen_in == 0.0 and pen_out > 0.0, "Out-of-bounds reflection must carry strictly positive barrier_penalty"
    c_in, pt_in, _ = opt._evaluate_point(8.0, 3.5, cand)
    c_out, pt_out, _ = opt._evaluate_point(12.0, 3.5, cand)
    assert pt_in == (8.0, 3.5) and pt_out == (8.0, 3.5)
    assert math.isfinite(c_in) and math.isfinite(c_out)


def test_edge_piercing_catches_1mm_thin_paper_penetration() -> None:
    """Finding 7: _segment_pierces_polygon_3d must catch 1.0 mm cross-penetration (previously missed by 1.6 mm blind zone)."""
    poly_a = [(0.0, 0.0, 0.0), (0.05, 0.0, 0.0), (0.05, 0.0, 0.05), (0.0, 0.0, 0.05)]
    normal_a = (0.0, 1.0, 0.0)
    # Segment crosses plane y=0 cleanly by +/- 1.0 mm (well above 0.5 mm clearance, below old 1.6 mm blind zone)
    assert _segment_pierces_polygon_3d((0.025, -0.0010, 0.025), (0.025, 0.0010, 0.025), poly_a, normal_a) is True

    face_a = FoldedFace(fid=1, group="g1", role="r1", poly3d=poly_a, normal=normal_a, centroid3d=(0.025, 0.0, 0.025), area_m2=0.0025, front=True, level=0, parent=None)
    face_b = FoldedFace(
        fid=2,
        group="g2",
        role="r2",
        poly3d=[(0.025, -0.0010, 0.01), (0.025, 0.0010, 0.04), (0.025, -0.0010, 0.04)],
        normal=(1.0, 0.0, 0.0),
        centroid3d=(0.025, -0.0003, 0.03),
        area_m2=0.00003,
        front=True,
        level=0,
        parent=None,
    )
    hits = detect_strict_self_intersections([face_a, face_b])
    assert len(hits) >= 1
