"""Regression tests for ISS-603 (REALIZABILITY):
- Local CG keel layers + launch keel buckling hard gate (Stage 2 / 2.5 / Stage 4)
- compute_aeroelastic_assessment geom=None fail-closed
- evaluate_grip Y-direction contiguous height (rejects 17 mm vertical air gap)
- has_lock_fold=True non-zero physical residual spring-back parity
"""
from __future__ import annotations

from types import SimpleNamespace

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.vlm import VLMPolar
from milcy.eval.robustness import RobustnessEvaluator
from milcy.interfaces import (
    AircraftCandidate,
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.domain import CreasePattern, FoldedFace, LayerAssignment
from milcy.origami.genome import evaluate_grip
from milcy.origami.layout import compute_origami_layout_params
from tools.run_paper_benchmarks import reference_hand_designs


def test_l2_real_1_keel_buckling_hard_rejects_collapsed_and_keeps_standard_valid() -> None:
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark()
    rob = RobustnessEvaluator(benchmark=bench)

    cfg_bad = ParametricOrigamiConfig(
        paper_gsm=70.0,
        grain_angle_deg=90.0,
        nose=ParametricNoseSpec(fold_count=3, nose_ballast_g=1.5),
        keel=ParametricKeelSpec(keel_depth_ratio=0.14),
        wing=ParametricWingSpec(wingspan_ratio=0.55),
    )
    c_bad = adapter.compile_candidate(cfg_bad, candidate_id="iss603-l2-real-1")
    assert c_bad.geometry is not None
    # Local CG keel layers must be strictly smaller than nose-tip max keel_layers
    assert int(c_bad.metadata.get("grip_cg_layers", 0)) < int(c_bad.geometry.keel_layers)

    polar_bad = bench.build_polar(c_bad, speed_mps=8.0)
    assess_bad = bench.compute_aeroelastic_assessment(c_bad, polar_bad, speed_mps=10.0)
    assert assess_bad.keel_buckling_safety_factor < 0.35
    assert assess_bad.buckled is True
    assert assess_bad.stiffness_factor == 0.0

    res_s2 = bench.evaluate_candidate(c_bad)
    assert res_s2.valid is False
    assert res_s2.composite_score == 0.0

    res_s4 = rob.evaluate(c_bad)
    assert res_s4.overall_robustness_score == 0.0
    assert res_s4.details.get("error") == "aeroelastic_buckling"

    # Standard 80 gsm & 100 gsm reference aircraft must NOT be over-rejected
    for name, cfg in [
        ("default_100", ParametricOrigamiConfig()),
        ("default_80", ParametricOrigamiConfig(paper_gsm=80.0)),
        *reference_hand_designs().items(),
    ]:
        cand = adapter.compile_candidate(cfg, candidate_id=f"iss603-{name}")
        res = bench.evaluate_candidate(cand)
        assert res.valid is True, f"Standard aircraft {name} over-rejected: {res.rejection_reason}"
        assert res.composite_score > 0.0


def test_compute_aeroelastic_assessment_geom_none_fail_closed() -> None:
    cand = AircraftCandidate(
        candidate_id="iss603-none-geom",
        config=ParametricOrigamiConfig(),
        step_count=13,
        geometry=None,
    )
    dummy_polar = VLMPolar(
        cl0=0.1,
        cl_alpha=3.0,
        cm0=0.0,
        cm_alpha=-0.2,
        cd0=0.02,
        induced_k=0.3,
        cl_max=1.0,
        stall_alpha_deg=15.0,
        panel_count=40,
        ref_area_m2=0.03,
        ref_chord_m=0.20,
        ref_span_m=0.16,
        static_margin_norm=0.3,
        valid=True,
    )
    assess = DeterministicFlightBenchmark.compute_aeroelastic_assessment(cand, dummy_polar, speed_mps=10.0)
    assert assess.buckled is True
    assert assess.stiffness_factor == 0.0
    assert assess.keel_buckling_safety_factor == 0.0


def test_evaluate_grip_rejects_17mm_vertical_air_gap() -> None:
    # Two 1.5mm tall double-layer bands separated by a 17mm vertical air gap:
    # top band y in [-0.0015, 0.0], bottom band y in [-0.0200, -0.0185], x in [-0.04, 0.04]
    def _band_face(fid: int, y_lo: float, y_hi: float, z_pos: float) -> FoldedFace:
        poly = [(-0.04, y_lo, z_pos), (0.04, y_lo, z_pos), (0.04, y_hi, z_pos), (-0.04, y_hi, z_pos)]
        return FoldedFace(
            fid=fid,
            poly3d=poly,
            normal=(0.0, 0.0, 1.0),
            front=True,
            level=0,
            group="body_l",
            role="body",
            parent=None,
            centroid3d=(0.0, 0.5 * (y_lo + y_hi), z_pos),
            area_m2=0.08 * (y_hi - y_lo),
        )

    wing_face = FoldedFace(
        fid=10,
        poly3d=[(-0.04, 0.0, 0.02), (0.04, 0.0, 0.02), (0.04, 0.0, 0.08), (-0.04, 0.0, 0.08)],
        normal=(0.0, 1.0, 0.0),
        front=True,
        level=1,
        group="wing_l",
        role="wing",
        parent=None,
        centroid3d=(0.0, 0.0, 0.05),
        area_m2=0.08 * 0.06,
    )
    faces_gap = [
        _band_face(1, -0.0015, 0.0, 0.0001),
        _band_face(2, -0.0015, 0.0, -0.0001),
        _band_face(3, -0.0200, -0.0185, 0.0001),
        _band_face(4, -0.0200, -0.0185, -0.0001),
        wing_face,
    ]
    geom_gap = SimpleNamespace(
        key="gap",
        label="gap",
        pattern=CreasePattern(key="gap", label="gap", faces=[], nodes=[], creases=[]),
        faces=faces_gap,
        layers=LayerAssignment(index={f.fid: 0 for f in faces_gap}, reference={f.fid: f.normal for f in faces_gap}, max_layers=1),
        mass_kg=0.006,
        cg=(0.0, -0.005, 0.0),
        wing_area_m2=0.01,
        span_m=0.16,
        length_m=0.20,
    )
    rep_gap = evaluate_grip(geom_gap, penetrations=[])  # type: ignore[arg-type]
    assert rep_gap.grip_height_m <= 0.00151, f"17mm air gap was bridged: grip_height={rep_gap.grip_height_m * 1000:.2f}mm"
    assert rep_gap.valid is False
    assert "grip-too-shallow" in rep_gap.reasons

    # Contiguous 15mm tall double-layer keel must pass
    faces_ok = [
        _band_face(1, -0.015, 0.0, 0.0001),
        _band_face(2, -0.015, 0.0, -0.0001),
        wing_face,
    ]
    geom_ok = SimpleNamespace(
        key="ok",
        label="ok",
        pattern=CreasePattern(key="ok", label="ok", faces=[], nodes=[], creases=[]),
        faces=faces_ok,
        layers=LayerAssignment(index={f.fid: 0 for f in faces_ok}, reference={f.fid: f.normal for f in faces_ok}, max_layers=1),
        mass_kg=0.006,
        cg=(0.0, -0.005, 0.0),
        wing_area_m2=0.01,
        span_m=0.16,
        length_m=0.20,
    )
    rep_ok = evaluate_grip(geom_ok, penetrations=[])  # type: ignore[arg-type]
    assert rep_ok.grip_height_m >= 0.0149
    assert rep_ok.valid is True
    assert rep_ok.grip_cg_layers == 2


def test_has_lock_fold_true_retains_nonzero_residual_spring_back() -> None:
    cfg_locked_fc4 = ParametricOrigamiConfig(
        paper_gsm=100.0,
        nose=ParametricNoseSpec(fold_count=4),
        keel=ParametricKeelSpec(keel_depth_ratio=0.08, has_lock_fold=True),
        wing=ParametricWingSpec(dihedral_deg=3.5),
    )
    cfg_unlocked_fc4 = ParametricOrigamiConfig(
        paper_gsm=100.0,
        nose=ParametricNoseSpec(fold_count=4),
        keel=ParametricKeelSpec(keel_depth_ratio=0.08, has_lock_fold=False),
        wing=ParametricWingSpec(dihedral_deg=3.5),
    )
    lay_l = compute_origami_layout_params(cfg_locked_fc4)
    lay_u = compute_origami_layout_params(cfg_unlocked_fc4)

    # Nominal keel_beta without spring-back is 0.08 * 40.0 = 3.20 deg (body_angle = 176.8 deg)
    assert lay_l.keel_beta > 3.20 + 0.4, "has_lock_fold=True must retain non-zero physical residual spring-back"
    assert lay_l.body_angle < 176.8 - 0.4
    # Still strictly tighter than unlocked keel
    assert lay_u.keel_beta > lay_l.keel_beta + 2.0
    assert lay_u.dihedral < lay_l.dihedral - 1.0
