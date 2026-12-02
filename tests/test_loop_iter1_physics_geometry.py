"""Regression tests for Loop Iteration 1: P0 origami geometry & aero-physics fixes."""

from __future__ import annotations

import math

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar, VLMSolver, estimate_lateral_derivatives_from_faces
from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.domain import SHEET_LENGTH_M


class _SimpleFace:
    def __init__(self, poly3d: list[tuple[float, float, float]]) -> None:
        self.poly3d = poly3d


def test_collar_crease_within_a4_and_pure_paper_pitch_stable() -> None:
    """Folded A4 geometry must not protrude past +148.5mm and pure paper must be pitch-stable."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, nose_length_ratio=0.28, nose_ballast_g=0.0),
        wing=ParametricWingSpec(elevon_left_deg=2.0, elevon_right_deg=2.0),
    )
    cand = adapter.compile_candidate(cfg, candidate_id="iter1-pure-paper")
    assert cand.metadata["tier0_valid"] is True
    assert cand.geometry is not None
    assert cand.geometry.nose_tip_x_m <= 0.5 * SHEET_LENGTH_M + 1.0e-3
    assert cand.geometry.chord_m <= SHEET_LENGTH_M + 0.02
    assert cand.geometry.keel_height_m < 0.06
    polar = bench.build_polar(cand, speed_mps=8.0, n_span=12, n_chord=6)
    assert polar.valid is True
    assert polar.cm_alpha < 0.0
    # Geometry-scaled damping must not stay stuck at hardcoded -0.95 / -0.50
    assert abs(polar.cm_q) < 0.90
    assert abs(polar.cl_p) < 0.48


def test_ballast_placed_inside_physical_a4_nose() -> None:
    """Nose ballast must shift CG forward while remaining strictly inside the A4 nose envelope."""
    adapter = OrigamiAdapter()
    c0 = adapter.compile_candidate(
        ParametricOrigamiConfig(nose=ParametricNoseSpec(nose_ballast_g=0.0)),
        candidate_id="iter1-b0",
    )
    c1 = adapter.compile_candidate(
        ParametricOrigamiConfig(nose=ParametricNoseSpec(nose_ballast_g=1.2)),
        candidate_id="iter1-b12",
    )
    assert c0.geometry is not None and c1.geometry is not None
    assert c1.geometry.cg_m[0] > c0.geometry.cg_m[0]
    assert c1.geometry.cg_m[0] <= 0.5 * SHEET_LENGTH_M
    # V-keel rises upward (+Y) from bottom spine y=0; CG stays inside the physical folded Y envelope
    assert 0.0 <= c1.geometry.cg_m[1] <= c1.geometry.keel_height_m + 0.02


def test_vlm_keel_skin_drag_and_no_flat_wing_roll_bias() -> None:
    """Adding a vertical keel must increase cd0, and flat wing + low keel must not be roll-stable."""
    wing = [
        _SimpleFace([(0.10, 0.0, -0.10), (-0.10, 0.0, -0.10), (-0.10, 0.0, 0.10), (0.10, 0.0, 0.10)]),
    ]
    keel = [
        _SimpleFace([(0.10, 0.0, 0.0), (-0.10, 0.0, 0.0), (-0.10, -0.04, 0.0), (0.10, -0.04, 0.0)]),
    ]
    vlm = VLMSolver(device="cpu")
    p_wing = vlm.evaluate_mesh(wing, (0.0, 0.0, 0.0), 0.04, 0.20, 0.20, dihedral_deg=0.0)
    p_keel = vlm.evaluate_mesh(wing + keel, (0.0, 0.0, 0.0), 0.04, 0.20, 0.20, dihedral_deg=0.0)
    assert p_keel.cd0 > p_wing.cd0

    cn_b, _, cl_b = estimate_lateral_derivatives_from_faces(
        wing + keel, cg_m=(0.0, 0.0, 0.0), ref_area_m2=0.04, ref_span_m=0.20, dihedral_deg=0.0
    )
    # Low keel below CG on a flat wing is roll-destabilizing (cl_beta >= 0)
    assert cl_b >= 0.0
    assert math.isfinite(cn_b)


def test_steep_nose_dive_marked_crashed() -> None:
    """A steep nose-down lawn-dart impact (>45 deg pitch) must be flagged as crashed."""
    sim = LightweightFlight6DoF(device="cpu")
    polar = VLMPolar(
        cl0=-0.2,
        cl_alpha=1.5,
        cm0=-0.12,
        cm_alpha=-0.25,
        cd0=0.03,
        induced_k=0.35,
        cl_max=1.1,
        stall_alpha_deg=18.0,
        panel_count=32,
        ref_area_m2=0.025,
        ref_chord_m=0.25,
        ref_span_m=0.16,
        static_margin_norm=0.5,
        valid=True,
    )
    res = sim.simulate(polar, mass_kg=0.008, launch_speed_mps=9.0, launch_pitch_deg=-55.0, duration_s=3.0)
    assert res.crashed is True


def test_uncut_a4_corner_and_collar_hit_top_edge() -> None:
    """Corner and collar creases must hit the A4 top edge (v=1.0) so an uncut sheet never tears at the nose."""
    adapter = OrigamiAdapter()
    for nr in (0.22, 0.30, 0.40, 0.55):
        cfg = ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=3, nose_length_ratio=nr))
        cand = adapter.compile_candidate(cfg, candidate_id=f"uncut-{nr:.2f}")
        assert cand.raw_genome is not None
        for step in cand.raw_genome.steps:
            if step.label in ("corner_l", "collar_l"):
                v_top = max(step.crease_line[0][1], step.crease_line[1][1])
                assert v_top >= 0.999, f"{step.label} for nr={nr} meets centerline below top edge (v={v_top:.4f})"


def test_stall_and_zoom_gate_penalizes_zoom_climb() -> None:
    """Zoom-climbing >2m above a level 1.5m throw must be strongly penalized to prevent pitch-up stall."""
    from milcy.aero.benchmark import stall_and_zoom_factor

    polar_ok = VLMPolar(
        cl0=0.0, cl_alpha=1.5, cm0=0.015, cm_alpha=-0.15, cd0=0.025, induced_k=0.35,
        cl_max=1.1, stall_alpha_deg=18.0, panel_count=32, ref_area_m2=0.025,
        ref_chord_m=0.28, ref_span_m=0.17, static_margin_norm=0.3, valid=True,
    )
    f_clean = stall_and_zoom_factor(polar_ok, low_max_alt_m=1.55, mid_max_alt_m=1.70, launch_alt_m=1.5)
    f_zoom = stall_and_zoom_factor(polar_ok, low_max_alt_m=1.85, mid_max_alt_m=3.83, launch_alt_m=1.5)
    assert f_clean > 0.95
    assert f_zoom < 0.25
