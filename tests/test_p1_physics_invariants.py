"""Regression tests for P1 physics invariants & anti-exploit guards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar, VLMSolver
from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.compiler import ParametricOrigamiCompiler


@dataclass
class _DummyFace:
    poly3d: List[Tuple[float, float, float]]


def test_no_double_re_cd0_scaling_in_6dof() -> None:
    """Polar evaluated at 6 m/s (ref_speed_mps=6.0) must not get a second (8/6)^0.35 drag penalty."""
    sim = LightweightFlight6DoF(device="cpu")
    base = dict(
        cl0=0.18,
        cl_alpha=3.2,
        cm0=0.03,
        cm_alpha=-0.35,
        cd0=0.055,
        induced_k=0.25,
        cl_max=1.1,
        stall_alpha_deg=16.0,
        panel_count=50,
        ref_area_m2=0.025,
        ref_chord_m=0.20,
        ref_span_m=0.18,
        static_margin_norm=0.35,
        valid=True,
    )
    polar_ref6 = VLMPolar(**base, ref_speed_mps=6.0)
    polar_ref8 = VLMPolar(**base, ref_speed_mps=8.0)

    res_ref6, res_ref8 = sim.simulate_batch(
        polars=[polar_ref6, polar_ref8],
        masses_kg=[0.006, 0.006],
        launch_speeds_mps=[6.0, 6.0],
        duration_s=2.0,
        dt=0.002,
    )
    assert res_ref6.distance_m > res_ref8.distance_m


def test_ballast_lateral_cg_tracks_crease_offset_u() -> None:
    """Ballast z-position must track ParametricKeelSpec.crease_offset_u (not missing keel_offset_u)."""
    adapter = OrigamiAdapter()
    cfg_pos = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(nose_ballast_g=1.2),
        keel=ParametricKeelSpec(crease_offset_u=0.52),
    )
    cfg_neg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(nose_ballast_g=1.2),
        keel=ParametricKeelSpec(crease_offset_u=0.48),
    )
    c_pos = adapter.compile_candidate(cfg_pos, candidate_id="ballast_pos")
    c_neg = adapter.compile_candidate(cfg_neg, candidate_id="ballast_neg")
    assert c_pos.geometry is not None and c_neg.geometry is not None
    assert c_pos.geometry.cg_m[2] != c_neg.geometry.cg_m[2]


def test_ballast_pays_form_drag_penalty() -> None:
    """Adding nose ballast must increase effective cd0 in benchmark evaluation."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(device="cpu", duration_s=1.0, perturbation_weight=0.0)
    c0 = adapter.compile_candidate(
        ParametricOrigamiConfig(nose=ParametricNoseSpec(nose_ballast_g=0.0)),
        candidate_id="b0",
    )
    c1 = adapter.compile_candidate(
        ParametricOrigamiConfig(nose=ParametricNoseSpec(nose_ballast_g=1.5)),
        candidate_id="b1",
    )
    bench.evaluate_batch([c0, c1])
    assert c1.metadata["vlm_polar"]["cd0_low"] > c0.metadata["vlm_polar"]["cd0_low"]
    assert c1.metadata["vlm_polar"]["cd0_mid"] > c0.metadata["vlm_polar"]["cd0_mid"]


def test_fold_count_6_produces_distinct_steps() -> None:
    """fold_count=6 must emit additional nose-tuck creases rather than duplicating fold_count=5."""
    compiler = ParametricOrigamiCompiler()
    steps5 = compiler.compile_steps(ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=5)))
    steps6 = compiler.compile_steps(ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=6)))
    assert len(steps6) > len(steps5)
    assert len(steps6) <= 24


def test_vertical_wetted_area_drag_not_capped_at_half_sref() -> None:
    """Oversized vertical surfaces beyond 0.5*S_ref must continue increasing skin-friction cd0."""
    solver = VLMSolver(device="cpu")
    wing_face = _DummyFace([
        (0.10, 0.0, -0.10),
        (0.10, 0.0, 0.10),
        (-0.10, 0.0, 0.10),
        (-0.10, 0.0, -0.10),
    ])  # S_ref = 0.04 m^2
    # Vertical fin 1: area = 0.20 * 0.12 = 0.024 m^2 (> 0.5 * 0.04 = 0.020 m^2)
    fin_med = _DummyFace([
        (0.10, 0.0, 0.0),
        (-0.10, 0.0, 0.0),
        (-0.10, -0.12, 0.0),
        (0.10, -0.12, 0.0),
    ])
    # Vertical fin 2: area = 0.20 * 0.30 = 0.060 m^2
    fin_big = _DummyFace([
        (0.10, 0.0, 0.0),
        (-0.10, 0.0, 0.0),
        (-0.10, -0.30, 0.0),
        (0.10, -0.30, 0.0),
    ])
    pol_med = solver.evaluate_mesh(
        [wing_face, fin_med], cg_m=(0.0, 0.0, 0.0), ref_area_m2=0.04, ref_chord_m=0.20, ref_span_m=0.20, speed_mps=6.0
    )
    pol_big = solver.evaluate_mesh(
        [wing_face, fin_big], cg_m=(0.0, 0.0, 0.0), ref_area_m2=0.04, ref_chord_m=0.20, ref_span_m=0.20, speed_mps=6.0
    )
    assert pol_med.ref_speed_mps == 6.0
    assert pol_big.cd0 > pol_med.cd0


def test_polhamus_vortex_lift_couples_into_pitch_moment() -> None:
    """High-alpha flight with polhamus_kv > 0 must exhibit pitch-up shift vs polhamus_kv = 0."""
    sim = LightweightFlight6DoF(device="cpu")
    base = dict(
        cl0=0.10,
        cl_alpha=2.6,
        cm0=0.02,
        cm_alpha=-0.30,
        cd0=0.05,
        induced_k=0.32,
        cl_max=1.35,
        stall_alpha_deg=22.0,
        panel_count=50,
        ref_area_m2=0.025,
        ref_chord_m=0.20,
        ref_span_m=0.16,
        static_margin_norm=0.35,
        ref_speed_mps=8.0,
        valid=True,
    )
    pol_zero = VLMPolar(**base, polhamus_kv=0.0)
    pol_vort = VLMPolar(**base, polhamus_kv=1.2)
    r_zero, r_vort = sim.simulate_batch(
        polars=[pol_zero, pol_vort],
        masses_kg=[0.006, 0.006],
        launch_speeds_mps=[8.0, 8.0],
        launch_pitches_deg=[16.0, 16.0],
        duration_s=1.5,
        dt=0.002,
    )
    assert not r_vort.diverged
    assert r_vort.max_altitude_m > r_zero.max_altitude_m
