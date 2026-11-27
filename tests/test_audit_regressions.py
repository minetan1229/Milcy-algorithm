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
