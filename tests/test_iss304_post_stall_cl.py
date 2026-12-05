"""Regression tests for ISS-304: post-stall flat-plate CL must not surge above cl_max."""

from __future__ import annotations

import math
import numpy as np

from milcy.aero.aero_model import evaluate_attached_aero
from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.interfaces import ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter


def test_iss304_post_stall_cl_never_exceeds_cl_max() -> None:
    """For low-AR darts, post-stall blended CL must stay <= cl_max across 0..60 deg."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark()
    for name, cfg in [
        (
            "dart_AR0.8",
            ParametricOrigamiConfig(
                wing=ParametricWingSpec(wingspan_ratio=0.50, has_winglet=True, winglet_angle_deg=80.0)
            ),
        ),
        ("default_AR1.0", ParametricOrigamiConfig()),
    ]:
        cand = adapter.compile_candidate(cfg, candidate_id=name, include_macro=False)
        pol = bench.build_polar(cand, speed_mps=8.0)
        a_stall = math.radians(pol.stall_alpha_deg)
        inv_st = 1.0 / max(math.radians(45.0) - a_stall, 1e-6)
        x_ac = pol.cm_alpha / max(pol.cl_alpha, 0.2)
        cl_plate_scale = min(1.0, max(pol.cl_max, 0.0) * (0.85 / 0.769800358919501))

        for adeg in range(0, 61):
            a = math.radians(adeg)
            ts = max(0.0, min(1.0, (abs(a) - a_stall) * inv_st))
            ws = ts * ts * (3.0 - 2.0 * ts)
            sa, ca = math.sin(a), math.cos(a)
            cl_a, _, _, _ = evaluate_attached_aero(
                a,
                pol.cl0 + pol.cl_alpha * a,
                pol.cm0 + pol.cm_alpha * a,
                pol.cd0,
                pol.induced_k,
                pol.polhamus_kv,
                x_ac,
                pol.polhamus_cm_coeff,
                pol.cl_max,
                np,
                sa,
                ca,
            )
            cl = (1.0 - ws) * float(cl_a) + ws * (cl_plate_scale * 2.0 * sa * ca * abs(ca))
            assert cl <= pol.cl_max + 1e-9, f"{name} at alpha={adeg}deg: cl={cl:.4f} > cl_max={pol.cl_max:.4f}"


def test_iss304_scalar_and_vectorized_paths_match_at_high_alpha() -> None:
    """CPU scalar (B=1) and vectorized (B=65) paths must match under deep post-stall launch."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="stall-parity", include_macro=False)
    assert cand.geometry is not None
    pol = bench.build_polar(cand, speed_mps=8.0)
    sim = LightweightFlight6DoF(device="cpu")
    s1 = sim.simulate_batch(
        [pol],
        [cand.geometry.mass_kg],
        [8.0],
        launch_pitches_deg=[35.0],
        duration_s=2.0,
        dt=0.01,
    )[0]
    s65 = sim.simulate_batch(
        [pol] * 65,
        [cand.geometry.mass_kg] * 65,
        [8.0] * 65,
        launch_pitches_deg=[35.0] * 65,
        duration_s=2.0,
        dt=0.01,
    )[0]
    assert math.isclose(s1.distance_m, s65.distance_m, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(s1.flight_time_s, s65.flight_time_s, rel_tol=1e-6, abs_tol=1e-6)
