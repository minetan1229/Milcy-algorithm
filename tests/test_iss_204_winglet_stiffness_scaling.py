"""Regression tests for ISS-204: continuous sin^2(winglet_angle) aeroelastic stiffness scaling."""

from __future__ import annotations

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter


def _eval_stiffness(has_winglet: bool, winglet_angle_deg: float) -> tuple[float, float, float]:
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    cand = adapter.compile_candidate(
        ParametricOrigamiConfig(
            nose=ParametricNoseSpec(
                fold_count=3,
                taper_ratio=0.62,
                nose_length_ratio=0.28,
                nose_ballast_g=0.0,
            ),
            wing=ParametricWingSpec(
                wingspan_ratio=0.76,
                dihedral_deg=6.5,
                elevon_left_deg=1.2,
                elevon_right_deg=1.2,
                has_winglet=has_winglet,
                winglet_angle_deg=winglet_angle_deg,
            ),
            paper_gsm=100.0,
        ),
        candidate_id=f"iss204-{has_winglet}-{winglet_angle_deg}",
    )
    polar = bench.build_polar(cand, speed_mps=8.0, n_span=10, n_chord=5)
    return bench.compute_aeroelastic_flex(cand, polar, speed_mps=10.0)


def test_zero_degree_winglet_matches_no_winglet_stiffness_continuously() -> None:
    """has_winglet=True at 0 deg must not grant a free +35% flange stiffness bonus."""
    _, _, stiff_no_wl = _eval_stiffness(has_winglet=False, winglet_angle_deg=0.0)
    _, _, stiff_wl_0 = _eval_stiffness(has_winglet=True, winglet_angle_deg=0.0)
    _, _, stiff_wl_15 = _eval_stiffness(has_winglet=True, winglet_angle_deg=15.0)
    _, _, stiff_wl_45 = _eval_stiffness(has_winglet=True, winglet_angle_deg=45.0)
    _, _, stiff_wl_90 = _eval_stiffness(has_winglet=True, winglet_angle_deg=90.0)

    # Continuous match at 0 deg (before fix, stiff_wl_0 jumped by +0.166)
    assert abs(stiff_wl_0 - stiff_no_wl) < 0.02
    # Monotonic increase with winglet angle up to full flange benefit at 90 deg
    assert stiff_wl_0 < stiff_wl_15 < stiff_wl_45 < stiff_wl_90
    assert stiff_wl_90 > 0.60
    assert stiff_wl_90 > stiff_wl_0 + 0.15
