"""Regression tests for ISS-202 & ISS-505: free-tip winglet boundary continuity without boolean full-span jumps."""

from __future__ import annotations

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.interfaces import ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.layout import compute_origami_layout_params


def test_low_angle_winglet_eliminates_boolean_stiffness_jump() -> None:
    """Enabling a winglet at the free tip (M(L)=0) must not grant a discontinuous full-span stiffness jump."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(device="cpu")

    def _eval(has_wl: bool, ang: float) -> tuple[float, float, float]:
        cfg = ParametricOrigamiConfig(
            wing=ParametricWingSpec(
                has_winglet=has_wl,
                winglet_angle_deg=ang,
                elevon_left_deg=2.0,
                elevon_right_deg=2.0,
            )
        )
        cand = adapter.compile_candidate(cfg, candidate_id=f"iss202-{has_wl}-{ang}")
        polar = bench.build_polar(cand, speed_mps=8.0)
        return bench.compute_aeroelastic_flex(cand, polar, speed_mps=10.0)

    tip_none, _, stiff_none = _eval(False, 0.0)
    tip_0, _, stiff_0 = _eval(True, 0.0)
    tip_15, _, stiff_15 = _eval(True, 15.0)
    tip_45, _, stiff_45 = _eval(True, 45.0)
    tip_90, _, stiff_90 = _eval(True, 90.0)

    # Free-tip winglet must not create an unphysical discontinuous jump in stiffness or tip ratio
    assert abs(stiff_0 - stiff_none) / max(stiff_none, 1e-6) < 0.05, (
        f"Low-angle winglet causes discontinuous jump: stiff_none={stiff_none:.4f}, stiff_0={stiff_0:.4f}"
    )
    assert abs(stiff_15 - stiff_none) / max(stiff_none, 1e-6) < 0.08, (
        f"15-deg winglet over-stiffens: stiff_none={stiff_none:.4f}, stiff_15={stiff_15:.4f}"
    )
    # Without bogus full-span +35% winglet multiplier, all winglet angles remain physically consistent
    for tip_v, stiff_v in ((tip_0, stiff_0), (tip_15, stiff_15), (tip_45, stiff_45), (tip_90, stiff_90)):
        assert 0.0 < tip_v < 0.45
        assert 0.5 < stiff_v <= 1.0


def test_winglet_stiffening_follows_clamped_layout_angle_ssot() -> None:
    """0 deg and 5 deg both clamp to layout.winglet_angle=10 deg and must produce identical flex."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(device="cpu")

    cfg0 = ParametricOrigamiConfig(wing=ParametricWingSpec(has_winglet=True, winglet_angle_deg=0.0))
    cfg5 = ParametricOrigamiConfig(wing=ParametricWingSpec(has_winglet=True, winglet_angle_deg=5.0))
    assert compute_origami_layout_params(cfg0).winglet_angle == compute_origami_layout_params(cfg5).winglet_angle == 10.0

    c0 = adapter.compile_candidate(cfg0, candidate_id="iss202-ssot-0")
    c5 = adapter.compile_candidate(cfg5, candidate_id="iss202-ssot-5")
    p0 = bench.build_polar(c0, speed_mps=8.0)
    p5 = bench.build_polar(c5, speed_mps=8.0)
    f0 = bench.compute_aeroelastic_flex(c0, p0, speed_mps=10.0)
    f5 = bench.compute_aeroelastic_flex(c5, p5, speed_mps=10.0)
    for a, b in zip(f0, f5):
        assert abs(a - b) < 1.0e-12
