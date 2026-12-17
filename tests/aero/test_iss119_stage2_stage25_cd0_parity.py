"""Regression test for Issue #119: exact Stage 2 vs Stage 2.5 C_D0(Re) speed-scaling parity."""

from __future__ import annotations

import math

import pytest

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter


@pytest.mark.parametrize(
    ("name", "fc", "nlr", "span"),
    [
        ("default_glider", 4, 0.30, 0.70),
        ("compact_dart", 3, 0.24, 0.58),
        ("wide_glider", 5, 0.34, 0.78),
    ],
)
def test_iss119_stage2_rescaled_cd0_matches_stage25_multi_speed(
    name: str,
    fc: int,
    nlr: float,
    span: float,
) -> None:
    """Stage 2 with_speed_rescaled_cd0 must match Stage 2.5 build_polar(speed) at 6 & 10 m/s to <1e-6 rel error."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(device="cpu")
    cfg = ParametricOrigamiConfig(
        paper_gsm=80.0,
        nose=ParametricNoseSpec(fold_count=fc, nose_length_ratio=nlr, nose_ballast_g=0.0),
        wing=ParametricWingSpec(wingspan_ratio=span),
    )
    cand = adapter.compile_candidate(cfg, candidate_id=f"iss119-{name}", include_macro=False)
    p8 = bench.build_polar(cand, speed_mps=8.0)
    assert p8.valid

    for spd in (bench.LOW_SPEED_MPS, bench.MID_SPEED_MPS):
        p_s2 = p8.with_speed_rescaled_cd0(spd)
        p_s25 = bench.build_polar(cand, speed_mps=spd)
        assert math.isclose(p_s2.cd0, p_s25.cd0, rel_tol=1.0e-6, abs_tol=1.0e-9), (
            f"{name} @ {spd} m/s: Stage 2 cd0={p_s2.cd0:.8f} != Stage 2.5 cd0={p_s25.cd0:.8f}"
        )
        assert p_s2.cd0_lam is not None and p_s25.cd0_lam is not None
        assert math.isclose(p_s2.cd0_lam, p_s25.cd0_lam, rel_tol=1.0e-6)
        assert p_s2.cd0_re_form is not None and p_s25.cd0_re_form is not None
        assert math.isclose(p_s2.cd0_re_form, p_s25.cd0_re_form, rel_tol=1.0e-6)
        assert p_s2.cd0_const is not None and p_s25.cd0_const is not None
        assert math.isclose(p_s2.cd0_const, p_s25.cd0_const, rel_tol=1.0e-6)
