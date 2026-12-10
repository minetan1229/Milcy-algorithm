"""Audit T-12 regression tests: F-05 true large-deflection elastica verification with explicit keyword arguments."""

from __future__ import annotations

import math

from milcy.aero.aeroelastic import elastica_cantilever_tip


def test_t12_f05_elastica_true_large_deflection_dead_load_regimes() -> None:
    """F-05: True high-lambda dead loads (lambda=500 and lambda=2000) must produce real large deflection (not tautological ~0)."""
    L = 0.10
    z500, y500, th500 = elastica_cantilever_tip(
        semispan_m=L, uniform_line_load_npm=500.0, ei_nm2=1.0e-3, follower_load=False
    )
    z2000, y2000, th2000 = elastica_cantilever_tip(
        semispan_m=L, uniform_line_load_npm=20.0, ei_nm2=1.0e-5, follower_load=False
    )
    z_inf, y_inf, th_inf = elastica_cantilever_tip(
        semispan_m=L, uniform_line_load_npm=float("inf"), ei_nm2=1.0e-4, follower_load=False
    )

    for z, y, th in ((z500, y500, th500), (z2000, y2000, th2000), (z_inf, y_inf, th_inf)):
        assert all(math.isfinite(v) for v in (z, y, th))
        assert z >= 0.0
        assert math.hypot(z, y) <= L + 1.0e-6

    # Genuine large deflection: tip rises well above 0.5*L and higher lambda bends further
    assert y500 > 0.70 * L
    assert y2000 >= y500 - 1.0e-6
    assert th500 > 1.0  # > ~57 deg tip rotation
