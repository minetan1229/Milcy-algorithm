"""Regression tests for ISS-105 Part A: ventral-keel vertical datum normalization at wing root."""

from __future__ import annotations

import math

import pytest

from milcy.interfaces import (
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter, check_uncut_continuity


@pytest.mark.parametrize(
    ("has_winglet", "winglet_angle_deg"),
    [
        (False, 45.0),
        (True, 20.0),
        (True, 85.0),
    ],
)
def test_wing_root_sits_at_y_zero_independent_of_winglet_angle(
    has_winglet: bool,
    winglet_angle_deg: float,
) -> None:
    """folded.faces must place wing root at y=0 and ventral keel at y <= 0 regardless of winglets."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(
            fold_count=3,
            taper_ratio=0.62,
            nose_length_ratio=0.28,
            nose_ballast_g=1.0,
        ),
        wing=ParametricWingSpec(
            wingspan_ratio=0.76,
            dihedral_deg=6.5,
            has_winglet=has_winglet,
            winglet_angle_deg=winglet_angle_deg,
        ),
    )
    cand = adapter.compile_candidate(cfg, candidate_id=f"iss105-{has_winglet}-{winglet_angle_deg}")
    folded = getattr(cand, "_folded_cache")[1]

    wing_ys = [pt[1] for f in folded.faces if f.group in ("wing_l", "wing_r") for pt in f.poly3d]
    body_ys = [pt[1] for f in folded.faces if f.group in ("body_l", "body_r") for pt in f.poly3d]
    assert wing_ys and body_ys

    y_wing_root = min(wing_ys)
    y_body_min = min(body_ys)
    y_body_max = max(body_ys)

    assert math.isclose(y_wing_root, 0.0, abs_tol=1.0e-9)
    assert y_body_min < -1.0e-3
    assert y_body_max <= 1.0e-6

    # pattern.faces inverse mapping must remain intact for uncut-continuity verification
    cont_ok, cont_err, _ = check_uncut_continuity(folded.pattern)
    assert cont_ok
    assert cont_err < 1.0e-12
