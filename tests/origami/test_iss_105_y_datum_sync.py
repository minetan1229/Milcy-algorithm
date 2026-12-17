"""Regression tests for ISS-105: ventral-keel Y-datum normalization, fold_genome alignment, and pattern sync."""

from __future__ import annotations

import pytest
from milcy.interfaces import ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter, check_uncut_continuity
import math
from milcy.interfaces import (
    ParametricNoseSpec,
)

# --- Consolidated from test_iss_105_y_datum_sync.py ---

def _body_wing_bounds(folded) -> tuple[float, float, float, float]:
    body_ys = [pt[1] for f in folded.faces if f.group in ("body_l", "body_r") for pt in f.poly3d]
    wing_ys = [pt[1] for f in folded.faces if f.group in ("wing_l", "wing_r") for pt in f.poly3d]
    assert body_ys and wing_ys
    return min(body_ys), max(body_ys), min(wing_ys), max(wing_ys)


@pytest.mark.parametrize(
    "label,wing_kwargs",
    [
        ("default", {}),
        ("wl85_dih15", {"has_winglet": True, "winglet_angle_deg": 85.0, "dihedral_deg": 15.0}),
        ("flat_no_wl", {"has_winglet": False, "dihedral_deg": 0.0, "elevon_left_deg": 0.0, "elevon_right_deg": 0.0}),
        ("anhedral_neg5", {"has_winglet": False, "dihedral_deg": -5.0, "elevon_left_deg": 0.0, "elevon_right_deg": 0.0}),
    ],
)
def test_wing_root_y_datum_invariant_across_winglet_and_dihedral(label: str, wing_kwargs: dict) -> None:
    """Wing root (top hinge of body_l/r) must remain at y = 0 regardless of winglet/dihedral."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(wing=ParametricWingSpec(**wing_kwargs))
    cand = adapter.compile_candidate(cfg, candidate_id=f"iss105-{label}")
    assert cand.metadata["tier0_valid"] is True
    folded = cand._folded_cache[1]  # type: ignore[attr-defined]

    y_body_min, y_body_max, y_wing_min, y_wing_max = _body_wing_bounds(folded)

    # Top of body keel (wing root hinge) is pinned at y = 0.0 m
    assert abs(y_body_max) < 1.0e-6, f"{label}: expected wing root at y=0, got {y_body_max:.6f} m"
    # Ventral keel hangs below y = 0
    assert y_body_min < -1.0e-3, f"{label}: expected ventral keel y < 0, got {y_body_min:.6f} m"

    dih = cfg.wing.dihedral_deg
    if dih > 0.0:
        assert abs(y_wing_min) < 1.0e-6
        assert y_wing_max > 0.0
    elif dih < 0.0:
        assert abs(y_wing_max) < 1.0e-6
        assert y_wing_min < 0.0
    else:
        assert abs(y_wing_min) < 1.0e-6
        assert abs(y_wing_max) < 1.0e-6


def test_winglet_angle_change_does_not_drift_body_or_wing_y() -> None:
    """Changing winglet angle at fixed dihedral must not shift body or wing Y coordinates."""
    adapter = OrigamiAdapter()
    c45 = adapter.compile_candidate(
        ParametricOrigamiConfig(
            wing=ParametricWingSpec(has_winglet=True, winglet_angle_deg=45.0, dihedral_deg=3.5)
        ),
        candidate_id="iss105-wl45",
    )
    c85 = adapter.compile_candidate(
        ParametricOrigamiConfig(
            wing=ParametricWingSpec(has_winglet=True, winglet_angle_deg=85.0, dihedral_deg=3.5)
        ),
        candidate_id="iss105-wl85",
    )
    b45 = _body_wing_bounds(c45._folded_cache[1])  # type: ignore[attr-defined]
    b85 = _body_wing_bounds(c85._folded_cache[1])  # type: ignore[attr-defined]
    for v45, v85 in zip(b45, b85):
        assert abs(v45 - v85) < 1.0e-9


@pytest.mark.parametrize(
    "label,wing_kwargs",
    [
        ("default", {}),
        ("wl85_dih15", {"has_winglet": True, "winglet_angle_deg": 85.0, "dihedral_deg": 15.0}),
        ("anhedral_neg5", {"has_winglet": False, "dihedral_deg": -5.0, "elevon_left_deg": 0.0, "elevon_right_deg": 0.0}),
    ],
)
def test_pattern_faces_poly3d_trans_and_links_synced_with_folded_faces(label: str, wing_kwargs: dict) -> None:
    """pattern.faces (poly3d, trans, links) must stay synchronized with folded.faces after Y shift."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(wing=ParametricWingSpec(**wing_kwargs))
    cand = adapter.compile_candidate(cfg, candidate_id=f"iss105-sync-{label}")
    folded = cand._folded_cache[1]  # type: ignore[attr-defined]

    assert len(folded.faces) == len(folded.pattern.faces)
    for ff, pf in zip(folded.faces, folded.pattern.faces):
        assert len(ff.poly3d) == len(pf.poly3d)
        for p_f, p_p in zip(ff.poly3d, pf.poly3d):
            for c_f, c_p in zip(p_f, p_p):
                assert abs(c_f - c_p) < 1.0e-9

        # Verify inverse rigid transform R^T (p3d - trans) maps onto flat sheet plane (y_flat == 0)
        r = pf.rot
        t = pf.trans
        for p3 in pf.poly3d:
            dx = p3[0] - t[0]
            dy = p3[1] - t[1]
            dz = p3[2] - t[2]
            y_flat = r[0][1] * dx + r[1][1] * dy + r[2][1] * dz
            assert abs(y_flat) < 1.0e-9, f"{label}: trans/poly3d out of sync (y_flat={y_flat:.6e})"

        # Verify crease link endpoints also lie on the shifted face plane (y_flat == 0)
        for lk in pf.links:
            for pt in (lk.a, lk.b):
                dx = pt[0] - t[0]
                dy = pt[1] - t[1]
                dz = pt[2] - t[2]
                y_flat = r[0][1] * dx + r[1][1] * dy + r[2][1] * dz
                assert abs(y_flat) < 1.0e-9, f"{label}: link/trans out of sync (y_flat={y_flat:.6e})"

    cont_ok, cont_gap_m, viols = check_uncut_continuity(folded.pattern)
    assert cont_ok, f"{label}: uncut continuity failed after Y-datum sync: gap={cont_gap_m:.6f}m {viols}"


# --- Consolidated from test_iss_105_y_datum.py ---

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
