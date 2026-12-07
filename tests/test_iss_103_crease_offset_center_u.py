"""Regression tests for ISS-103: keel crease_offset_u propagation replacing hardcoded u=0.5."""

from __future__ import annotations

import pytest

from milcy.interfaces import ParametricKeelSpec, ParametricNoseSpec, ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter, check_uncut_continuity
from milcy.origami.domain import collar_crease, corner_crease, mirror_crease
from milcy.origami.layout import compute_origami_layout_params


@pytest.mark.parametrize("u_off", [0.48, 0.49, 0.495, 0.499, 0.50, 0.501, 0.505, 0.51, 0.52])
def test_crease_offset_u_sweep_passes_tier0_and_continuity(u_off: float) -> None:
    """Every valid keel crease_offset_u in [0.48, 0.52] must compile cleanly with zero penetrations/gaps."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(keel=ParametricKeelSpec(crease_offset_u=u_off))
    cand = adapter.compile_candidate(cfg, candidate_id=f"iss103-u-{u_off:.3f}")

    assert cand.metadata["tier0_valid"] is True, f"u={u_off}: {cand.metadata['tier0_reasons']}"
    assert cand.geometry is not None
    assert cand.geometry.flat_foldable_ok is True
    assert cand.geometry.penetrations == 0

    folded = cand._folded_cache[1]  # type: ignore[attr-defined]
    cont_ok, gap_m, viols = check_uncut_continuity(folded.pattern)
    assert cont_ok, f"u={u_off}: continuity failed gap={gap_m:.6f}m {viols}"


def test_crease_offset_cg_z_antisymmetry_and_center_invariance() -> None:
    """Shifting crease_offset_u by +-delta must produce exact antisymmetric CG Z shift and zero at 0.50."""
    adapter = OrigamiAdapter()
    cg_z: dict[float, float] = {}
    for u_off in (0.48, 0.49, 0.50, 0.51, 0.52):
        cand = adapter.compile_candidate(
            ParametricOrigamiConfig(keel=ParametricKeelSpec(crease_offset_u=u_off)),
            candidate_id=f"iss103-sym-{u_off:.2f}",
        )
        assert cand.geometry is not None
        cg_z[u_off] = cand.geometry.cg_m[2]

    assert abs(cg_z[0.50]) < 1.0e-9
    assert cg_z[0.48] < cg_z[0.49] < 0.0 < cg_z[0.51] < cg_z[0.52]
    assert abs(cg_z[0.48] + cg_z[0.52]) < 1.0e-6
    assert abs(cg_z[0.49] + cg_z[0.51]) < 1.0e-6


@pytest.mark.parametrize("fold_count", [3, 4, 5, 6])
@pytest.mark.parametrize("u_off", [0.48, 0.52])
def test_asymmetric_keel_valid_across_all_nose_fold_counts(fold_count: int, u_off: float) -> None:
    """3- to 6-fold nose configurations must remain flat-foldable and uncut-continuous at extreme keel offsets."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=fold_count),
        keel=ParametricKeelSpec(crease_offset_u=u_off),
    )
    cand = adapter.compile_candidate(cfg, candidate_id=f"iss103-fc{fold_count}-u{u_off:.2f}")
    if fold_count <= 5:
        assert cand.metadata["tier0_valid"] is True, f"fc={fold_count}, u={u_off}: {cand.metadata['tier0_reasons']}"
    else:
        assert cand.metadata["tier0_valid"] is False
        assert cand.geometry is not None and cand.geometry.thickness_limit_ok is False
    assert cand.geometry is not None
    assert cand.geometry.flat_foldable_ok is True
    assert cand.geometry.penetrations == 0

    folded = cand._folded_cache[1]  # type: ignore[attr-defined]
    cont_ok, gap_m, _ = check_uncut_continuity(folded.pattern)
    assert cont_ok, f"fc={fold_count}, u={u_off}: continuity gap={gap_m:.6f}m"


def test_symmetric_center_u_0_5_matches_legacy_mirror_exactly() -> None:
    """At center_u=0.5, right-side corner/collar creases must match legacy mirror_crease to machine precision."""
    cl = corner_crease(0.68, center_u=0.5, side="left")
    cr = corner_crease(0.68, center_u=0.5, side="right")
    cm = mirror_crease(cl, center_u=0.5)
    for pt_r, pt_m in zip(cr, cm):
        assert abs(pt_r[0] - pt_m[0]) < 1.0e-12
        assert abs(pt_r[1] - pt_m[1]) < 1.0e-12

    col_l = collar_crease(cl[0], cl[1], center_u=0.5, side="left")
    col_r = collar_crease(cr[0], cr[1], center_u=0.5, side="right")
    col_m = mirror_crease(col_l, center_u=0.5)
    for pt_r, pt_m in zip(col_r, col_m):
        assert abs(pt_r[0] - pt_m[0]) < 1.0e-12
        assert abs(pt_r[1] - pt_m[1]) < 1.0e-12

    p = compute_origami_layout_params(ParametricOrigamiConfig())
    assert abs((p.keel_offset_u - p.wing_l_nose) - (p.wing_r_nose - p.keel_offset_u)) < 1.0e-12
