"""Regression tests for ISS-507: vertical keel normal filter, max contiguous grip length,
full 3-axis CG bounds & cg-outside-grip Tier 0 rejection, and keel spring-back lock-fold model.
"""

from __future__ import annotations

from dataclasses import replace

from milcy.interfaces import ParametricKeelSpec, ParametricNoseSpec, ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from milcy.origami.domain import CreasePattern
from milcy.origami.genome import FoldedFace, evaluate_grip
from milcy.origami.layout import compute_origami_layout_params
from milcy.origami.mcts import _config_key
from milcy.search.surrogate import extract_config_features


def test_iss507_4fold_keel_layers_excludes_horizontal_wing_panels() -> None:
    """REAL-8: 4-fold 80gsm aircraft must report real vertical keel layers (<= 16), not 28 with horizontal wings."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(
        ParametricOrigamiConfig(paper_gsm=80.0, nose=ParametricNoseSpec(fold_count=4)),
        candidate_id="iss507-4fold-80gsm",
    )
    assert cand.geometry is not None
    assert cand.metadata["tier0_valid"] is True
    assert 2 <= cand.geometry.keel_layers <= 16, f"Expected <=16 vertical keel layers, got {cand.geometry.keel_layers}"
    rep = evaluate_grip(cand._folded_cache[1])  # type: ignore[attr-defined]
    assert rep.valid is True
    assert rep.grip_layers == cand.geometry.keel_layers
    assert rep.grip_layers <= 16


def test_iss507_floating_horizontal_plates_and_discontinuous_strips_rejected() -> None:
    """CHAOS-8: Floating horizontal plates and 30 disconnected 1.1mm strips must fail evaluate_grip."""
    adapter = OrigamiAdapter()
    base_cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss507-base")
    g_base = base_cand._folded_cache[1]  # type: ignore[attr-defined]
    empty_pat = CreasePattern(key="p", label="p", faces=[], nodes=[], creases=[])

    # 1. Two floating horizontal plates (normal=(0,1,0), zero vertical keel)
    fp1 = FoldedFace(
        fid=0,
        poly3d=[(-0.05, 0.0, -0.002), (0.05, 0.0, -0.002), (0.05, 0.0, 0.002), (-0.05, 0.0, 0.002)],
        normal=(0.0, 1.0, 0.0),
        centroid3d=(0.0, 0.0, 0.0),
        area_m2=4.0e-4,
        front=True,
        group="wing_l",
        level=0,
        role="w",
        parent=None,
    )
    fp2 = FoldedFace(
        fid=1,
        poly3d=[(-0.05, 0.01, -0.002), (0.05, 0.01, -0.002), (0.05, 0.01, 0.002), (-0.05, 0.01, 0.002)],
        normal=(0.0, 1.0, 0.0),
        centroid3d=(0.0, 0.01, 0.0),
        area_m2=4.0e-4,
        front=True,
        group="wing_r",
        level=0,
        role="w",
        parent=None,
    )
    wing_o = FoldedFace(
        fid=2,
        poly3d=[(-0.05, 0.0, 0.02), (0.05, 0.0, 0.02), (0.05, 0.0, 0.08), (-0.05, 0.0, 0.08)],
        normal=(0.0, 1.0, 0.0),
        centroid3d=(0.0, 0.0, 0.05),
        area_m2=6.0e-3,
        front=True,
        group="wing_l",
        level=0,
        role="w",
        parent=None,
    )
    fg_plates = replace(g_base, pattern=empty_pat, faces=[fp1, fp2, wing_o], cg=(0.0, 0.005, 0.0))
    rep_plates = evaluate_grip(fg_plates, penetrations=[])
    assert rep_plates.valid is False
    assert rep_plates.grip_layers == 0
    assert rep_plates.grip_length_m == 0.0

    # 2. Thirty disconnected 1.1mm vertical strips separated by 2mm air gaps
    strips = [wing_o]
    fid = 10
    for i in range(30):
        x0 = -0.08 + i * 0.0031
        x1 = x0 + 0.0011
        for dz in (-0.001, 0.001):
            strips.append(
                FoldedFace(
                    fid=fid,
                    poly3d=[(x0, -0.01, dz), (x1, -0.01, dz), (x1, 0.0, dz), (x0, 0.0, dz)],
                    normal=(0.0, 0.0, 1.0),
                    centroid3d=(0.5 * (x0 + x1), -0.005, dz),
                    area_m2=1.1e-5,
                    front=True,
                    group="body_l",
                    level=0,
                    role="b",
                    parent=None,
                )
            )
            fid += 1
    fg_strips = replace(g_base, pattern=empty_pat, faces=strips, cg=(0.0, -0.005, 0.0))
    rep_strips = evaluate_grip(fg_strips, penetrations=[])
    assert rep_strips.valid is False
    assert rep_strips.grip_length_m < 0.002  # Longest contiguous strip is 1.1mm, NOT 33mm
    assert "grip-too-short" in rep_strips.reasons


def test_iss507_cosmic_cg_on_y_or_z_rejected_by_tier0() -> None:
    """CHAOS-8: Cosmic CG (0.0, 1e100, -1e100) must be rejected by validate_tier0 on all 3 axes."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss507-cosmic-cg")
    assert cand.geometry is not None
    cand.geometry = replace(cand.geometry, cg_m=(0.0, 1.0e100, -1.0e100))
    ok, reasons = validate_tier0(cand)
    assert ok is False
    assert any("CG" in r for r in reasons)

    # Also reject out-of-envelope Y or Z individually (e.g. 0.5 m)
    cand.geometry = replace(cand.geometry, cg_m=(0.0, 0.5, 0.0))
    ok_y, _ = validate_tier0(cand)
    assert ok_y is False
    cand.geometry = replace(cand.geometry, cg_m=(0.0, 0.0, -0.5))
    ok_z, _ = validate_tier0(cand)
    assert ok_z is False


def test_iss507_has_lock_fold_controls_physical_spring_back_and_dihedral() -> None:
    """REAL-4 / CHAOS-10: has_lock_fold=False must induce keel spring-back opening and reduce effective dihedral."""
    cfg_locked = ParametricOrigamiConfig(keel=ParametricKeelSpec(has_lock_fold=True))
    cfg_unlocked = ParametricOrigamiConfig(keel=ParametricKeelSpec(has_lock_fold=False))

    lay_locked = compute_origami_layout_params(cfg_locked)
    lay_unlocked = compute_origami_layout_params(cfg_unlocked)
    assert lay_unlocked.keel_beta > lay_locked.keel_beta + 2.0
    assert lay_unlocked.dihedral < lay_locked.dihedral - 1.0
    assert lay_unlocked.body_angle < lay_locked.body_angle

    adapter = OrigamiAdapter()
    c_locked = adapter.compile_candidate(cfg_locked, candidate_id="iss507-locked")
    c_unlocked = adapter.compile_candidate(cfg_unlocked, candidate_id="iss507-unlocked")
    assert c_locked.raw_genome is not None and c_unlocked.raw_genome is not None
    assert c_locked.raw_genome.steps != c_unlocked.raw_genome.steps
    assert _config_key(cfg_locked) != _config_key(cfg_unlocked)

    # Surrogate features preserve 12D/14D contracts while distinguishing live has_lock_fold via effective dihedral
    f_base_l = extract_config_features(cfg_locked, include_extended=False)
    f_base_u = extract_config_features(cfg_unlocked, include_extended=False)
    assert f_base_l.shape == (12,) and f_base_u.shape == (12,)
    assert f_base_u[6] < f_base_l[6]
    f_ext_l = extract_config_features(cfg_locked, include_extended=True)
    f_ext_u = extract_config_features(cfg_unlocked, include_extended=True)
    assert f_ext_l.shape == (14,) and f_ext_u.shape == (14,)
    assert f_ext_u[6] < f_ext_l[6]
