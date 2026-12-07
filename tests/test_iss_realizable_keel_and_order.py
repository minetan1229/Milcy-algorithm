"""Regression tests for ISS-03: Gallivan 6-fold limit, V-keel real paper stack crush, and fc=5 3-point order sync."""

from __future__ import annotations

import math

from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter, check_vkeel_paper_stack_crush, validate_tier0
from milcy.origami.compiler import gallivan_min_fold_length_m, paper_thickness_m, validate_crease_pattern_physics
from milcy.origami.domain import FoldedFace
from milcy.origami.kernel_25d import compile_macro_origami
from tools._crease_style import build_dynamic_badge_map
from tools.generate_printable_a4 import build_folding_instructions


def test_iss03_fold_count_6_rejected_by_gallivan_at_80gsm_a4() -> None:
    """fold_count=6 on 80 gsm A4 must fail Gallivan thickness limit (224.3 mm) and Tier 0."""
    t_80 = paper_thickness_m(80.0)
    assert math.isclose(t_80, 0.0001, rel_tol=1.0e-9)
    gal6_mm = gallivan_min_fold_length_m(t_80, 6) * 1000.0
    assert 224.0 < gal6_mm < 225.0

    adapter = OrigamiAdapter()
    cfg6 = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=6, nose_length_ratio=0.55),
        keel=ParametricKeelSpec(keel_depth_ratio=0.14),
        paper_gsm=80.0,
    )
    cand6 = adapter.compile_candidate(cfg6, candidate_id="iss03-fc6")
    assert cand6.geometry is not None
    assert cand6.geometry.thickness_limit_ok is False
    assert cand6.metadata["tier0_valid"] is False
    ok, reasons = validate_tier0(cand6)
    assert ok is False
    assert any("Gallivan" in r for r in reasons)

    # Direct physics audit also rejects fold_count=6 without any 5-fold cap bypass
    aud6 = validate_crease_pattern_physics(
        cand6.raw_genome.steps,  # type: ignore[union-attr]
        paper_gsm=80.0,
        nose_fold_count=6,
        nose_length_ratio=0.55,
    )
    assert aud6.thickness_limit_ok is False
    assert aud6.required_length_m > aud6.available_length_m


def test_iss03_vkeel_paper_stack_crush_rejected_in_tier0() -> None:
    """Narrow V-keel (kdr=0.05 or kdr=0.08) with 14-layer nose stack (1.40 mm) must fail Tier 0."""
    adapter = OrigamiAdapter()
    # Includes GEO's exact counterexample: fc=5, kdr=0.08, wsr=0.75 (14 layers = 1.40mm > w_open = 0.86mm)
    crush_cases = [
        (4, 0.05, 0.75, 14),
        (4, 0.08, 0.75, 14),
        (5, 0.05, 0.75, 14),
        (5, 0.05, 0.85, 14),
        (5, 0.08, 0.75, 14),
        (3, 0.05, 0.75, 6),
    ]
    for fc, kdr, wsr, expected_layers in crush_cases:
        cfg = ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=fc, nose_length_ratio=0.35),
            keel=ParametricKeelSpec(keel_depth_ratio=kdr),
            wing=ParametricWingSpec(wingspan_ratio=wsr),
            paper_gsm=80.0,
        )
        cand = adapter.compile_candidate(cfg, candidate_id=f"iss03-crush-fc{fc}-kdr{kdr}-wsr{wsr}")
        assert cand.geometry is not None
        assert cand.metadata["tier0_valid"] is False
        reasons = cand.metadata["tier0_reasons"]
        assert any("V-keel paper stack crush" in r for r in reasons), (
            f"Expected V-keel crush reason for fc={fc}, kdr={kdr}, wsr={wsr}; got {reasons}"
        )
        folded = getattr(cand, "_folded_cache")[1]
        vk_ok, stack_m, open_m, n_layers, _beta = check_vkeel_paper_stack_crush(
            cfg, cand.geometry.keel_height_m, folded.faces
        )
        assert vk_ok is False
        assert n_layers == expected_layers
        assert stack_m > open_m


def test_iss03_vkeel_crush_immune_to_duplicate_group_name_spoofing() -> None:
    """16 stacked faces sharing identical group='flap' must count as 16 layers (1.60mm) and fail crush check."""
    poly = [(0.02, -0.012, 0.0), (0.08, -0.012, 0.0), (0.08, -0.002, 0.0), (0.02, -0.002, 0.0)]
    spoofed_faces = [
        FoldedFace(
            fid=i,
            poly3d=poly,
            normal=(0.0, 0.0, 1.0),
            front=(0.0, 0.0, 1.0),
            level=i,
            group="flap",
            role="flap",
            parent=None,
            centroid3d=(0.05, -0.007, 0.0),
            area_m2=6.0e-4,
        )
        for i in range(16)
    ]
    cfg = ParametricOrigamiConfig(keel=ParametricKeelSpec(keel_depth_ratio=0.14), paper_gsm=80.0)
    vk_ok, stack_m, open_m, n_layers, _beta = check_vkeel_paper_stack_crush(
        cfg, keel_height_m=0.01538, faces=spoofed_faces
    )
    assert n_layers == 16
    assert math.isclose(stack_m, 0.0016, rel_tol=1.0e-9)
    assert stack_m > open_m
    assert vk_ok is False


def test_iss03_standard_fc3_fc4_fc5_pass_tier0() -> None:
    """Default ParametricOrigamiConfig() (fc=4) and healthy fc=3, 5 designs must pass Tier 0."""
    adapter = OrigamiAdapter()
    healthy_configs = [
        ("default_fc4", ParametricOrigamiConfig()),
        (
            "fc4_kdr014",
            ParametricOrigamiConfig(
                nose=ParametricNoseSpec(fold_count=4, nose_length_ratio=0.28),
                keel=ParametricKeelSpec(keel_depth_ratio=0.14),
            ),
        ),
        (
            "fc3_healthy",
            ParametricOrigamiConfig(
                nose=ParametricNoseSpec(fold_count=3, nose_length_ratio=0.28),
                keel=ParametricKeelSpec(keel_depth_ratio=0.08),
            ),
        ),
        (
            "fc5_healthy",
            ParametricOrigamiConfig(
                nose=ParametricNoseSpec(fold_count=5, nose_length_ratio=0.35),
                keel=ParametricKeelSpec(keel_depth_ratio=0.14),
            ),
        ),
    ]
    for cid, cfg in healthy_configs:
        cand = adapter.compile_candidate(cfg, candidate_id=cid)
        assert cand.geometry is not None
        assert cand.geometry.thickness_limit_ok is True
        assert cand.metadata["tier0_valid"] is True, (
            f"{cid} unexpectedly failed Tier 0: {cand.metadata['tier0_reasons']}"
        )


def test_iss03_fc5_page1_badges_and_page2_macro_steps_exact_1to1_sync() -> None:
    """For fold_count=5, Page 1 badge map and Page 2 macro_steps must match 1-to-1 from ① to ⑨."""
    cfg5 = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=5, nose_length_ratio=0.35),
        keel=ParametricKeelSpec(keel_depth_ratio=0.14),
        wing=ParametricWingSpec(has_winglet=True, elevon_left_deg=2.0, elevon_right_deg=2.0),
    )
    macros, fold_steps = compile_macro_origami(cfg5)
    badge_map = build_dynamic_badge_map(fold_steps)

    # Macro order must place nose_reinforce_fold immediately after nose_lock_fold and before body_keel_fold
    macro_names = [m.name for m in macros]
    expected_macro_names = [
        "centerline_crease",
        "nose_corner_folds",
        "nose_collar_folds",
        "nose_lock_fold",
        "nose_reinforce_fold",
        "body_keel_fold",
        "wing_folds",
        "winglet_folds",
        "elevon_reflex_trim",
    ]
    assert macro_names == expected_macro_names
    assert [m.step_index for m in macros] == list(range(1, 10))

    # Page 1 dynamic badges must match Page 2 macro step badges 1-to-1
    adapter = OrigamiAdapter()
    cand5 = adapter.compile_candidate(cfg5, candidate_id="iss03-fc5-sync")
    instructions = build_folding_instructions(cand5.to_dict())
    p2_badges = [inst["step"] for inst in instructions]
    assert p2_badges == ["①", "②", "③", "④", "⑤", "⑥", "⑦", "⑧", "⑨"]

    # Map Page 1 group keys to Page 2 macro step names (body_keel_fold shares crease ① as step ⑥)
    p1_to_p2_idx = {
        "body": 0,
        "corner": 1,
        "collar": 2,
        "nose_lock": 3,
        "nose_reinforce": 4,
        "wing": 6,
        "winglet": 7,
        "elevon": 8,
    }
    for grp, p2_i in p1_to_p2_idx.items():
        assert badge_map[grp] == p2_badges[p2_i], (
            f"Mismatch for {grp}: Page 1 badge={badge_map[grp]} vs Page 2 step {p2_i + 1}={p2_badges[p2_i]}"
        )
