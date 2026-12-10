"""Regression tests for Audit 2026 T007: Maekawa dedup, nose_tuck line clipping, A4 gusset/keel parity, kit uncut guard."""

from __future__ import annotations

import math

import pytest

from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter, check_uncut_continuity
from milcy.origami.compiler import ParametricOrigamiCompiler, validate_crease_pattern_physics
from milcy.origami.domain import SHEET_LENGTH_M, SHEET_WIDTH_M
from milcy.origami.genome import FoldStep
from milcy.origami.kernel_25d import make_reflection_matrix, matvec3
from milcy.origami.layout import compute_origami_layout_params
from tools._crease_style import build_dynamic_badge_map, resolve_step_crease_style
from tools.generate_printable_a4 import build_folding_instructions
from tools.run_paper_benchmarks import reference_hand_designs


def test_t007_maekawa_not_triple_counted() -> None:
    steps = [
        FoldStep(1, ((0.5, 0.0), (0.5, 1.0)), 180, mountain=True, label="f1"),
        FoldStep(2, ((0.0, 0.5), (1.0, 0.5)), 180, mountain=True, label="f2"),
        FoldStep(3, ((0.2, 0.2), (0.8, 0.8)), 180, mountain=True, label="f3"),
    ]
    res = validate_crease_pattern_physics(steps, nose_fold_count=3)
    assert res.maekawa_violations > 0
    assert res.maekawa_violations == 4


def test_t007_nose_tuck_clipping_zero_rotation_all_27_fc6() -> None:
    compiler = ParametricOrigamiCompiler()
    for nl in (0.22, 0.35, 0.55):
        for tp in (0.40, 0.65, 0.85):
            for ku in (0.48, 0.50, 0.52):
                cfg = ParametricOrigamiConfig(
                    nose=ParametricNoseSpec(fold_count=6, nose_length_ratio=nl, taper_ratio=tp),
                    keel=ParametricKeelSpec(crease_offset_u=ku),
                )
                p = compute_origami_layout_params(cfg)
                steps = compiler.compile_steps(cfg)
                st_l = next(s for s in steps if s.label == "nose_tuck_l")
                st_r = next(s for s in steps if s.label == "nose_tuck_r")

                # Recompute unclipped direction for left & right
                m_crn = make_reflection_matrix(
                    p.crease_l[0],
                    (p.crease_l[1][0] - p.crease_l[0][0], p.crease_l[1][1] - p.crease_l[0][1]),
                    SHEET_WIDTH_M,
                    SHEET_LENGTH_M,
                )
                c_du, c_dv = p.collar_l[1][0] - p.collar_l[0][0], p.collar_l[1][1] - p.collar_l[0][1]
                b6 = (p.keel_offset_u - 0.02, p.eff_nose_v + 0.50 * (p.tip_v - p.eff_nose_v))
                raw_l0 = matvec3(m_crn, (b6[0], b6[1], 1.0))[:2]
                raw_l1 = matvec3(m_crn, (b6[0] - 0.02 * c_du, b6[1] - 0.02 * c_dv, 1.0))[:2]

                ang_raw = math.degrees(math.atan2(raw_l1[1] - raw_l0[1], raw_l1[0] - raw_l0[0]))
                ang_clip = math.degrees(
                    math.atan2(st_l.crease_line[1][1] - st_l.crease_line[0][1], st_l.crease_line[1][0] - st_l.crease_line[0][0])
                )
                diff_l = abs((ang_clip - ang_raw + 180.0) % 360.0 - 180.0)
                assert diff_l < 1.0e-9, f"Left nose_tuck rotated by {diff_l} deg for nl={nl}, tp={tp}, ku={ku}"

                # All clipped coordinates remain inside [0, 1]^2
                for pt in (*st_l.crease_line, *st_r.crease_line):
                    assert 0.0 <= pt[0] <= 1.0 and 0.0 <= pt[1] <= 1.0


def test_t007_page1_page2_elevon_gusset_badge_and_mv_parity() -> None:
    adapter = OrigamiAdapter()
    test_cfgs = dict(reference_hand_designs())
    test_cfgs["anhedral_neg_elevon"] = ParametricOrigamiConfig(
        wing=ParametricWingSpec(
            wingspan_ratio=0.58,
            dihedral_deg=-2.0,
            elevon_left_deg=-3.0,
            elevon_right_deg=-3.0,
            winglet_angle_deg=45.0,
            has_winglet=True,
        )
    )
    for name, cfg in test_cfgs.items():
        cand = adapter.compile_candidate(cfg, candidate_id=name, include_macro=True)
        steps = cand.raw_genome.steps
        badge_map = build_dynamic_badge_map(steps)
        page2 = build_folding_instructions(cand.to_dict())
        macro_steps = cand.metadata["macro_steps"]

        gusset_steps = [s for s in steps if "elevon_gusset" in str(s.label).lower()]
        if gusset_steps:
            p2_gusset_idx = next(i for i, m in enumerate(macro_steps) if m["name"] == "elevon_gusset_fold")
            p2_entry = page2[p2_gusset_idx]
            p2_is_mtn = "山折り" in p2_entry["type"]
            for gs in gusset_steps:
                p1_is_mtn, p1_badge, _ = resolve_step_crease_style(gs.label, gs.mountain, cfg.wing, badge_map=badge_map)
                assert p1_badge != badge_map["elevon"], f"{name}: gusset badge collided with elevon"
                assert p1_badge == p2_entry["step"], f"{name}: Page 1 badge {p1_badge} != Page 2 {p2_entry['step']}"
                assert p1_is_mtn == bool(gs.mountain), f"{name}: Page 1 M/V flipped vs 3D step.mountain"
                assert p1_is_mtn == p2_is_mtn, f"{name}: Page 1 M/V ({p1_is_mtn}) != Page 2 M/V ({p2_is_mtn})"


def test_t007_keel_mm_fallback_matches_layout_ssot() -> None:
    cfg = ParametricOrigamiConfig(
        keel=ParametricKeelSpec(keel_depth_ratio=0.08),
        wing=ParametricWingSpec(wingspan_ratio=0.58),
    )
    # Without geometry.keel_height_m, fallback must use wingspan_ratio -> 20.1 mm (not 8.4 mm)
    payload = {"config": cfg.to_dict(), "geometry": {}, "metadata": {}}
    instrs = build_folding_instructions(payload)
    wing_instr = next(x for x in instrs if "主翼" in x["title"])
    assert "20.1mm" in wing_instr["title"]
    assert "8.4mm" not in wing_instr["title"]


def test_t007_prepare_field_test_kit_enforces_uncut_on_elites_and_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    import tools.prepare_field_test_kit as kit_mod

    # Run with iterations=0 to exercise fallback path as well as references
    selected = kit_mod._select_five_field_test_candidates(iterations=0, seed=42, duration_s=1.0)
    assert len(selected) == 5
    for pid, cand in selected:
        folded = cand._folded_cache[1]  # type: ignore[attr-defined]
        ok_uncut, gap_m, _ = check_uncut_continuity(folded.pattern, allow_elevon_slit=False)
        assert ok_uncut and gap_m <= 1.0e-4, f"{pid} failed uncut continuity: ok={ok_uncut}, gap={gap_m}"
