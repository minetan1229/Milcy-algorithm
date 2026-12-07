"""BILL-009 regression tests: TO-01 Option B 4-valent vertex rigid gusset elevon folding."""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path

import pytest

from milcy.aero.vlm import VLMSolver
from milcy.interfaces import PURE_A4_SHEET_AREA_M2, ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter, validate_tier0


@pytest.mark.parametrize("has_winglet", [False, True])
@pytest.mark.parametrize("elevon_deg", [-15.0, -5.0, 0.0, 2.0, 5.0, 15.0])
def test_bill009_rigid_4valent_gusset_zero_stretch_area_gap_and_tier0(
    has_winglet: bool, elevon_deg: float
) -> None:
    """Rigid 4-valent gusset preserves A4 area (<= 1e-6 m^2), 0 stretch, 0 gap, and 0 penetrations."""
    adapter = OrigamiAdapter()
    base = ParametricOrigamiConfig()
    cfg = replace(
        base,
        paper_gsm=80.0,
        wing=replace(
            base.wing,
            has_winglet=has_winglet,
            elevon_left_deg=elevon_deg,
            elevon_right_deg=elevon_deg,
        ),
    )
    cand = adapter.compile_candidate(cfg, candidate_id=f"bill009-{has_winglet}-{elevon_deg}")
    folded = cand._folded_cache[1]  # type: ignore[attr-defined]

    # 1. Exact area conservation <= 1e-6 m^2
    area_err = abs(folded.total_area_m2 - PURE_A4_SHEET_AREA_M2)
    assert area_err <= 1.0e-6, f"Area error {area_err:.2e} > 1e-6 m^2"

    # 2. Tier 0 validity and 0 self-intersections
    ok, reasons = validate_tier0(cand)
    assert ok, f"Tier 0 failed: {reasons}"
    assert cand.geometry.penetrations == 0

    # 3. Check gusset triangle edge lengths & zero boundary gap when elevon != 0
    if abs(elevon_deg) > 1.0e-6 and has_winglet:
        recs = getattr(folded.pattern, "_gusset_records", [])
        assert len(recs) == 2
        for rec in recs:
            assert 0.0 < rec["w_m"] < rec["te_len_m"]

        # Verify shared vertices between rotated elevon and gusset triangle (0.000 mm gap)
        for side in ("l", "r"):
            el_pts = [p for f in folded.faces if f.group == f"elevon_{side}" for p in f.poly3d]
            partner_group = f"winglet_{side}" if elevon_deg > 0.0 else f"body_{side}"
            partner_pts = [p for f in folded.faces if f.group == partner_group for p in f.poly3d]
            shared_count = sum(
                1
                for ep in el_pts
                if any(
                    math.sqrt((ep[0] - pp[0]) ** 2 + (ep[1] - pp[1]) ** 2 + (ep[2] - pp[2]) ** 2)
                    <= 1.0e-6
                    for pp in partner_pts
                )
            )
            assert shared_count >= 2, f"Boundary gap on side={side} ({partner_group})"


@pytest.mark.parametrize("has_winglet", [False, True])
def test_bill009_vlm_cm0_positive_for_reflex_elevons(has_winglet: bool) -> None:
    """Positive reflex elevon (+2 deg, +5 deg) produces positive VLM cm0 and monotonic pitch authority."""
    adapter = OrigamiAdapter()
    vlm = VLMSolver()
    cm0_by_el = {}
    for el in (-5.0, 0.0, 2.0, 5.0):
        base = ParametricOrigamiConfig()
        cfg = replace(
            base,
            paper_gsm=80.0,
            wing=replace(
                base.wing,
                has_winglet=has_winglet,
                elevon_left_deg=el,
                elevon_right_deg=el,
            ),
        )
        cand = adapter.compile_candidate(cfg, candidate_id=f"bill009-vlm-{has_winglet}-{el}")
        folded = cand._folded_cache[1]  # type: ignore[attr-defined]
        g = cand.geometry
        polar = vlm.evaluate_mesh(folded.faces, g.cg_m, g.wing_area_m2, g.chord_m, g.wingspan_m)
        cm0_by_el[el] = polar.cm0

    assert cm0_by_el[2.0] > 0.0
    assert cm0_by_el[5.0] > cm0_by_el[2.0] > cm0_by_el[0.0] > cm0_by_el[-5.0]


def test_bill009_shallow_winglet_out_of_bounds_rejected_by_tier0() -> None:
    """Shallow winglet where gusset w > L_wl_te must set _gusset_out_of_bounds and fail validate_tier0."""
    adapter = OrigamiAdapter()
    base = ParametricOrigamiConfig()
    cfg = replace(
        base,
        paper_gsm=80.0,
        wing=replace(
            base.wing,
            has_winglet=True,
            winglet_angle_deg=5.0,
            elevon_left_deg=15.0,
            elevon_right_deg=15.0,
        ),
    )
    cand = adapter.compile_candidate(cfg, candidate_id="bill009-shallow-oob")
    folded = cand._folded_cache[1]  # type: ignore[attr-defined]
    assert getattr(folded.pattern, "_gusset_out_of_bounds", False) is True
    ok, reasons = validate_tier0(cand)
    assert ok is False
    assert any("gusset" in r.lower() for r in reasons), reasons


def test_bill009_printable_a4_renders_4valent_gusset(tmp_path: Path) -> None:
    """generate_printable_a4 renders diagonal 4-valent gusset creases on both Page 1 and Page 1-B."""
    import re
    from tools.generate_printable_a4 import (
        HAS_MATPLOTLIB,
        render_a4_max_fullsize_sheet,
        render_a4_printable_sheet,
    )

    if not HAS_MATPLOTLIB:
        pytest.skip("matplotlib not available")
    path_re = re.compile(
        r'<path d="M ([-0-9.eE]+) ([-0-9.eE]+)\s+L ([-0-9.eE]+) ([-0-9.eE]+)\s*"[^>]*stroke: #059669'
    )
    for el in (5.0, -5.0):
        base = ParametricOrigamiConfig()
        cfg = replace(
            base,
            paper_gsm=80.0,
            wing=replace(base.wing, has_winglet=True, elevon_left_deg=el, elevon_right_deg=el),
        )
        cand_dict = {"candidate_id": f"bill009-print-{el}", "config": cfg.to_dict()}

        out_png = tmp_path / f"a4_gusset_{el:+.0f}.png"
        render_a4_max_fullsize_sheet(cand_dict, out_png, dpi=72)
        assert out_png.exists() and out_png.stat().st_size > 1000

        out_svg = tmp_path / f"a4_page1_{el:+.0f}.svg"
        render_a4_printable_sheet(cand_dict, out_svg, include_manual_page=False, dpi=72)
        assert out_svg.exists()
        svg_text = out_svg.read_text(encoding="utf-8")
        green_segs = [
            (float(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4)))
            for m in path_re.finditer(svg_text)
        ]
        # Left + right each emit 2 diagonal creases (hinge + t_frac gusset) -> 4 diagonal lines, 0 horizontal lines
        assert len(green_segs) >= 4, f"Expected >= 4 green 4-valent gusset lines in Page 1 SVG, got {green_segs}"
        assert all(abs(y1 - y0) > 10.0 and abs(x1 - x0) > 1.0 for x0, y0, x1, y1 in green_segs), (
            f"Found horizontal/degenerate elevon line in Page 1 SVG: {green_segs}"
        )


def test_bill009_cli_12_iter_search_produces_valid_pure_a4_elites(tmp_path: Path) -> None:
    """12-iter search with seed=42 produces surviving pure-A4 80gsm 0g-ballast elites."""
    from milcy.cli import run_pipeline

    result = run_pipeline(
        iterations=12,
        seed=42,
        output_dir=str(tmp_path),
        top_k=3,
        trim_iterations=4,
        bootstrap_count=4,
        mcts_iterations=4,
        device="cpu",
    )
    assert result.get("archive_elites", 0) >= 1
    assert len(result.get("top_results", [])) >= 1
    for elite in result["top_results"]:
        cfg_d = elite["config"]
        assert 78.0 <= float(cfg_d["paper_gsm"]) <= 82.0
        assert abs(float(cfg_d["nose"]["nose_ballast_g"])) <= 1.0e-9
