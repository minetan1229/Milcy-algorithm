#!/usr/bin/env python3
"""A4 Printable Origami Aircraft Sheet & Folding Manual Generator.

Generates high-resolution (300 DPI) printable A4 images (PNG) and vector sheets (SVG)
for origami aircraft designs produced by the milcy optimization loop.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools._a4_geometry import (
    PreparedA4Sheet,
    build_folding_instructions as build_folding_instructions,
    build_tuning_tip_text as _build_tuning_tip_text,
    clip_nose_crease_segment as _clip_nose_crease_segment,
    clip_segment_below_collar as _clip_segment_below_collar,
    format_benchmark_subtitle as _format_benchmark_subtitle,
    is_finite_real_number as _is_finite_real_number,
    prepare_a4_sheet,
)
from tools._a4_renderer import (
    HAS_MATPLOTLIB as HAS_MATPLOTLIB,
    render_fullsize_figure,
    render_manual_figure,
    render_preview_figure,
    save_figure,
    setup_japanese_font as setup_japanese_font,
)
from tools._crease_style import (
    _build_dynamic_badge_map as _build_dynamic_badge_map,
    _resolve_step_crease_style as _resolve_step_crease_style,
    resolve_canonical_crease_style as resolve_canonical_crease_style,
)

PAGE1_TITLE_TEXT = "milcy A4 折り図テンプレート（84%縮小・参照用プレビュー）"
PAGE1_FOOTER_TEXT = (
    "※本シートは参照用プレビュー（84%縮小表示）です。"
    "実機製作・1:1 原寸印刷は併出力される *_max_fullsize.png を等倍（倍率100%・フチなし）で印刷してください。"
)


def load_candidate_data(json_path: Path) -> Dict[str, Any]:
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def render_a4_printable_sheet(
    cand_data: Dict[str, Any],
    out_path: Path,
    include_manual_page: bool = True,
    dpi: int = 300,
) -> Path:
    """Generate high-resolution printable A4 paper airplane folding template."""
    sheet = prepare_a4_sheet(cand_data, warn_strict_v2=True)

    fig = render_preview_figure(
        sheet,
        title_text=PAGE1_TITLE_TEXT,
        footer_text=PAGE1_FOOTER_TEXT,
        dpi=dpi,
    )
    save_figure(fig, out_path, dpi=dpi)
    print(f"[+] Successfully exported printable A4 sheet (Page 1): {out_path.resolve()}")

    full_path = out_path.parent / f"{out_path.stem}_max_fullsize.png"
    render_a4_max_fullsize_sheet(sheet.cand_data, full_path, dpi=dpi, _prepared=sheet)

    if include_manual_page:
        guide_path = out_path.parent / f"{out_path.stem}_manual.png"
        render_a4_step_manual(sheet.compiled_dict, list(sheet.instructions), guide_path, dpi=dpi)

    return out_path


def render_a4_max_fullsize_sheet(
    cand_data: Dict[str, Any],
    out_path: Path,
    dpi: int = 300,
    *,
    _prepared: Optional[PreparedA4Sheet] = None,
) -> Path:
    """Generate 100% full-bleed maximal A4 paper aircraft sheet (exact 210mm x 297mm canvas)."""
    sheet = _prepared if _prepared is not None else prepare_a4_sheet(cand_data, warn_strict_v2=True)
    fig = render_fullsize_figure(sheet, dpi=dpi)
    save_figure(fig, out_path, dpi=dpi)
    print(f"[+] Successfully exported full-bleed A4 max size sheet: {out_path.resolve()}")
    return out_path


def render_a4_step_manual(
    cand_data: Dict[str, Any],
    instructions: List[Dict[str, str]],
    out_path: Path,
    dpi: int = 300,
) -> Path:
    """Generate accompanying A4 page with detailed step-by-step illustrated manual."""
    fig = render_manual_figure(cand_data, instructions, dpi=dpi)
    save_figure(fig, out_path, dpi=dpi)
    print(f"[+] Successfully exported step-by-step manual (Page 2): {out_path.resolve()}")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="A4 Printable Origami Template & Manual Generator")
    parser.add_argument(
        "--json",
        type=str,
        default="output/milcy/summary.json",
        help="Path to candidate JSON file",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="output/milcy/printable_a4_pattern.png",
        help="Path to save output A4 sheet PNG",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Print resolution DPI (default: 300 for crisp printing)",
    )
    args = parser.parse_args()

    json_path = Path(args.json)
    out_path = Path(args.out)

    if not json_path.exists():
        print(f"[!] Error: JSON file {json_path} not found.")
        return 1

    cand_data = load_candidate_data(json_path)
    render_a4_printable_sheet(cand_data, out_path, include_manual_page=True, dpi=args.dpi)
    return 0


if __name__ == "__main__":
    sys.exit(main())
