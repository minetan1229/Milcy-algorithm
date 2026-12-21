#!/usr/bin/env python3
"""A4 Printable Origami Aircraft Sheet & Folding Manual Generator.

Generates high-resolution (300 DPI) printable A4 images (PNG), vector sheets (SVG),
and 2-page 1:1 duplex PDF sheets (front + back) for origami aircraft designs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools._a4_geometry import (
    PreparedA4Sheet,
    VALID_FLIP_EDGES,
    build_folding_instructions as build_folding_instructions,
    build_tuning_tip_text as _build_tuning_tip_text,
    clip_nose_crease_segment as _clip_nose_crease_segment,
    format_benchmark_subtitle as _format_benchmark_subtitle,
    prepare_a4_sheet,
    transform_creases_for_back_side as transform_creases_for_back_side,
    transform_point_for_back_side as transform_point_for_back_side,
)
from tools._a4_renderer import (
    HAS_MATPLOTLIB as HAS_MATPLOTLIB,
    render_fullsize_figure,
    render_manual_figure,
    render_preview_figure,
    save_duplex_pdf,
    save_figure,
    setup_japanese_font as setup_japanese_font,
)
from tools._crease_style import (
    _build_dynamic_badge_map as _build_dynamic_badge_map,
    _resolve_step_crease_style as _resolve_step_crease_style,
    resolve_canonical_crease_style as resolve_canonical_crease_style,
)

__all__ = [
    "HAS_MATPLOTLIB",
    "PAGE1_FOOTER_TEXT",
    "PAGE1_TITLE_TEXT",
    "_build_dynamic_badge_map",
    "_build_tuning_tip_text",
    "_clip_nose_crease_segment",
    "_format_benchmark_subtitle",
    "_resolve_step_crease_style",
    "build_folding_instructions",
    "load_candidate_data",
    "main",
    "render_a4_duplex_pdf",
    "render_a4_max_fullsize_back_sheet",
    "render_a4_max_fullsize_sheet",
    "render_a4_printable_sheet",
    "render_a4_step_manual",
    "resolve_canonical_crease_style",
    "setup_japanese_font",
    "transform_creases_for_back_side",
    "transform_point_for_back_side",
]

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
    *,
    duplex: bool = False,
    flip_edge: str = "long",
    export_duplex_pdf: bool = False,
) -> Path:
    """Generate high-resolution printable A4 paper airplane folding template."""
    sheet = prepare_a4_sheet(cand_data, warn_strict_v2=True)
    footer_text = PAGE1_FOOTER_TEXT
    if duplex or export_duplex_pdf:
        flip_label = "長辺とじ" if str(flip_edge).strip().lower() == "long" else "短辺とじ"
        footer_text = (
            f"{PAGE1_FOOTER_TEXT} 両面印刷は *_duplex_a4.pdf（100%等倍・{flip_label}）を使用してください。"
        )

    fig = render_preview_figure(
        sheet,
        title_text=PAGE1_TITLE_TEXT,
        footer_text=footer_text,
        dpi=dpi,
    )
    save_figure(fig, out_path, dpi=dpi)
    print(f"[+] Successfully exported printable A4 sheet (Page 1): {out_path.resolve()}")

    full_path = out_path.parent / f"{out_path.stem}_max_fullsize.png"
    render_a4_max_fullsize_sheet(
        sheet.cand_data,
        full_path,
        dpi=dpi,
        show_registration=duplex,
        _prepared=sheet,
    )

    if duplex:
        back_path = out_path.parent / f"{out_path.stem}_max_fullsize_back.png"
        render_a4_max_fullsize_back_sheet(
            sheet.cand_data,
            back_path,
            flip_edge=flip_edge,
            dpi=dpi,
            show_registration=True,
            _prepared=sheet,
        )

    if duplex or export_duplex_pdf:
        pdf_path = out_path.parent / f"{out_path.stem}_duplex_a4.pdf"
        render_a4_duplex_pdf(
            sheet.cand_data,
            pdf_path,
            flip_edge=flip_edge,
            dpi=dpi,
            _prepared=sheet,
        )

    if include_manual_page:
        guide_path = out_path.parent / f"{out_path.stem}_manual.png"
        render_a4_step_manual(sheet.compiled_dict, list(sheet.instructions), guide_path, dpi=dpi)

    return out_path


def render_a4_max_fullsize_sheet(
    cand_data: Dict[str, Any],
    out_path: Path,
    dpi: int = 300,
    *,
    show_registration: bool = False,
    _prepared: Optional[PreparedA4Sheet] = None,
) -> Path:
    """Generate 100% full-bleed maximal A4 paper aircraft sheet (exact 210mm x 297mm canvas)."""
    sheet = _prepared if _prepared is not None else prepare_a4_sheet(cand_data, warn_strict_v2=True)
    fig = render_fullsize_figure(sheet, dpi=dpi, side="front", show_registration=show_registration)
    save_figure(fig, out_path, dpi=dpi)
    print(f"[+] Successfully exported full-bleed A4 max size sheet: {out_path.resolve()}")
    return out_path


def render_a4_max_fullsize_back_sheet(
    cand_data: Dict[str, Any],
    out_path: Path,
    *,
    flip_edge: str = "long",
    dpi: int = 300,
    show_registration: bool = True,
    _prepared: Optional[PreparedA4Sheet] = None,
) -> Path:
    """Generate mirrored 100% full-bleed A4 back-side sheet with inverted mountain/valley polarity."""
    sheet = _prepared if _prepared is not None else prepare_a4_sheet(cand_data, warn_strict_v2=True)
    fig = render_fullsize_figure(
        sheet,
        dpi=dpi,
        side="back",
        flip_edge=flip_edge,
        show_registration=show_registration,
    )
    save_figure(fig, out_path, dpi=dpi)
    print(f"[+] Successfully exported full-bleed A4 back-side sheet ({flip_edge}): {out_path.resolve()}")
    return out_path


def render_a4_duplex_pdf(
    cand_data: Dict[str, Any],
    out_path: Path,
    *,
    flip_edge: str = "long",
    dpi: int = 300,
    _prepared: Optional[PreparedA4Sheet] = None,
) -> Path:
    """Generate a 2-page 1:1 A4 duplex PDF (Page 1: Front, Page 2: Back)."""
    sheet = _prepared if _prepared is not None else prepare_a4_sheet(cand_data, warn_strict_v2=True)
    save_duplex_pdf(sheet, out_path, flip_edge=flip_edge, dpi=dpi)
    print(f"[+] Successfully exported 2-page A4 duplex PDF ({flip_edge}): {out_path.resolve()}")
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


def main(argv: Optional[Sequence[str]] = None) -> int:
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
    parser.add_argument(
        "--duplex",
        action="store_true",
        help="Export mirrored back-side PNG (*_max_fullsize_back.png) and 2-page 1:1 duplex PDF (*_duplex_a4.pdf)",
    )
    parser.add_argument(
        "--duplex-pdf",
        action="store_true",
        help="Export 2-page 1:1 A4 duplex PDF (*_duplex_a4.pdf)",
    )
    parser.add_argument(
        "--flip-edge",
        type=str,
        choices=VALID_FLIP_EDGES,
        default="long",
        help="Duplex printer flip orientation: 'long' (long-edge / portrait standard) or 'short' (short-edge)",
    )
    args = parser.parse_args(argv)

    json_path = Path(args.json)
    out_path = Path(args.out)

    if not json_path.exists():
        print(f"[!] Error: JSON file {json_path} not found.")
        return 1

    cand_data = load_candidate_data(json_path)
    render_a4_printable_sheet(
        cand_data,
        out_path,
        include_manual_page=True,
        dpi=args.dpi,
        duplex=args.duplex,
        flip_edge=args.flip_edge,
        export_duplex_pdf=args.duplex_pdf,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
