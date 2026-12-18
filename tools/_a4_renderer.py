"""Matplotlib rendering helpers for A4 preview, 1:1 full-size front/back sheets, duplex PDF, and manuals."""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

from milcy.interfaces import ParametricOrigamiConfig
from tools._a4_geometry import (
    A4_HEIGHT_IN,
    A4_HEIGHT_MM,
    A4_WIDTH_IN,
    A4_WIDTH_MM,
    CreaseSegment,
    PreparedA4Sheet,
    back_keel_offset_u,
    build_tuning_tip_text,
    format_benchmark_subtitle,
    transform_creases_for_back_side,
    transform_point_for_back_side,
    validate_flip_edge,
)

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.backends.backend_pdf import Name, PdfFile, PdfPages

    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

_PREFERRED_JP_FONTS: Tuple[str, ...] = (
    "Yu Gothic",
    "Meiryo",
    "Noto Sans CJK JP",
    "IPAGothic",
    "TakaoGothic",
    "MS Gothic",
    "BIZ UDGothic",
    "TakaoPGothic",
)
_SELECTED_JP_FONT: str | None = None
_FONT_LOOKUP_DONE = False


def setup_japanese_font() -> None:
    global _SELECTED_JP_FONT, _FONT_LOOKUP_DONE
    if not HAS_MATPLOTLIB:
        return
    if not _FONT_LOOKUP_DONE:
        available_fonts = {f.name for f in font_manager.fontManager.ttflist}
        for font_name in _PREFERRED_JP_FONTS:
            if font_name in available_fonts:
                _SELECTED_JP_FONT = font_name
                break
        _FONT_LOOKUP_DONE = True
    if _SELECTED_JP_FONT is not None:
        current = list(matplotlib.rcParams.get("font.sans-serif", []))
        if not current or current[0] != _SELECTED_JP_FONT:
            matplotlib.rcParams["font.sans-serif"] = [_SELECTED_JP_FONT] + [f for f in current if f != _SELECTED_JP_FONT]
        matplotlib.rcParams["font.family"] = "sans-serif"
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams["pdf.fonttype"] = 42


def _require_matplotlib(dpi: int) -> None:
    if not HAS_MATPLOTLIB:
        raise RuntimeError("matplotlib is required to render printable A4 sheets")
    if dpi <= 0:
        raise ValueError(f"dpi must be positive, got {dpi}")
    setup_japanese_font()


def _badge_position(
    mx: float,
    my: float,
    *,
    off_x_mag: float,
    off_y_mag: float,
    keel_u: float,
) -> Tuple[float, float]:
    if mx < 0.05:
        off_x = off_x_mag
    elif mx > 0.95:
        off_x = -off_x_mag
    else:
        off_x = off_x_mag if mx < keel_u else -off_x_mag

    if my > 0.94:
        off_y = -off_y_mag
    elif my < 0.06:
        off_y = off_y_mag
    else:
        off_y = off_y_mag if my > 0.5 else -off_y_mag

    bx = max(0.035, min(0.965, mx + off_x))
    by = max(0.035, min(0.965, my + off_y))
    return bx, by


def draw_creases_on_axes(
    ax: Any,
    creases: Sequence[CreaseSegment],
    *,
    variant: str = "fullsize",
    keel_u: float = 0.5,
) -> None:
    if variant not in ("fullsize", "preview"):
        raise ValueError(f"Unsupported variant={variant!r}; expected 'fullsize' or 'preview'")
    is_full = variant == "fullsize"
    off_x_mag = 0.02 if is_full else 0.022
    off_y_mag = 0.012 if is_full else 0.015
    badge_fontsize = 9.5 if is_full else 9.0
    badge_pad = 0.28 if is_full else 0.25
    badge_alpha = 0.92 if is_full else 0.95

    for seg in creases:
        (x0, y0), (x1, y1) = seg.p0, seg.p1
        if seg.is_elevon:
            color = "#059669" if not seg.is_gusset else "#0d9488"
            ls = (0, (6, 2)) if seg.is_mountain else (0, (1.5, 2.5))
            if is_full:
                lw = 2.0 if not seg.is_gusset else 1.6
            else:
                lw = 1.8 if not seg.is_gusset else 1.5
        else:
            color = "#dc2626" if seg.is_mountain else "#2563eb"
            if is_full:
                ls = (0, (8, 5)) if seg.is_mountain else (0, (4, 3, 1, 3))
                lw = 2.4 if seg.is_primary else 1.8
            else:
                ls = (0, (6, 4)) if seg.is_mountain else (0, (3, 2, 1, 2))
                lw = 2.2 if seg.is_primary else 1.6

        ax.plot([x0, x1], [y0, y1], color=color, linestyle=ls, linewidth=lw, zorder=3)

        if seg.badge:
            bx, by = _badge_position(
                0.5 * (x0 + x1),
                0.5 * (y0 + y1),
                off_x_mag=off_x_mag,
                off_y_mag=off_y_mag,
                keel_u=keel_u,
            )
            ax.text(
                bx,
                by,
                seg.badge,
                color="#ffffff",
                fontsize=badge_fontsize,
                fontweight="bold",
                ha="center",
                va="center",
                bbox=dict(boxstyle=f"circle,pad={badge_pad}", facecolor=color, edgecolor="none", alpha=badge_alpha),
                zorder=5,
            )


def _scale_bar_endpoints(*, side: str, flip_edge: str) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    bar_u = 8.0 / A4_WIDTH_MM
    bar_v0 = 0.15
    bar_v1 = bar_v0 + (50.0 / A4_HEIGHT_MM)
    p0 = (bar_u, bar_v0)
    p1 = (bar_u, bar_v1)
    if side == "back":
        p0 = transform_point_for_back_side(p0, flip_edge=flip_edge)
        p1 = transform_point_for_back_side(p1, flip_edge=flip_edge)
    v_lo, v_hi = sorted((p0[1], p1[1]))
    return (p0[0], v_lo), (p0[0], v_hi)


def _draw_registration_marks(ax: Any, *, side: str, flip_edge: str) -> None:
    margin_u = 8.0 / A4_WIDTH_MM
    margin_v = 8.0 / A4_HEIGHT_MM
    arm_u = 2.5 / A4_WIDTH_MM
    arm_v = 2.5 / A4_HEIGHT_MM

    for cu in (margin_u, 1.0 - margin_u):
        for cv in (margin_v, 1.0 - margin_v):
            ax.plot([cu - arm_u, cu + arm_u], [cv, cv], color="#475569", linewidth=0.9, zorder=4)
            ax.plot([cu, cu], [cv - arm_v, cv + arm_v], color="#475569", linewidth=0.9, zorder=4)

    (u_bar, v0), (_, v1) = _scale_bar_endpoints(side=side, flip_edge=flip_edge)
    tick_u = 1.5 / A4_WIDTH_MM
    ax.plot([u_bar, u_bar], [v0, v1], color="#334155", linewidth=1.2, zorder=6)
    ax.plot([u_bar - tick_u, u_bar + tick_u], [v0, v0], color="#334155", linewidth=1.2, zorder=6)
    ax.plot([u_bar - tick_u, u_bar + tick_u], [v1, v1], color="#334155", linewidth=1.2, zorder=6)
    label_u = u_bar + (3.2 / A4_WIDTH_MM) if u_bar < 0.5 else u_bar - (3.2 / A4_WIDTH_MM)
    ha_align = "left" if u_bar < 0.5 else "right"
    ax.text(
        label_u,
        0.5 * (v0 + v1),
        "50 mm (100%確認)",
        fontsize=6.8,
        fontweight="bold",
        color="#334155",
        ha=ha_align,
        va="center",
        rotation=90,
        zorder=6,
    )


def render_preview_figure(
    sheet: PreparedA4Sheet,
    *,
    title_text: str,
    footer_text: str,
    dpi: int = 300,
) -> Any:
    _require_matplotlib(dpi)
    subtitle_text = format_benchmark_subtitle(sheet.candidate_id, sheet.cand_data)

    fig = plt.figure(figsize=(A4_WIDTH_IN, A4_HEIGHT_IN), dpi=dpi)
    try:
        margin_x = 0.08
        pw = 1.0 - 2 * margin_x
        ph = pw
        margin_bottom = 0.06
        ax = fig.add_axes([margin_x, margin_bottom, pw, ph])

        sheet_rect = patches.Rectangle(
            (0, 0),
            1,
            1,
            linewidth=2.5,
            edgecolor="#1e293b",
            facecolor="#fcfbf7",
            linestyle="-",
            zorder=1,
        )
        ax.add_patch(sheet_rect)

        for xs, ys in (([0, 1], [0, 0]), ([0, 1], [1, 1]), ([0, 0], [0, 1]), ([1, 1], [0, 1])):
            ax.plot(xs, ys, color="#94a3b8", linestyle=":", linewidth=1)

        draw_creases_on_axes(ax, sheet.creases, variant="preview", keel_u=sheet.keel_offset_u)

        fig.text(0.5, 0.955, title_text, fontsize=15, fontweight="bold", ha="center", color="#0f172a")
        fig.text(0.5, 0.932, subtitle_text, fontsize=9, ha="center", color="#475569")

        legend_box = dict(boxstyle="round,pad=0.5", facecolor="#ffffff", edgecolor="#cbd5e1", linewidth=1.2)
        ax.text(
            0.5,
            0.04,
            "【線の見方】  赤の破線 ( - - - ) : 山折り (Mountain Fold)    ／    青の一点鎖線 ( - · - · ) : 谷折り (Valley Fold)\n"
            "丸番号バッジ（① → ② → ...）と併出力される Page 2 折り手順マニュアルに従って順に折ってください。",
            fontsize=8.5,
            ha="center",
            va="center",
            color="#1e293b",
            fontweight="bold",
            bbox=legend_box,
            zorder=6,
        )

        ax.annotate(
            "▲ 機首先端（前）",
            xy=(0.5, 0.985),
            xytext=(0.5, 0.94),
            arrowprops=dict(facecolor="#0284c7", edgecolor="none", width=2, headwidth=7),
            fontsize=9,
            fontweight="bold",
            color="#0284c7",
            ha="center",
            zorder=6,
        )
        ax.text(0.5, 0.012, "▼ 翼後縁（後ろ端）", fontsize=8.5, fontweight="bold", color="#64748b", ha="center", zorder=6)

        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.axis("off")

        fig.text(0.5, 0.025, footer_text, fontsize=8, ha="center", color="#64748b")
        return fig
    except Exception:
        plt.close(fig)
        raise


def render_fullsize_figure(
    sheet: PreparedA4Sheet,
    *,
    dpi: int = 300,
    side: str = "front",
    flip_edge: str = "long",
    show_registration: bool = False,
) -> Any:
    _require_matplotlib(dpi)
    if side not in ("front", "back"):
        raise ValueError(f"Unsupported side={side!r}; expected 'front' or 'back'")
    mode = validate_flip_edge(flip_edge)

    if side == "back":
        active_creases = transform_creases_for_back_side(sheet.creases, flip_edge=mode)
        active_keel_u = back_keel_offset_u(sheet.keel_offset_u, flip_edge=mode)
    else:
        active_creases = sheet.creases
        active_keel_u = sheet.keel_offset_u

    has_elevon = any(seg.is_elevon for seg in active_creases)
    elevon_note = " / 緑破線:後縁山・緑点線:後縁谷" if has_elevon else ""

    fig = plt.figure(figsize=(A4_WIDTH_IN, A4_HEIGHT_IN), dpi=dpi)
    try:
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.axis("off")

        ax.fill([0, 1, 1, 0], [0, 0, 1, 1], color="#ffffff", zorder=1)
        ax.plot([0, 1, 1, 0, 0], [0, 0, 1, 1, 0], color="#94a3b8", linestyle="-", linewidth=1.5, zorder=2)

        draw_creases_on_axes(ax, active_creases, variant="fullsize", keel_u=active_keel_u)

        if show_registration:
            _draw_registration_marks(ax, side=side, flip_edge=mode)

        nose_box = dict(boxstyle="round,pad=0.2", facecolor="#f0f9ff", edgecolor="#bae6fd", alpha=0.85)
        tail_box = dict(boxstyle="round,pad=0.2", facecolor="#f8fafc", edgecolor="#e2e8f0", alpha=0.85)
        top_v = (1.0 - 6.5 / A4_HEIGHT_MM) if show_registration else 0.988
        bottom_v = (6.5 / A4_HEIGHT_MM) if show_registration else 0.012

        if side == "front":
            top_text = "▲ 機首先端 (NOSE) | 表面 (FRONT)" if show_registration else "▲ 機首先端 (NOSE)"
            bottom_text = (
                f"▼ 翼後縁 (TRAILING EDGE) | 原寸A4 表面 (赤:山 / 青:谷{elevon_note})"
                if show_registration
                else f"▼ 翼後縁 (TRAILING EDGE) | 最大A4原寸 (赤:山折り / 青:谷折り{elevon_note})"
            )
            top_color, top_box = "#0284c7", nose_box
            bottom_color, bottom_box = "#64748b", tail_box
        elif mode == "long":
            top_text = "▲ 機首先端 (NOSE) | 裏面 (BACK・長辺とじ反転)"
            bottom_text = f"▼ 翼後縁 (TRAILING EDGE) | 原寸A4 裏面 (赤:山 / 青:谷{elevon_note}・極性反転済)"
            top_color, top_box = "#0284c7", nose_box
            bottom_color, bottom_box = "#64748b", tail_box
        else:
            top_text = f"▲ 翼後縁 (TRAILING EDGE) | 原寸A4 裏面 (赤:山 / 青:谷{elevon_note}・極性反転済)"
            bottom_text = "▼ 機首先端 (NOSE) | 裏面 (BACK・短辺とじ反転)"
            top_color, top_box = "#64748b", tail_box
            bottom_color, bottom_box = "#0284c7", nose_box

        ax.text(
            0.5,
            top_v,
            top_text,
            fontsize=8.0,
            fontweight="bold",
            color=top_color,
            ha="center",
            va="top",
            bbox=top_box,
            zorder=6,
        )
        ax.text(
            0.5,
            bottom_v,
            bottom_text,
            fontsize=7.4,
            fontweight="bold",
            color=bottom_color,
            ha="center",
            va="bottom",
            bbox=bottom_box,
            zorder=6,
        )
        return fig
    except Exception:
        plt.close(fig)
        raise


class _DuplexPdfFile(PdfFile):
    def __init__(self, filename: Any, *, duplex_name: str, metadata: Any = None) -> None:
        self._duplex_name = duplex_name
        super().__init__(filename, metadata=metadata)

    def writeObject(self, object: Any, contents: Any) -> None:
        if object is getattr(self, "rootObject", None) and isinstance(contents, dict):
            contents = {
                **contents,
                "ViewerPreferences": {
                    "PrintScaling": Name("None"),
                    "Duplex": Name(self._duplex_name),
                },
            }
        super().writeObject(object, contents)


def save_duplex_pdf(
    sheet: PreparedA4Sheet,
    out_path: Path,
    *,
    flip_edge: str = "long",
    dpi: int = 300,
) -> Path:
    """Export a 2-page 1:1 A4 PDF (Page 1: Front, Page 2: Back) with ViewerPreferences for 100% duplex printing."""
    _require_matplotlib(dpi)
    mode = validate_flip_edge(flip_edge)
    duplex_name = "DuplexFlipLongEdge" if mode == "long" else "DuplexFlipShortEdge"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pdf = PdfPages.__new__(PdfPages)
    pdf._file = _DuplexPdfFile(out_path, duplex_name=duplex_name)
    pdf.keep_empty = False
    with pdf:
        for side in ("front", "back"):
            fig = render_fullsize_figure(
                sheet,
                dpi=dpi,
                side=side,
                flip_edge=mode,
                show_registration=True,
            )
            try:
                pdf.savefig(fig, dpi=dpi, facecolor="#ffffff")
            finally:
                plt.close(fig)
    return out_path


def render_manual_figure(
    cand_data: Dict[str, Any],
    instructions: Sequence[Dict[str, str]],
    *,
    dpi: int = 300,
) -> Any:
    _require_matplotlib(dpi)
    cid = cand_data.get("candidate_id", "map-elite-plane")

    fig = plt.figure(figsize=(A4_WIDTH_IN, A4_HEIGHT_IN), dpi=dpi)
    try:
        fig.text(
            0.5,
            0.955,
            "A4実践折り方マニュアル & 機体調整ガイド",
            fontsize=16,
            fontweight="bold",
            ha="center",
            color="#0f172a",
        )
        fig.text(
            0.5,
            0.932,
            f"対象機体: {cid}（自律探索MAP-Elites最高ランク個体） | 印刷した型紙を見ながら手順通りに進めてください",
            fontsize=9,
            ha="center",
            color="#475569",
        )

        cols = 2
        card_w = 0.42
        max_card_h = 0.14
        start_x = 0.06
        gap_x = 0.04
        base_gap_y = 0.025

        n_inst = len(instructions)
        n_rows = max(1, (n_inst + cols - 1) // cols)
        top_y = 0.90
        bottom_limit_y = 0.18
        avail_h = top_y - bottom_limit_y
        gap_y = min(base_gap_y, avail_h / max(1, 5 * n_rows))
        eff_card_h = min(max_card_h, (avail_h - max(0, n_rows - 1) * gap_y) / n_rows)
        eff_start_y = top_y - eff_card_h

        for idx, inst in enumerate(instructions):
            col = idx % cols
            row = idx // cols
            cx = start_x + col * (card_w + gap_x)
            cy = eff_start_y - row * (eff_card_h + gap_y)

            ax = fig.add_axes([cx, cy, card_w, eff_card_h])
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis("off")

            is_valley = "谷折り" in inst["type"]
            accent_color = "#2563eb" if is_valley else "#dc2626"
            ax.add_patch(
                patches.FancyBboxPatch(
                    (0, 0),
                    1,
                    1,
                    boxstyle="round,pad=0.03",
                    facecolor="#f8fafc",
                    edgecolor="#cbd5e1",
                    linewidth=1.2,
                    zorder=1,
                )
            )
            ax.add_patch(
                patches.Rectangle(
                    (0.04, 0.72),
                    0.32,
                    0.22,
                    facecolor=accent_color,
                    edgecolor="none",
                    zorder=2,
                )
            )
            ax.text(
                0.20,
                0.83,
                f"Step {inst['step']}",
                color="#ffffff",
                fontweight="bold",
                fontsize=9.5,
                ha="center",
                va="center",
                zorder=3,
            )
            ax.text(
                0.38,
                0.83,
                inst["title"],
                color="#0f172a",
                fontweight="bold",
                fontsize=9.5,
                ha="left",
                va="center",
                zorder=3,
            )
            ax.text(
                0.05,
                0.38,
                textwrap.fill(str(inst["desc"]), width=25),
                color="#334155",
                fontsize=8.0,
                ha="left",
                va="center",
                wrap=True,
                zorder=3,
            )

        tip_ax = fig.add_axes([0.06, 0.04, 0.88, 0.12])
        tip_ax.set_xlim(0, 1)
        tip_ax.set_ylim(0, 1)
        tip_ax.axis("off")
        tip_ax.add_patch(
            patches.FancyBboxPatch(
                (0, 0),
                1,
                1,
                boxstyle="round,pad=0.03",
                facecolor="#eff6ff",
                edgecolor="#38bdf8",
                linewidth=1.5,
                zorder=1,
            )
        )
        tip_ax.text(
            0.03,
            0.80,
            "【機体調整ガイド】滑空テストのための投擲＆微調整ポイント",
            fontsize=10.5,
            fontweight="bold",
            color="#0369a1",
            zorder=2,
        )

        cfg_p2 = ParametricOrigamiConfig.from_dict(cand_data.get("config", {}))
        tip_ax.text(0.03, 0.38, build_tuning_tip_text(cfg_p2.wing.dihedral_deg), fontsize=8.2, color="#0f172a", zorder=2)
        return fig
    except Exception:
        plt.close(fig)
        raise


def save_figure(fig: Any, out_path: Path, *, dpi: int) -> Path:
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=dpi, facecolor="#ffffff")
    finally:
        plt.close(fig)
    return out_path
