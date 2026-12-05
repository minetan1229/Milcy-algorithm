#!/usr/bin/env python3
"""A4 Printable Origami Aircraft Sheet & Folding Manual Generator.

Generates high-resolution (300 DPI) printable A4 images (PNG) and vector sheets (SVG)
for origami aircraft designs produced by the milcy optimization loop.

Features:
  1. Full-scale A4 sheet (210mm x 297mm) crease pattern ready for direct printing.
  2. Clear color & stroke conventions:
     - Red dashed line (--): Mountain fold (山折り)
     - Blue dash-dot line (-.-): Valley fold (谷折り)
     - Step sequence badges (①, ②, ③...) with folding angle and target crease.
  3. Integrated practical folding instruction guide on the sheet margins / split page.
  4. Both Full-Sheet Print Mode (Pattern on A4) and 2-Page Manual Mode (Pattern + Step Photos/Diagrams).
"""

from __future__ import annotations

import argparse
import json
import math
import textwrap
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from matplotlib import font_manager
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from milcy.interfaces import (
    ParametricOrigamiConfig,
)
from milcy.origami.adapter import OrigamiAdapter
from tools._crease_style import (
    _build_dynamic_badge_map as _build_dynamic_badge_map,
    _resolve_step_crease_style as _resolve_step_crease_style,
    resolve_canonical_crease_style as resolve_canonical_crease_style,
)

# Setup Japanese Font support for Matplotlib
def setup_japanese_font():
    if not HAS_MATPLOTLIB:
        return
    preferred_fonts = ["Yu Gothic", "Meiryo", "Noto Sans CJK JP", "IPAGothic", "TakaoGothic", "MS Gothic", "BIZ UDGothic", "TakaoPGothic"]
    available_fonts = set(f.name for f in font_manager.fontManager.ttflist)
    for f in preferred_fonts:
        if f in available_fonts:
            matplotlib.rcParams["font.sans-serif"] = [f] + matplotlib.rcParams["font.sans-serif"]
            matplotlib.rcParams["font.family"] = "sans-serif"
            break
    matplotlib.rcParams["axes.unicode_minus"] = False

setup_japanese_font()


def _clip_segment_below_collar(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    collar_pts: Optional[Tuple[Tuple[float, float], Tuple[float, float]]],
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Clip a wing/winglet crease (p0 bottom -> p1 top) at its intersection with the collar leading edge."""
    if collar_pts is None:
        return p0, p1
    (ax, ay), (bx, by) = p0, p1
    (cx, cy), (dx, dy) = collar_pts
    denom = (ax - bx) * (cy - dy) - (ay - by) * (cx - dx)
    if abs(denom) < 1.0e-9:
        return p0, p1
    t = ((ax - cx) * (cy - dy) - (ay - cy) * (cx - dx)) / denom
    if 0.05 < t < 0.995:
        ix = ax + t * (bx - ax)
        iy = ay + t * (by - ay)
        return p0, (ix, iy)
    return p0, p1


def load_candidate_data(json_path: Path) -> Dict[str, Any]:
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_folding_instructions(cand_data: Dict[str, Any]) -> List[Dict[str, str]]:
    metadata = cand_data.get("metadata", {})
    stored_macros = metadata.get("macro_steps")

    config = cand_data.get("config", {}) if "config" in cand_data else cand_data
    geometry = cand_data.get("geometry") or {}
    keel = config.get("keel", {})
    wing = config.get("wing", {})

    keel_depth_ratio = float(keel.get("keel_depth_ratio", 0.08))
    raw_keel_height_m = geometry.get("keel_height_m")
    if raw_keel_height_m is not None and float(raw_keel_height_m) > 0.0:
        keel_mm = round(float(raw_keel_height_m) * 1000.0, 1)
    else:
        keel_mm = round(keel_depth_ratio * 210.0 * 0.5, 1)

    if stored_macros:
        badge_map = {1: "①", 2: "②", 3: "③", 4: "④", 5: "⑤", 6: "⑥", 7: "⑦", 8: "⑧", 9: "⑨", 10: "⑩"}
        instructions = []
        for m in stored_macros:
            s_idx = m.get("step_index", 1)
            b_sym = badge_map.get(s_idx, f"({s_idx})")
            m_name = str(m.get("name", ""))
            is_mtn_step = bool(m.get("mountain", False))
            desc = str(m.get("desc", ""))
            if m_name in ("keel_center_fold", "body_keel_fold"):
                # Physically consistent dart fold: Valley fold along ① tucks ②③ flaps inside keel so wing Mountain fold opens outward
                is_mtn_step = False
                desc = desc.replace("裏返して半分に山折り", "①の線で半分に谷折り（②③を内側に挟む。先に主翼線を軽く予折りすると折りやすい）")
            elif m_name == "winglet_folds":
                is_mtn_step = True
                desc = desc.replace("谷折り立ち上げ", "上向きに立ち上げ（印刷面は山折り）")
            fold_type_str = "山折り (Mountain)" if is_mtn_step else "谷折り (Valley)"
            title = desc.split("（")[0] if "（" in desc else m.get("name", "")
            if m.get("name") == "wing_folds" and "mm" not in desc:
                title = f"{title}（持ち手キール {keel_mm}mm）"
                desc = desc.replace("持ち手キール", f"持ち手キール約{keel_mm}mm", 1) if "持ち手キール" in desc else f"{desc}（持ち手キール {keel_mm}mm）"
            instructions.append({
                "step": b_sym,
                "type": fold_type_str,
                "title": title,
                "desc": desc,
            })
        paper_mode = str(config.get("paper_mode", "clip_ballast"))
        ballast_g = float(config.get("nose", {}).get("nose_ballast_g", 0.0) or 0.0)
        if paper_mode == "pure_a4_80gsm":
            instructions.append({
                "step": "仕様",
                "type": "用紙条件 (Pure A4)",
                "title": "無切断・無バラスト標準A4コピー用紙（80 g/m²）",
                "desc": "クリップ・テープ等の外部重りは不要です。標準A4コピー用紙（80 g/m²）1枚のみで折り上げてください。",
            })
        elif ballast_g > 0.01:
            nose_tip_x = float(geometry.get("nose_tip_x_m", 0.13) or 0.13)
            x_b = max(0.0, nose_tip_x - 0.025)
            offset_mm = max(5.0, (nose_tip_x - x_b) * 1000.0)
            instructions.append({
                "step": "重り",
                "type": "重心調整 (Ballast)",
                "title": f"ノーズバラスト装着（{ballast_g:.2f}g ± 0.10g）",
                "desc": f"機首先端から約{offset_mm:.0f}mm後方の中心線（キール内側）に、{ballast_g:.2f}g（許容誤差 ±0.10g）のクリップまたはテープ重りを左右対称に装着してピッチ静安定を確保します。",
            })
        return instructions

    dihedral = round(wing.get("dihedral_deg", 3.5), 1)
    winglet = round(wing.get("winglet_angle_deg", 45.0), 1)
    elevon = round(0.5 * (float(wing.get("elevon_left_deg", 2.0)) + float(wing.get("elevon_right_deg", wing.get("elevon_left_deg", 2.0)))), 1)

    steps_out = [
        {
            "step": "①",
            "type": "谷折り (Valley)",
            "title": "センターラインの折り目付け",
            "desc": "青の一点鎖線①に沿って用紙を長手方向に半分に谷折りし、中央にしっかり折り目をつけて開きます。",
        },
        {
            "step": "②",
            "type": "谷折り (Valley)",
            "title": "機首斜め三角折り（左右対称）",
            "desc": "用紙上部の左右の角を、青の一点鎖線②に合わせて中央線に向かって手前に三角に谷折りします。",
        },
        {
            "step": "③",
            "type": "谷折り (Valley)",
            "title": "機首サイド襟折り（二重ロック）",
            "desc": "青の一点鎖線③に沿って、両サイドをもう一度中央へ向けて細く手前に谷折りします。",
        },
        {
            "step": "④",
            "type": "山折り (Mountain)",
            "title": "先端ロック折り（重心前方化）",
            "desc": "折られた機首の先端を赤の破線④で内側へ折り返し、ノーズの剛性を高めます。",
        },
        {
            "step": "⑤",
            "type": "山折り (Mountain)",
            "title": "機首補強折り（フラップ固定）",
            "desc": "赤の破線⑤で機首フラップをロックし、飛行時の機首開きを防止します。",
        },
        {
            "step": "胴体",
            "type": "谷折り (Valley)",
            "title": "胴体キール折り（中心線①で谷折り）",
            "desc": "印刷面を内側にして中心線①に沿って半分に谷折りし、機首②③を内側に挟み込みます。",
        },
        {
            "step": "⑥",
            "type": "山折り (Mountain)",
            "title": f"主翼の折り下げ（持ち手キール {keel_mm}mm）",
            "desc": f"下部に深さ約{keel_mm}mmのキール（指の持ち手）を残し、赤の破線⑥で主翼を左右とも外側へ水平に山折りします。",
        },
        {
            "step": "⑦",
            "type": "山折り (Mountain)",
            "title": f"翼端ウィングレット（{winglet}° 立ち上げ）",
            "desc": f"主翼外側の赤破線⑦で、両端を斜め上約{winglet}度へ立ち上げます（印刷面から山折り）。",
        },
        {
            "step": "⑧ & ⑨",
            "type": "山折り (Mountain)" if elevon >= 0.0 else "谷折り (Valley)",
            "title": f"エレボントリム（仕上げ反り {elevon}°）",
            "desc": f"ハサミは使わず、主翼後縁の緑点線（連続カール帯）を指先で中央が約{elevon}度{'上向き' if elevon >= 0.0 else '下向き'}になるよう滑らかに反らせます（翼根・ウィングレット境界は反り0mmで連続）。",
        },
        {
            "step": "調整",
            "type": "姿勢確認",
            "title": f"上反角確認（浅いV字 {dihedral}°）",
            "desc": f"正面から見て主翼が水平より約{dihedral}度だけ持ち上がったV字形状になっていることを確認して完成！",
        },
    ]
    ballast_g = float(config.get("nose", {}).get("nose_ballast_g", 0.0) or 0.0)
    if ballast_g > 0.01:
        nose_tip_x = float(geometry.get("nose_tip_x_m", 0.13) or 0.13)
        x_b = max(0.0, nose_tip_x - 0.025)
        offset_mm = max(5.0, (nose_tip_x - x_b) * 1000.0)
        steps_out.append({
            "step": "重り",
            "type": "重心調整 (Ballast)",
            "title": f"ノーズバラスト装着（{ballast_g:.2f}g）",
            "desc": f"機首先端から約{offset_mm:.0f}mm後方の中心線（キール内側）に、{ballast_g:.2f}gのクリップまたはテープ重りを左右対称に装着してピッチ静安定を確保します。",
        })
    return steps_out



A4_WIDTH_MM: float = 210.0
A4_HEIGHT_MM: float = 297.0
A4_WIDTH_IN: float = A4_WIDTH_MM / 25.4
A4_HEIGHT_IN: float = A4_HEIGHT_MM / 25.4


def extract_unfolded_crease_segments(
    pattern: Any,
    genome: Any = None,
) -> List[Tuple[str, Tuple[float, float], Tuple[float, float]]]:
    """Extract exact flat-sheet UV crease segments directly from 3D compiled CreaseLinks via rot^T(p - trans)."""
    from milcy.origami.compiler import SHEET_LENGTH_M, SHEET_WIDTH_M

    key_to_label: Dict[str, str] = {}
    if genome is not None and hasattr(genome, "steps"):
        for idx_s, st in enumerate(genome.steps):
            step_idx = int(getattr(st, "step_index", idx_s + 1))
            lbl = str(getattr(st, "label", f"step{step_idx:02d}"))
            key_to_label[f"step{step_idx:02d}"] = lbl
            key_to_label[f"step{idx_s + 1:02d}"] = lbl
            key_to_label[f"step{step_idx}"] = lbl
            key_to_label[lbl] = lbl
    for cr in getattr(pattern, "creases", ()):
        if getattr(cr, "set_group", None):
            key_to_label.setdefault(str(cr.key), str(cr.set_group))

    raw: List[Tuple[str, Tuple[float, float], Tuple[float, float]]] = []
    seen: set[Tuple[str, int, int, int, int]] = set()
    for face in getattr(pattern, "faces", ()):
        rot = getattr(face, "rot", None)
        trans = getattr(face, "trans", None)
        if rot is None or trans is None:
            continue
        for lk in getattr(face, "links", ()):
            p0, p1 = lk.a, lk.b
            x0_f = rot[0][0] * (p0[0] - trans[0]) + rot[1][0] * (p0[1] - trans[1]) + rot[2][0] * (p0[2] - trans[2])
            z0_f = rot[0][2] * (p0[0] - trans[0]) + rot[1][2] * (p0[1] - trans[1]) + rot[2][2] * (p0[2] - trans[2])
            x1_f = rot[0][0] * (p1[0] - trans[0]) + rot[1][0] * (p1[1] - trans[1]) + rot[2][0] * (p1[2] - trans[2])
            z1_f = rot[0][2] * (p1[0] - trans[0]) + rot[1][2] * (p1[1] - trans[1]) + rot[2][2] * (p1[2] - trans[2])
            u0 = z0_f / SHEET_WIDTH_M + 0.5
            v0 = x0_f / SHEET_LENGTH_M + 0.5
            u1 = z1_f / SHEET_WIDTH_M + 0.5
            v1 = x1_f / SHEET_LENGTH_M + 0.5
            if math.hypot((u1 - u0) * SHEET_WIDTH_M, (v1 - v0) * SHEET_LENGTH_M) < 1.0e-3:
                continue
            a = (max(0.0, min(1.0, float(u0))), max(0.0, min(1.0, float(v0))))
            b = (max(0.0, min(1.0, float(u1))), max(0.0, min(1.0, float(v1))))
            if (b[0], b[1]) < (a[0], a[1]):
                a, b = b, a
            lbl_out = key_to_label.get(str(lk.key), str(lk.key))
            sig = (lbl_out, round(a[0] * 2000), round(a[1] * 2000), round(b[0] * 2000), round(b[1] * 2000))
            if sig in seen:
                continue
            seen.add(sig)
            raw.append((lbl_out, a, b))
    return raw


def _draw_calibration_bar_100mm(ax: Any, y_u: float = 0.075) -> None:
    """Draw an exact 100.0 mm horizontal calibration scale bar on a 1:1 A4 [0,1]^2 axes."""
    x_start = 0.05
    x_end = x_start + (100.0 / A4_WIDTH_MM)
    ax.plot([x_start, x_end], [y_u, y_u], color="#0f172a", linewidth=2.2, zorder=7)
    for tick_mm in (0.0, 50.0, 100.0):
        tx = x_start + (tick_mm / A4_WIDTH_MM)
        ax.plot([tx, tx], [y_u - 0.006, y_u + 0.006], color="#0f172a", linewidth=1.6, zorder=7)
    ax.text(
        0.5 * (x_start + x_end),
        y_u + 0.009,
        "100 mm 校正スケール (1:1 等倍確認)",
        fontsize=7.5,
        fontweight="bold",
        color="#0f172a",
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="#ffffff", edgecolor="#cbd5e1", alpha=0.9),
        zorder=7,
    )


def _draw_unfolded_creases_on_axes(
    ax: Any,
    cand: Any,
    cfg: ParametricOrigamiConfig,
    badge_map: Dict[str, str],
    lw_scale: float = 1.0,
) -> None:
    """Draw exact 3D-unfolded crease segments from _compile_pattern onto 1:1 A4 [0,1]^2 axes."""
    genome = cand.raw_genome
    step_by_key = {str(st.label).lower(): st for st in genome.steps}
    folded_cache = getattr(cand, "_folded_cache", None)
    pattern = folded_cache[1].pattern if (isinstance(folded_cache, tuple) and len(folded_cache) == 2 and hasattr(folded_cache[1], "pattern")) else None
    unfolded_segs = extract_unfolded_crease_segments(pattern, genome=genome) if pattern is not None else []

    if unfolded_segs:
        # Group segments by crease_key so badges are placed once per crease at its longest segment midpoint
        by_key: Dict[str, List[Tuple[Tuple[float, float], Tuple[float, float]]]] = {}
        for ckey, p0, p1 in unfolded_segs:
            by_key.setdefault(ckey, []).append((p0, p1))
        for ckey, segs in by_key.items():
            slabel = ckey.lower()
            st = step_by_key.get(slabel)
            step_mtn = bool(st.mountain) if st is not None else True
            is_mtn, badge_num, _ = _resolve_step_crease_style(ckey, step_mtn, cfg.wing, badge_map=badge_map)
            if "elevon" in slabel:
                color = "#059669"
                ls: Any = (0, (2, 2))
                lw = 1.8 * lw_scale
            else:
                color = "#dc2626" if is_mtn else "#2563eb"
                ls = (0, (6, 4)) if is_mtn else (0, (3, 2, 1, 2))
                lw = (2.2 if ("body" in slabel or "wing" in slabel or "corner" in slabel) else 1.6) * lw_scale
            longest_seg = max(segs, key=lambda ab: math.hypot(ab[1][0] - ab[0][0], ab[1][1] - ab[0][1]))
            for p0, p1 in segs:
                ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=color, linestyle=ls, linewidth=lw, zorder=3)
            if badge_num:
                mx = 0.5 * (longest_seg[0][0] + longest_seg[1][0])
                my = 0.5 * (longest_seg[0][1] + longest_seg[1][1])
                off_x = 0.02 if mx < 0.5 else -0.02
                off_y = 0.012 if my > 0.5 else -0.012
                ax.text(
                    mx + off_x, my + off_y,
                    badge_num,
                    color="#ffffff",
                    fontsize=9.0,
                    fontweight="bold",
                    ha="center",
                    va="center",
                    bbox=dict(boxstyle="circle,pad=0.25", facecolor=color, edgecolor="none", alpha=0.92),
                    zorder=5,
                )
        return

    # Fallback if pattern unavailable
    for step in genome.steps:
        p0, p1 = step.crease_line
        slabel = str(step.label).lower()
        is_mtn, badge_num, _ = _resolve_step_crease_style(step.label, step.mountain, cfg.wing, badge_map=badge_map)
        color = "#059669" if "elevon" in slabel else ("#dc2626" if is_mtn else "#2563eb")
        ls = (0, (2, 2)) if "elevon" in slabel else ((0, (6, 4)) if is_mtn else (0, (3, 2, 1, 2)))
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=color, linestyle=ls, linewidth=1.8 * lw_scale, zorder=3)


def render_a4_printable_sheet(
    cand_data: Dict[str, Any],
    out_path: Path,
    include_manual_page: bool = True,
    dpi: int = 300,
) -> Path:
    """Generate high-resolution printable A4 paper airplane folding template."""
    if not HAS_MATPLOTLIB:
        raise RuntimeError("matplotlib is required to render printable A4 sheets")
    if "top_results" in cand_data and isinstance(cand_data["top_results"], list):
        if not cand_data["top_results"]:
            raise ValueError("summary.json contains an empty top_results list")
        cand_data = cand_data["top_results"][0]
    cfg_d = cand_data.get("config")
    if not isinstance(cfg_d, dict) or not cfg_d:
        raise ValueError("Candidate JSON is missing required 'config' dictionary")
    cid = cand_data.get("candidate_id", "map-elite-plane")
    bench = cand_data.get("benchmark") or {}
    mid = bench.get("mid_speed", {})
    score = bench.get("composite_score", cand_data.get("composite_score", 0.0))

    cfg = ParametricOrigamiConfig.from_dict(cfg_d)
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(cfg, candidate_id=cid)
    genome = cand.raw_genome
    instructions = build_folding_instructions(cand.to_dict())

    # Exact A4 dimensions in inches (210.0 mm x 297.0 mm)
    # Page 1: True 100% 1:1 scale A4 Printable Crease Pattern (exact [0,1]^2 == 210x297 mm)
    fig = plt.figure(figsize=(A4_WIDTH_IN, A4_HEIGHT_IN), dpi=dpi)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Sheet rectangle border (exact A4 paper boundary 210mm x 297mm)
    sheet_rect = patches.Rectangle(
        (0, 0), 1, 1,
        linewidth=2.0,
        edgecolor="#1e293b",
        facecolor="#fcfbf7",
        linestyle="-",
        zorder=1,
    )
    ax.add_patch(sheet_rect)

    # Draw exact 3D-unfolded crease segments directly from compiled CreaseLinks
    badge_map = _build_dynamic_badge_map(genome.steps)
    _draw_unfolded_creases_on_axes(ax, cand, cfg, badge_map=badge_map, lw_scale=1.0)

    # 100 mm calibration scale bar for physical 1:1 verification after printing
    _draw_calibration_bar_100mm(ax, y_u=0.075)

    # Title & Headers inside upper whitespace (without distorting 1:1 axes)
    ax.text(
        0.5, 0.968,
        "milcy 実機印刷用 A4 折り図テンプレート（1:1 等倍 210×297mm）",
        fontsize=11.5,
        fontweight="bold",
        ha="center",
        va="top",
        color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffffff", edgecolor="#e2e8f0", alpha=0.88),
        zorder=6,
    )
    ax.text(
        0.5, 0.942,
        f"機体ID: {cid} | 複合滑空スコア: {score:.4f} | 6DoF滞空時間: {mid.get('flight_time_s', 2.4):.2f}s | 飛行距離: {mid.get('distance_m', 4.5):.2f}m",
        fontsize=8.0,
        ha="center",
        va="top",
        color="#475569",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#ffffff", edgecolor="none", alpha=0.82),
        zorder=6,
    )

    # Unified 3-color legend (100% consistent with Page 1-B and Page 2)
    legend_box = dict(boxstyle="round,pad=0.4", facecolor="#ffffff", edgecolor="#cbd5e1", linewidth=1.1, alpha=0.92)
    ax.text(
        0.5, 0.036,
        "【線の見方】  赤破線 (- - -) : 山折り  ／  青一点鎖線 (-·-·) : 谷折り  ／  緑点線 (····) : エレボン連続カール帯（ハサミ不要）\n"
        "※A4普通紙に「等倍（倍率100% / ページに合わせない）」で印刷し、上の100mm校正バーが実寸100mmであることを確認してください。",
        fontsize=7.6,
        ha="center",
        va="center",
        color="#1e293b",
        fontweight="bold",
        bbox=legend_box,
        zorder=6,
    )

    # Top Nose Arrow
    ax.annotate(
        "▲ 機首先端（前）",
        xy=(0.5, 0.994),
        xytext=(0.5, 0.978),
        arrowprops=dict(facecolor="#0284c7", edgecolor="none", width=1.8, headwidth=6),
        fontsize=8.5,
        fontweight="bold",
        color="#0284c7",
        ha="center",
        zorder=7,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="#ffffff")
    plt.close(fig)
    print(f"[+] Successfully exported printable A4 sheet (Page 1): {out_path.resolve()}")

    # Page 1-B: 1:1 Full Bleed Max Size A4 Pattern (210mm x 297mm full bleed for direct 100% borderless printing)
    full_path = out_path.parent / f"{out_path.stem}_max_fullsize.png"
    render_a4_max_fullsize_sheet(cand_data, full_path, dpi=dpi)

    # Page 2: Step-by-Step Practical Illustrated Guide (A4)
    if include_manual_page:
        guide_path = out_path.parent / f"{out_path.stem}_manual.png"
        render_a4_step_manual(cand_data, instructions, guide_path, dpi=dpi)

    return out_path


def render_a4_max_fullsize_sheet(
    cand_data: Dict[str, Any],
    out_path: Path,
    dpi: int = 300,
) -> Path:
    """Generate 100% full-bleed maximal A4 paper aircraft sheet (exact 210mm x 297mm canvas).

    Every coordinate u in [0, 1], v in [0, 1] maps exactly to the four corners of A4 paper,
    providing the maximum possible aircraft size with zero margins/wasted paper.
    """
    if not HAS_MATPLOTLIB:
        raise RuntimeError("matplotlib is required to render printable A4 sheets")
    cid = cand_data.get("candidate_id", "map-elite-plane")
    cfg_d = cand_data.get("config", {})

    cfg = ParametricOrigamiConfig.from_dict(cfg_d)
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(cfg, candidate_id=cid)
    genome = cand.raw_genome

    # Exact A4 dimensions (210.0 mm x 297.0 mm) at 100% 1:1 full-bleed scale
    fig = plt.figure(figsize=(A4_WIDTH_IN, A4_HEIGHT_IN), dpi=dpi)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Paper background
    ax.fill([0, 1, 1, 0], [0, 0, 1, 1], color="#ffffff", zorder=1)

    # Outer border (Exact A4 paper edges)
    ax.plot([0, 1, 1, 0, 0], [0, 0, 1, 1, 0], color="#94a3b8", linestyle="-", linewidth=1.5, zorder=2)

    # Draw exact 3D-unfolded crease segments at 1:1 A4 scale + 100 mm calibration scale bar
    badge_map = _build_dynamic_badge_map(genome.steps)
    _draw_unfolded_creases_on_axes(ax, cand, cfg, badge_map=badge_map, lw_scale=1.1)
    _draw_calibration_bar_100mm(ax, y_u=0.055)

    # Orientation badges (unobtrusive at very edges)
    ax.text(
        0.5, 0.988,
        "▲ 機首先端 (NOSE)",
        fontsize=8.5,
        fontweight="bold",
        color="#0284c7",
        ha="center",
        va="top",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#f0f9ff", edgecolor="#bae6fd", alpha=0.85),
        zorder=6,
    )
    ax.text(
        0.5, 0.012,
        "▼ 翼後縁 (TRAILING EDGE) | 1:1 A4原寸 (赤破線:山折り / 青一点鎖線:谷折り / 緑点線:エレボン連続カール)",
        fontsize=8.0,
        fontweight="bold",
        color="#64748b",
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#f8fafc", edgecolor="#e2e8f0", alpha=0.85),
        zorder=6,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Save WITHOUT bbox_inches="tight" to preserve exact 8.27in x 11.69in A4 bounds
    fig.savefig(out_path, dpi=dpi, facecolor="#ffffff")
    plt.close(fig)
    print(f"[+] Successfully exported full-bleed A4 max size sheet: {out_path.resolve()}")
    return out_path


def render_a4_step_manual(
    cand_data: Dict[str, Any],
    instructions: List[Dict[str, str]],
    out_path: Path,
    dpi: int = 300,
) -> Path:
    """Generate accompanying A4 page with detailed step-by-step illustrated manual."""
    if not HAS_MATPLOTLIB:
        raise RuntimeError("matplotlib is required to render printable A4 sheets")
    cid = cand_data.get("candidate_id", "map-elite-plane")

    fig = plt.figure(figsize=(8.27, 11.69), dpi=dpi)

    # Header
    fig.text(
        0.5, 0.955,
        "A4実践折り方マニュアル & 機体調整ガイド",
        fontsize=16,
        fontweight="bold",
        ha="center",
        color="#0f172a"
    )
    fig.text(
        0.5, 0.932,
        f"対象機体: {cid}（自律探索MAP-Elites最高ランク個体） | 印刷した型紙を見ながら手順通りに進めてください",
        fontsize=9,
        ha="center",
        color="#475569"
    )

    # Draw step cards (2 columns x 5 rows)
    cols = 2
    card_w = 0.42
    card_h = 0.14
    start_x = 0.06
    gap_x = 0.04
    gap_y = 0.025

    n_inst = len(instructions)
    n_rows = max(1, (n_inst + cols - 1) // cols)
    # Reserve bottom y=[0.04, 0.17] for the adjustment tip box so cards never overlap it
    avail_h = 0.72
    eff_card_h = min(card_h, (avail_h - max(0, n_rows - 1) * gap_y) / n_rows)
    eff_start_y = 0.90 - eff_card_h
    for idx, inst in enumerate(instructions):
        col = idx % cols
        row = idx // cols

        cx = start_x + col * (card_w + gap_x)
        cy = max(0.18, eff_start_y - row * (eff_card_h + gap_y))

        ax = fig.add_axes([cx, cy, card_w, eff_card_h])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        # Card Background
        is_valley = "谷折り" in inst["type"]
        accent_color = "#2563eb" if is_valley else "#dc2626"
        card_bg = patches.FancyBboxPatch(
            (0, 0), 1, 1,
            boxstyle="round,pad=0.03",
            facecolor="#f8fafc",
            edgecolor="#cbd5e1",
            linewidth=1.2,
            zorder=1
        )
        ax.add_patch(card_bg)

        # Header tag
        tag_bg = patches.Rectangle(
            (0.04, 0.72), 0.32, 0.22,
            facecolor=accent_color,
            edgecolor="none",
            zorder=2
        )
        ax.add_patch(tag_bg)
        ax.text(
            0.20, 0.83,
            f"Step {inst['step']}",
            color="#ffffff",
            fontweight="bold",
            fontsize=9.5,
            ha="center",
            va="center",
            zorder=3
        )

        ax.text(
            0.38, 0.83,
            inst["title"],
            color="#0f172a",
            fontweight="bold",
            fontsize=9.5,
            ha="left",
            va="center",
            zorder=3
        )

        # Description
        ax.text(
            0.05, 0.38,
            textwrap.fill(str(inst["desc"]), width=25),
            color="#334155",
            fontsize=8.0,
            ha="left",
            va="center",
            wrap=True,
            zorder=3
        )

    # Bottom Aerodynamic Tuning Tips Box
    tip_ax = fig.add_axes([0.06, 0.04, 0.88, 0.12])
    tip_ax.set_xlim(0, 1)
    tip_ax.set_ylim(0, 1)
    tip_ax.axis("off")

    tip_bg = patches.FancyBboxPatch(
        (0, 0), 1, 1,
        boxstyle="round,pad=0.03",
        facecolor="#eff6ff",
        edgecolor="#38bdf8",
        linewidth=1.5,
        zorder=1
    )
    tip_ax.add_patch(tip_bg)

    tip_ax.text(
        0.03, 0.80,
        "【航空力学の極意】最長滑空のためのプロの投擲＆微調整テクニック",
        fontsize=10.5,
        fontweight="bold",
        color="#0369a1",
        zorder=2
    )

    tip_text = (
        "1. 後縁トリム（エレボン）: 急降下（機首から落ちる）する場合は後ろ端を0.5mmずつ上に反らせてください。\n"
        "   逆に失速（頭を上げて波打つ）する場合は、反りを少し戻して平らにします。\n"
        "2. 上反角の維持: 投げる前に正面から見て主翼が水平より約3〜4度だけ上がったV字形状であることを確認してください。\n"
        "3. 投げ方: 力任せに投げず、水平からやや上向き（5度程度）に向けて滑らかに押し出すようにリリースします。"
    )
    tip_ax.text(
        0.03, 0.38,
        tip_text,
        fontsize=8.2,
        color="#0f172a",
        zorder=2
    )

    fig.savefig(out_path, dpi=dpi, facecolor="#ffffff")
    plt.close(fig)
    print(f"[+] Successfully exported step-by-step manual (Page 2): {out_path.resolve()}")
    return out_path


def main():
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
