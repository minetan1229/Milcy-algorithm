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
import numpy as np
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
from milcy.origami.domain import SHEET_LENGTH_M, SHEET_WIDTH_M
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


def _clip_nose_crease_segment(
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    is_left: bool,
    nose_length_ratio: float,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Clip nose_reinforce/nose_tuck/nose_lock creases to the nose half-sheet band so they never cross the main wing."""
    dx_n, dy_n = p1[0] - p0[0], p1[1] - p0[1]
    if abs(dx_n) <= 1.0e-9 and abs(dy_n) <= 1.0e-9:
        return p0, p1
    u_min, u_max = (0.0, 0.5) if is_left else (0.5, 1.0)
    v_min = max(0.0, 1.0 - float(nose_length_ratio) - 0.05)
    v_max = 1.0
    t_hits: list[float] = []
    if abs(dx_n) > 1.0e-9:
        for ub in (u_min, u_max):
            t_v = (ub - p0[0]) / dx_n
            yv = p0[1] + t_v * dy_n
            if v_min - 1.0e-6 <= yv <= v_max + 1.0e-6:
                t_hits.append(t_v)
    if abs(dy_n) > 1.0e-9:
        for vb in (v_min, v_max):
            t_v = (vb - p0[1]) / dy_n
            xv = p0[0] + t_v * dx_n
            if u_min - 1.0e-6 <= xv <= u_max + 1.0e-6:
                t_hits.append(t_v)
    if len(t_hits) >= 2:
        t_lo, t_hi = min(t_hits), max(t_hits)
        q0 = (max(0.0, min(1.0, p0[0] + t_lo * dx_n)), max(v_min, min(v_max, p0[1] + t_lo * dy_n)))
        q1 = (max(0.0, min(1.0, p0[0] + t_hi * dx_n)), max(v_min, min(v_max, p0[1] + t_hi * dy_n)))
        return q0, q1
    return p0, p1




def _extract_unfolded_nose_uv_segments(
    cand: Any,
) -> Dict[str, List[Tuple[Tuple[float, float], Tuple[float, float]]]]:
    """Inverse-map multi-stage nose creases (nose_lock, nose_reinforce, nose_tuck) to flat A4 UV."""
    folded_cache = getattr(cand, "_folded_cache", None)
    if not (isinstance(folded_cache, tuple) and len(folded_cache) == 2 and hasattr(folded_cache[1], "pattern")):
        return {}
    pattern = folded_cache[1].pattern
    steps = getattr(getattr(cand, "raw_genome", None), "steps", ()) or ()
    idx_to_label = {f"step{int(s.step_index):02d}": str(s.label) for s in steps}
    out: Dict[str, List[Tuple[Tuple[float, float], Tuple[float, float]]]] = {}
    seen: Dict[str, set[Tuple[float, float, float, float]]] = {}

    for face in getattr(pattern, "faces", ()):
        r = getattr(face, "rot", None)
        t = getattr(face, "trans", None)
        if r is None or t is None:
            continue
        for lk in getattr(face, "links", ()):
            lbl = idx_to_label.get(str(getattr(lk, "key", "")), "")
            if not any(tok in lbl for tok in ("nose_reinforce", "nose_tuck", "nose_lock")):
                continue
            pts_uv = []
            for pt in (lk.a, lk.b):
                dx, dy, dz = pt[0] - t[0], pt[1] - t[1], pt[2] - t[2]
                lx = r[0][0] * dx + r[1][0] * dy + r[2][0] * dz
                lz = r[0][2] * dx + r[1][2] * dy + r[2][2] * dz
                u = max(0.0, min(1.0, lz / SHEET_WIDTH_M + 0.5))
                v = max(0.0, min(1.0, lx / SHEET_LENGTH_M + 0.5))
                pts_uv.append((u, v))
            uv0, uv1 = pts_uv[0], pts_uv[1]
            if math.hypot(uv1[0] - uv0[0], uv1[1] - uv0[1]) <= 1.0e-5:
                continue
            a, b = (uv0, uv1) if uv0 <= uv1 else (uv1, uv0)
            sig = (round(a[0], 5), round(a[1], 5), round(b[0], 5), round(b[1], 5))
            bucket = seen.setdefault(lbl, set())
            if sig not in bucket:
                bucket.add(sig)
                out.setdefault(lbl, []).append((uv0, uv1))
    return out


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
        ballast_g = float(config.get("nose", {}).get("nose_ballast_g", 0.0) or 0.0)
        if ballast_g > 0.01:
            nose_tip_x = float(geometry.get("nose_tip_x_m", 0.13) or 0.13)
            x_b = max(0.0, nose_tip_x - 0.025)
            offset_mm = max(5.0, (nose_tip_x - x_b) * 1000.0)
            instructions.append({
                "step": "重り",
                "type": "重心調整 (Ballast)",
                "title": f"ノーズバラスト装着（{ballast_g:.2f}g）",
                "desc": f"機首先端から約{offset_mm:.0f}mm後方の中心線（キール内側）に、{ballast_g:.2f}gのクリップまたはテープ重りを左右対称に装着してピッチ静安定を確保します。",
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
            "title": f"後縁斜めリフレックス折り＋ガセット（無切断・{elevon}°）",
            "desc": f"主翼後縁の斜め折り線（{'赤線' if elevon >= 0.0 else '青線'}）⑧⑨とウィングレット後端ガセット折り線に沿って、切り込みなしで{elevon}度{'上向き' if elevon >= 0.0 else '下向き'}に折り上げます。",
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


def _is_finite_real_number(val: Any) -> bool:
    return (
        isinstance(val, (int, float, np.number))
        and not isinstance(val, (bool, np.bool_))
        and math.isfinite(float(val))
    )


def _format_benchmark_subtitle(cid: str, cand_data: Any) -> str:
    """Format Page 1 benchmark subtitle without fabricated fallback numbers."""
    data = cand_data if isinstance(cand_data, dict) else {}
    bench = data.get("benchmark") if isinstance(data.get("benchmark"), dict) else {}
    mid = bench.get("mid_speed") if isinstance(bench.get("mid_speed"), dict) else {}
    score_raw = bench.get("composite_score", data.get("composite_score"))
    ft_raw = mid.get("flight_time_s")
    dist_raw = mid.get("distance_m")
    score_s = f"{float(score_raw):.4f}" if _is_finite_real_number(score_raw) else "N/A"
    ft_s = f"{float(ft_raw):.2f}s" if _is_finite_real_number(ft_raw) else "N/A"
    dist_s = f"{float(dist_raw):.2f}m" if _is_finite_real_number(dist_raw) else "N/A"
    return f"機体ID: {cid} | 複合滑空スコア: {score_s} | 6DoF滞空時間: {ft_s} | 飛行距離: {dist_s}"


def _build_tuning_tip_text(dihedral_deg: float) -> str:
    """Build Page 2 aerodynamic tuning tips aligned with aircraft dihedral and 0-deg launch spec."""
    return (
        "1. 後縁トリム（エレボン）: 急降下（機首から落ちる）する場合は後ろ端を0.5mmずつ上に反らせてください。\n"
        "   逆に失速（頭を上げて波打つ）する場合は、反りを少し戻して平らにします。\n"
        f"2. 上反角の維持: 投げる前に正面から見て主翼が水平より約 {float(dihedral_deg):.1f}度 上がったV字形状（本機体設定値）であることを確認してください。\n"
        "3. 投げ方: シミュレーション基準（水平 0° 射出）を目安に、力任せに投げず水平に滑らかに押し出すようにリリースし、実機の癖に応じて微調整します。"
    )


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
    subtitle_text = _format_benchmark_subtitle(cid, cand_data)

    cfg = ParametricOrigamiConfig.from_dict(cfg_d)
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(cfg, candidate_id=cid)
    genome = cand.raw_genome
    instructions = build_folding_instructions(cand.to_dict())

    # A4 dimensions in inches (210 x 297 mm)
    # Page 1: Reference Preview Sheet (84% scaled preview; 1:1 full-size sheet is exported as *_max_fullsize.png)
    fig = plt.figure(figsize=(8.27, 11.69), dpi=dpi)

    # True isotropic A4 aspect ratio (zero horizontal stretch: pw == ph)
    margin_x = 0.08
    pw = 1.0 - 2 * margin_x
    ph = pw
    margin_bottom = 0.06
    ax = fig.add_axes([margin_x, margin_bottom, pw, ph])

    # Sheet rectangle border (Simulates A4 paper boundary)
    sheet_rect = patches.Rectangle(
        (0, 0), 1, 1,
        linewidth=2.5,
        edgecolor="#1e293b",
        facecolor="#fcfbf7",
        linestyle="-",
        zorder=1
    )
    ax.add_patch(sheet_rect)

    # Grid / Cut lines
    ax.plot([0, 1], [0, 0], color="#94a3b8", linestyle=":", linewidth=1)
    ax.plot([0, 1], [1, 1], color="#94a3b8", linestyle=":", linewidth=1)
    ax.plot([0, 0], [0, 1], color="#94a3b8", linestyle=":", linewidth=1)
    ax.plot([1, 1], [0, 1], color="#94a3b8", linestyle=":", linewidth=1)

    # Draw Creases with canonical mountain / valley styles, 1-to-1 Page 2 badges, and physical leading-edge clipping
    badge_map = _build_dynamic_badge_map(genome.steps)
    nose_uv_map = _extract_unfolded_nose_uv_segments(cand)
    collar_l_pts = next((st.crease_line for st in genome.steps if "collar_l" in str(st.label).lower()), None)
    collar_r_pts = next((st.crease_line for st in genome.steps if "collar_r" in str(st.label).lower()), None)
    for step in genome.steps:
        p0, p1 = step.crease_line
        slabel = str(step.label).lower()
        is_nose_multi = any(tok in slabel for tok in ("nose_reinforce", "nose_tuck", "nose_lock"))
        if is_nose_multi:
            segs_to_draw = nose_uv_map.get(str(step.label), [(p0, p1)])
        else:
            if ("wing_l" in slabel or "winglet_l" in slabel) and collar_l_pts is not None:
                p0, p1 = _clip_segment_below_collar(p0, p1, collar_l_pts)
            elif ("wing_r" in slabel or "winglet_r" in slabel) and collar_r_pts is not None:
                p0, p1 = _clip_segment_below_collar(p0, p1, collar_r_pts)
            segs_to_draw = [(p0, p1)]

        is_mtn, badge_num, fold_name = _resolve_step_crease_style(step.label, step.mountain, cfg.wing, badge_map=badge_map)
        if "elevon" in slabel:
            # Draw uncut diagonal elevon and 4-valent winglet gusset creases verbatim from SSOT coordinates
            color = "#059669" if "gusset" not in slabel else "#0d9488"
            ls = (0, (4, 2)) if is_mtn else (0, (2, 2))
            lw = 1.8 if "gusset" not in slabel else 1.5
        else:
            color = "#dc2626" if is_mtn else "#2563eb"  # Red = mountain, Blue = valley
            ls = (0, (6, 4)) if is_mtn else (0, (3, 2, 1, 2))  # Dashed vs Dash-dot
            lw = 2.2 if "body" in step.label or "wing" in step.label or "corner" in step.label else 1.6

        for sp0, sp1 in segs_to_draw:
            ax.plot([sp0[0], sp1[0]], [sp0[1], sp1[1]], color=color, linestyle=ls, linewidth=lw, zorder=3)

        # Label badge on longest segment
        if badge_num and segs_to_draw:
            bp0, bp1 = max(segs_to_draw, key=lambda s: math.hypot(s[1][0] - s[0][0], s[1][1] - s[0][1]))
            mx = 0.5 * (bp0[0] + bp1[0])
            my = 0.5 * (bp0[1] + bp1[1])
            off_x = 0.022 if mx < 0.5 else -0.022
            off_y = 0.015 if my > 0.5 else -0.015

            ax.text(
                mx + off_x, my + off_y,
                badge_num,
                color="#ffffff",
                fontsize=9,
                fontweight="bold",
                ha="center",
                va="center",
                bbox=dict(boxstyle="circle,pad=0.25", facecolor=color, edgecolor="none", alpha=0.95),
                zorder=5,
            )

    # Title & Headers outside paper area
    fig.text(
        0.5, 0.955,
        "milcy A4 折り図テンプレート（84%縮小・参照用プレビュー）",
        fontsize=15,
        fontweight="bold",
        ha="center",
        color="#0f172a"
    )
    fig.text(
        0.5, 0.932,
        subtitle_text,
        fontsize=9,
        ha="center",
        color="#475569"
    )

    # Legend / Key at top inside paper
    legend_box = dict(boxstyle="round,pad=0.5", facecolor="#ffffff", edgecolor="#cbd5e1", linewidth=1.2)
    ax.text(
        0.5, 0.04,
        "【線の見方】  赤の破線 ( - - - ) : 山折り (Mountain Fold)    ／    青の一点鎖線 ( - · - · ) : 谷折り (Valley Fold)\n"
        "丸番号バッジ（① → ② → ...）と併出力される Page 2 折り手順マニュアルに従って順に折ってください。",
        fontsize=8.5,
        ha="center",
        va="center",
        color="#1e293b",
        fontweight="bold",
        bbox=legend_box,
        zorder=6
    )

    # Top Nose Arrow
    ax.annotate(
        "▲ 機首先端（前）",
        xy=(0.5, 0.985),
        xytext=(0.5, 0.94),
        arrowprops=dict(facecolor="#0284c7", edgecolor="none", width=2, headwidth=7),
        fontsize=9,
        fontweight="bold",
        color="#0284c7",
        ha="center",
        zorder=6
    )

    # Bottom Trailing Edge
    ax.text(
        0.5, 0.012,
        "▼ 翼後縁（後ろ端）",
        fontsize=8.5,
        fontweight="bold",
        color="#64748b",
        ha="center",
        zorder=6
    )

    # Clean up axis ticks
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.axis("off")

    # Footer notice
    fig.text(
        0.5, 0.025,
        "※本シートは参照用プレビュー（84%縮小表示）です。実機製作・1:1 原寸印刷は併出力される *_max_fullsize.png を等倍（倍率100%・フチなし）で印刷してください。",
        fontsize=8,
        ha="center",
        color="#64748b"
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

    # Exact A4 dimensions (8.27 in x 11.69 in = 210mm x 297mm) at 300 DPI (2481 x 3507 px)
    fig = plt.figure(figsize=(8.27, 11.69), dpi=dpi)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Paper background
    ax.fill([0, 1, 1, 0], [0, 0, 1, 1], color="#ffffff", zorder=1)

    # Outer border (Exact A4 paper edges)
    ax.plot([0, 1, 1, 0, 0], [0, 0, 1, 1, 0], color="#94a3b8", linestyle="-", linewidth=1.5, zorder=2)

    # Draw Crease Lines at exact 1:1 A4 scale with synced Page-2 badges, collar clipping, and green inboard elevons
    badge_map = _build_dynamic_badge_map(genome.steps)
    nose_uv_map = _extract_unfolded_nose_uv_segments(cand)
    collar_l_pts = next((st.crease_line for st in genome.steps if "collar_l" in str(st.label).lower()), None)
    collar_r_pts = next((st.crease_line for st in genome.steps if "collar_r" in str(st.label).lower()), None)
    for step in genome.steps:
        p0, p1 = step.crease_line
        slabel = str(step.label).lower()
        is_nose_multi = any(tok in slabel for tok in ("nose_reinforce", "nose_tuck", "nose_lock"))
        if is_nose_multi:
            segs_to_draw = nose_uv_map.get(str(step.label), [(p0, p1)])
        else:
            if ("wing_l" in slabel or "winglet_l" in slabel) and collar_l_pts is not None:
                p0, p1 = _clip_segment_below_collar(p0, p1, collar_l_pts)
            elif ("wing_r" in slabel or "winglet_r" in slabel) and collar_r_pts is not None:
                p0, p1 = _clip_segment_below_collar(p0, p1, collar_r_pts)
            segs_to_draw = [(p0, p1)]

        is_mtn, badge_num, fold_name = _resolve_step_crease_style(step.label, step.mountain, cfg.wing, badge_map=badge_map)
        if "elevon" in slabel:
            color = "#059669" if "gusset" not in slabel else "#0d9488"
            ls = (0, (4, 2)) if is_mtn else (0, (2, 2))
            lw = 2.0 if "gusset" not in slabel else 1.6
        else:
            color = "#dc2626" if is_mtn else "#2563eb"
            ls = (0, (8, 5)) if is_mtn else (0, (4, 3, 1, 3))
            lw = 2.4 if "body" in step.label or "wing" in step.label or "corner" in step.label else 1.8

        for sp0, sp1 in segs_to_draw:
            ax.plot([sp0[0], sp1[0]], [sp0[1], sp1[1]], color=color, linestyle=ls, linewidth=lw, zorder=3)

        # Label badges on longest segment
        if badge_num and segs_to_draw:
            bp0, bp1 = max(segs_to_draw, key=lambda s: math.hypot(s[1][0] - s[0][0], s[1][1] - s[0][1]))
            mx = 0.5 * (bp0[0] + bp1[0])
            my = 0.5 * (bp0[1] + bp1[1])
            off_x = 0.02 if mx < 0.5 else -0.02
            off_y = 0.012 if my > 0.5 else -0.012

            ax.text(
                mx + off_x, my + off_y,
                badge_num,
                color="#ffffff",
                fontsize=9.5,
                fontweight="bold",
                ha="center",
                va="center",
                bbox=dict(boxstyle="circle,pad=0.28", facecolor=color, edgecolor="none", alpha=0.92),
                zorder=5,
            )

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
        "▼ 翼後縁 (TRAILING EDGE) | 最大A4原寸 (赤:山折り / 青:谷折り)",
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
        "【機体調整ガイド】滑空テストのための投擲＆微調整ポイント",
        fontsize=10.5,
        fontweight="bold",
        color="#0369a1",
        zorder=2
    )

    cfg_p2 = ParametricOrigamiConfig.from_dict(cand_data.get("config", {}))
    tip_text = _build_tuning_tip_text(cfg_p2.wing.dihedral_deg)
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
