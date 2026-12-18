"""Pure geometry, normalization, and folding-instruction preparation for A4 sheets."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from tools._crease_style import build_dynamic_badge_map, resolve_step_crease_style

A4_WIDTH_MM = 210.0
A4_HEIGHT_MM = 297.0
A4_WIDTH_IN = A4_WIDTH_MM / 25.4
A4_HEIGHT_IN = A4_HEIGHT_MM / 25.4
VALID_FLIP_EDGES: Tuple[str, str] = ("long", "short")


@dataclass(frozen=True)
class CreaseSegment:
    p0: Tuple[float, float]
    p1: Tuple[float, float]
    label: str
    is_mountain: bool
    badge: str
    is_elevon: bool
    is_gusset: bool
    is_primary: bool


@dataclass(frozen=True)
class PreparedA4Sheet:
    candidate_id: str
    config: ParametricOrigamiConfig
    cand_data: Dict[str, Any]
    compiled_dict: Dict[str, Any]
    creases: Tuple[CreaseSegment, ...]
    instructions: Tuple[Dict[str, str], ...]
    keel_offset_u: float


def validate_flip_edge(flip_edge: str) -> str:
    mode = str(flip_edge).strip().lower()
    if mode not in VALID_FLIP_EDGES:
        raise ValueError(f"Unsupported flip_edge={flip_edge!r}; expected one of {VALID_FLIP_EDGES}")
    return mode


def clip_nose_crease_segment(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    *,
    is_left: bool,
    nose_length_ratio: float,
    keel_offset_u: float = 0.5,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Clip nose_reinforce/nose_tuck/nose_lock creases to the nose half-sheet band without extending endpoints."""
    dx_n, dy_n = p1[0] - p0[0], p1[1] - p0[1]
    if abs(dx_n) <= 1.0e-9 and abs(dy_n) <= 1.0e-9:
        return p0, p1
    u_k = max(0.05, min(0.95, float(keel_offset_u)))
    u_min, u_max = (0.0, u_k) if is_left else (u_k, 1.0)
    v_min = max(0.0, 1.0 - float(nose_length_ratio) - 0.05)
    v_max = 1.0
    t0, t1 = 0.0, 1.0
    for p_val, q_val in (
        (-dx_n, p0[0] - u_min),
        (dx_n, u_max - p0[0]),
        (-dy_n, p0[1] - v_min),
        (dy_n, v_max - p0[1]),
    ):
        if abs(p_val) <= 1.0e-12:
            if q_val < -1.0e-9:
                return p0, p1
            continue
        r = q_val / p_val
        if p_val < 0.0:
            if r > t1:
                return p0, p1
            if r > t0:
                t0 = r
        else:
            if r < t0:
                return p0, p1
            if r < t1:
                t1 = r
    q0 = (max(u_min, min(u_max, p0[0] + t0 * dx_n)), max(v_min, min(v_max, p0[1] + t0 * dy_n)))
    q1 = (max(u_min, min(u_max, p0[0] + t1 * dx_n)), max(v_min, min(v_max, p0[1] + t1 * dy_n)))
    return q0, q1


def clip_segment_below_collar(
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


def normalize_candidate_data(cand_data: Any) -> Dict[str, Any]:
    """Unwrap summary.json top_results[0] and validate required config dictionary."""
    if not isinstance(cand_data, dict):
        raise ValueError("Candidate JSON must be a dictionary")
    if "top_results" in cand_data and isinstance(cand_data["top_results"], list):
        if not cand_data["top_results"]:
            raise ValueError("summary.json contains an empty top_results list")
        first = cand_data["top_results"][0]
        if not isinstance(first, dict):
            raise ValueError("summary.json top_results[0] must be a dictionary")
        cand_data = first
    cfg_d = cand_data.get("config")
    if not isinstance(cfg_d, dict) or not cfg_d:
        raise ValueError("Candidate JSON is missing required 'config' dictionary")
    return cand_data


def _resolve_effective_keel_offset_u(genome_steps: Sequence[Any], cfg: ParametricOrigamiConfig) -> float:
    for st in genome_steps:
        if "body" in str(getattr(st, "label", "")).lower():
            p0, p1 = st.crease_line
            return 0.5 * (float(p0[0]) + float(p1[0]))
    return max(0.48, min(0.52, float(cfg.keel.crease_offset_u)))


def _append_ballast_instruction(
    instructions: List[Dict[str, str]],
    config: Dict[str, Any],
    geometry: Dict[str, Any],
) -> None:
    ballast_g = float(config.get("nose", {}).get("nose_ballast_g", 0.0) or 0.0)
    if ballast_g <= 0.01:
        return
    nose_tip_x = float(geometry.get("nose_tip_x_m", 0.13) or 0.13)
    x_b = max(0.0, nose_tip_x - 0.025)
    offset_mm = max(5.0, (nose_tip_x - x_b) * 1000.0)
    instructions.append(
        {
            "step": "重り",
            "type": "重心調整 (Ballast)",
            "title": f"ノーズバラスト装着（{ballast_g:.2f}g）",
            "desc": (
                f"機首先端から約{offset_mm:.0f}mm後方の中心線（キール内側）に、"
                f"{ballast_g:.2f}gのクリップまたはテープ重りを左右対称に装着してピッチ静安定を確保します。"
            ),
        }
    )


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
        keel_mm = round(keel_depth_ratio * A4_WIDTH_MM * 0.5, 1)

    if stored_macros:
        badge_map = {1: "①", 2: "②", 3: "③", 4: "④", 5: "⑤", 6: "⑥", 7: "⑦", 8: "⑧", 9: "⑨", 10: "⑩"}
        instructions: List[Dict[str, str]] = []
        for m in stored_macros:
            s_idx = m.get("step_index", 1)
            b_sym = badge_map.get(s_idx, f"({s_idx})")
            m_name = str(m.get("name", ""))
            is_mtn_step = bool(m.get("mountain", False))
            desc = str(m.get("desc", ""))
            if m_name in ("keel_center_fold", "body_keel_fold"):
                is_mtn_step = False
                desc = desc.replace(
                    "裏返して半分に山折り",
                    "①の線で半分に谷折り（②③を内側に挟む。先に主翼線を軽く予折りすると折りやすい）",
                )
            elif m_name == "winglet_folds":
                is_mtn_step = True
                desc = desc.replace("谷折り立ち上げ", "上向きに立ち上げ（印刷面は山折り）")
            fold_type_str = "山折り (Mountain)" if is_mtn_step else "谷折り (Valley)"
            title = desc.split("（")[0] if "（" in desc else m.get("name", "")
            if m_name == "wing_folds" and "mm" not in desc:
                title = f"{title}（持ち手キール {keel_mm}mm）"
                desc = (
                    desc.replace("持ち手キール", f"持ち手キール約{keel_mm}mm", 1)
                    if "持ち手キール" in desc
                    else f"{desc}（持ち手キール {keel_mm}mm）"
                )
            instructions.append(
                {
                    "step": b_sym,
                    "type": fold_type_str,
                    "title": title,
                    "desc": desc,
                }
            )
        _append_ballast_instruction(instructions, config, geometry)
        return instructions

    dihedral = round(wing.get("dihedral_deg", 3.5), 1)
    winglet = round(wing.get("winglet_angle_deg", 45.0), 1)
    elevon = round(
        0.5 * (float(wing.get("elevon_left_deg", 2.0)) + float(wing.get("elevon_right_deg", wing.get("elevon_left_deg", 2.0)))),
        1,
    )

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
            "desc": (
                f"主翼後縁の斜め折り線（{'緑破線' if elevon >= 0.0 else '緑点線'}）⑧⑨とウィングレット後端ガセット折り線に沿って、"
                f"切り込みなしで{elevon}度{'上向き' if elevon >= 0.0 else '下向き'}に折り上げます。"
            ),
        },
        {
            "step": "調整",
            "type": "姿勢確認",
            "title": f"上反角確認（浅いV字 {dihedral}°）",
            "desc": f"正面から見て主翼が水平より約{dihedral}度だけ持ち上がったV字形状になっていることを確認して完成！",
        },
    ]
    _append_ballast_instruction(steps_out, config, geometry)
    return steps_out


def is_finite_real_number(val: Any) -> bool:
    return (
        isinstance(val, (int, float, np.number))
        and not isinstance(val, (bool, np.bool_))
        and math.isfinite(float(val))
    )


def format_benchmark_subtitle(cid: str, cand_data: Any) -> str:
    """Format Page 1 benchmark subtitle without fabricated fallback numbers."""
    data = cand_data if isinstance(cand_data, dict) else {}
    bench = data.get("benchmark") if isinstance(data.get("benchmark"), dict) else {}
    mid = bench.get("mid_speed") if isinstance(bench.get("mid_speed"), dict) else {}
    score_raw = bench.get("composite_score", data.get("composite_score"))
    ft_raw = mid.get("flight_time_s")
    dist_raw = mid.get("distance_m")
    score_s = f"{float(score_raw):.4f}" if is_finite_real_number(score_raw) else "N/A"
    ft_s = f"{float(ft_raw):.2f}s" if is_finite_real_number(ft_raw) else "N/A"
    dist_s = f"{float(dist_raw):.2f}m" if is_finite_real_number(dist_raw) else "N/A"
    return f"機体ID: {cid} | 複合滑空スコア: {score_s} | 6DoF滞空時間: {ft_s} | 飛行距離: {dist_s}"


def build_tuning_tip_text(dihedral_deg: float) -> str:
    """Build Page 2 aerodynamic tuning tips aligned with aircraft dihedral and 0-deg launch spec."""
    return (
        "1. 後縁トリム（エレボン）: 急降下（機首から落ちる）する場合は後ろ端を0.5mmずつ上に反らせてください。\n"
        "   逆に失速（頭を上げて波打つ）する場合は、反りを少し戻して平らにします。\n"
        f"2. 上反角の維持: 投げる前に正面から見て主翼が水平より約 {float(dihedral_deg):.1f}度 上がったV字形状（本機体設定値）であることを確認してください。\n"
        "3. 投げ方: シミュレーション基準（水平 0° 射出）を目安に、力任せに投げず水平に滑らかに押し出すようにリリースし、実機の癖に応じて微調整します。"
    )


def extract_front_creases(
    genome_steps: Sequence[Any],
    cfg: ParametricOrigamiConfig,
    *,
    keel_offset_u: Optional[float] = None,
) -> Tuple[CreaseSegment, ...]:
    """Extract clipped front-face creases with resolved canonical mountain/valley styles and badges."""
    badge_map = build_dynamic_badge_map(genome_steps)
    collar_l_pts = next((st.crease_line for st in genome_steps if "collar_l" in str(st.label).lower()), None)
    collar_r_pts = next((st.crease_line for st in genome_steps if "collar_r" in str(st.label).lower()), None)
    effective_keel_u = (
        float(keel_offset_u)
        if keel_offset_u is not None
        else _resolve_effective_keel_offset_u(genome_steps, cfg)
    )
    nose_length_ratio = float(cfg.nose.nose_length_ratio)

    segments: List[CreaseSegment] = []
    for step in genome_steps:
        if abs(float(getattr(step, "fold_angle_deg", 1.0))) <= 1.0e-3:
            continue
        p0, p1 = step.crease_line
        label = str(step.label)
        slabel = label.lower()
        if any(tok in slabel for tok in ("nose_reinforce", "nose_tuck", "nose_lock")):
            p0, p1 = clip_nose_crease_segment(
                p0,
                p1,
                is_left=slabel.endswith("_l"),
                nose_length_ratio=nose_length_ratio,
                keel_offset_u=effective_keel_u,
            )
        if ("wing_l" in slabel or "winglet_l" in slabel) and collar_l_pts is not None:
            p0, p1 = clip_segment_below_collar(p0, p1, collar_l_pts)
        elif ("wing_r" in slabel or "winglet_r" in slabel) and collar_r_pts is not None:
            p0, p1 = clip_segment_below_collar(p0, p1, collar_r_pts)

        is_mtn, badge_num, _ = resolve_step_crease_style(
            label,
            step.mountain,
            cfg.wing,
            badge_map=badge_map,
        )
        segments.append(
            CreaseSegment(
                p0=(float(p0[0]), float(p0[1])),
                p1=(float(p1[0]), float(p1[1])),
                label=label,
                is_mountain=bool(is_mtn),
                badge=str(badge_num),
                is_elevon=("elevon" in slabel),
                is_gusset=("gusset" in slabel),
                is_primary=("body" in slabel or "wing" in slabel or "corner" in slabel),
            )
        )
    return tuple(segments)


def prepare_a4_sheet(
    cand_data: Dict[str, Any],
    *,
    warn_strict_v2: bool = True,
    compiled_candidate: Optional[Any] = None,
) -> PreparedA4Sheet:
    """Normalize, compile once, validate strict_v2 once, and extract front creases and manual steps."""
    normalized = normalize_candidate_data(cand_data)
    cid = str(normalized.get("candidate_id", "map-elite-plane"))
    cfg = ParametricOrigamiConfig.from_dict(normalized["config"])

    if compiled_candidate is not None:
        cand = compiled_candidate
    else:
        adapter = OrigamiAdapter()
        cand = adapter.compile_candidate(cfg, candidate_id=cid)

    if warn_strict_v2:
        ok_v2, reasons_v2 = validate_tier0(cand, strict_v2=True)
        if not ok_v2:
            warnings.warn(
                f"[strict_v2] Candidate '{cid}' violates physical hand-foldability: {'; '.join(reasons_v2)}",
                UserWarning,
                stacklevel=3,
            )

    compiled_dict = cand.to_dict()
    effective_keel_u = _resolve_effective_keel_offset_u(cand.raw_genome.steps, cfg)
    creases = extract_front_creases(cand.raw_genome.steps, cfg, keel_offset_u=effective_keel_u)
    instructions = tuple(build_folding_instructions(compiled_dict))
    return PreparedA4Sheet(
        candidate_id=cid,
        config=cfg,
        cand_data=normalized,
        compiled_dict=compiled_dict,
        creases=creases,
        instructions=instructions,
        keel_offset_u=effective_keel_u,
    )


def transform_point_for_back_side(
    pt: Tuple[float, float],
    *,
    flip_edge: str = "long",
) -> Tuple[float, float]:
    """Map front-face normalized A4 coordinates (u, v) to back-face coordinates."""
    mode = validate_flip_edge(flip_edge)
    u, v = float(pt[0]), float(pt[1])
    if mode == "long":
        return (1.0 - u, v)
    return (u, 1.0 - v)


def back_keel_offset_u(keel_offset_u: float, *, flip_edge: str = "long") -> float:
    mode = validate_flip_edge(flip_edge)
    u_k = float(keel_offset_u)
    return (1.0 - u_k) if mode == "long" else u_k


def transform_creases_for_back_side(
    creases: Sequence[CreaseSegment],
    *,
    flip_edge: str = "long",
) -> Tuple[CreaseSegment, ...]:
    """Mirror crease coordinates for duplex back-side printing and invert mountain/valley polarity."""
    mode = validate_flip_edge(flip_edge)
    return tuple(
        CreaseSegment(
            p0=transform_point_for_back_side(seg.p0, flip_edge=mode),
            p1=transform_point_for_back_side(seg.p1, flip_edge=mode),
            label=seg.label,
            is_mountain=not seg.is_mountain,
            badge=seg.badge,
            is_elevon=seg.is_elevon,
            is_gusset=seg.is_gusset,
            is_primary=seg.is_primary,
        )
        for seg in creases
    )
