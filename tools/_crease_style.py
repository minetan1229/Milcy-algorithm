"""Shared crease-style and step-badge mapping for A4 printable sheets and 3D viewer."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from milcy.interfaces import ParametricWingSpec


def resolve_canonical_crease_style(label: str, raw_mountain: bool = True) -> Tuple[bool, str, str]:
    """Resolve canonical mountain/valley fold style from the perspective of flat A4 paper.

    Returns:
        (is_mountain, badge_symbol, fold_name):
        - is_mountain: True for mountain fold (red dashed), False for valley fold (blue dash-dot)
        - badge_symbol: e.g. '①', '②'
        - fold_name: friendly Japanese name
    """
    key = str(label).lower()
    if "body" in key:
        return (False, "①", "センターライン谷折り")
    elif "corner" in key:
        # Corner triangular fold onto center line is valley fold from paper front
        return (False, "②", "機首斜め三角折り")
    elif "collar" in key:
        # Collar side fold inward is valley fold from paper front
        return (False, "③", "機首サイド襟折り")
    elif "nose_lock" in key:
        # Folding tip inward into keel pocket (valley fold matching 3D compiler up=True)
        return (False, "④", "先端ロック折り")
    elif "nose_reinforce" in key or "nose_rf" in key:
        # Nose flap reinforcement
        return (True, "⑤", "機首補強折り")
    elif "nose_tuck" in key:
        # 6th inner nose tuck fold
        return (True, "⑥", "機首内側タック折り")
    elif "keel_lock" in key:
        return (False, "④", "キールロック折り")
    elif "nose_cap" in key:
        return (False, "③", "機首キャップ折り")
    elif "wing" in key and "winglet" not in key:
        # Folding wings downward from keel forms a mountain ridge at wing crease
        return (True, "⑥", "主翼折り下げ")
    elif "winglet" in key:
        # With flaps tucked inside keel (Valley Step ④), printed side is wing bottom -> upward winglet is Mountain on printed face
        return (True, "⑦", "翼端ウィングレット")
    elif "gusset" in key:
        # Preserve actual 4-valent gusset M/V polarity from compiler/kernel_25d
        return (bool(raw_mountain), "⑨", "エレボンガセット折り")
    elif "elevon" in key:
        # Preserve actual elevon deflection sense (mountain vs valley) from genome
        return (bool(raw_mountain), "⑧", "エレボントリム反り")
    elif "trailing" in key:
        return (False, "⑨", "後縁トリム")
    elif "camber" in key:
        return (True, "", "キャンバー微小折り")
    else:
        # Fallback to raw mountain/valley
        return (raw_mountain, "", label)


def build_dynamic_badge_map(steps: Sequence[Any]) -> Dict[str, str]:
    """Build contiguous 1-to-1 step badges matching Page 2 manual numbering."""
    badges = ["①", "②", "③", "④", "⑤", "⑥", "⑦", "⑧", "⑨", "⑩"]
    present_groups: List[str] = []
    for st in steps:
        if abs(float(getattr(st, "fold_angle_deg", 1.0))) <= 1.0e-3:
            continue
        k = str(getattr(st, "label", "")).lower()
        if "body" in k:
            g = "body"
        elif "corner" in k:
            g = "corner"
        elif "collar" in k:
            g = "collar"
        elif "nose_lock" in k:
            g = "nose_lock"
        elif "nose_reinforce" in k or "nose_rf" in k:
            g = "nose_reinforce"
        elif "nose_tuck" in k:
            g = "nose_tuck"
        elif "wing" in k and "winglet" not in k:
            g = "wing"
        elif "winglet" in k:
            g = "winglet"
        elif "elevon" in k:
            g = "elevon"
        else:
            continue
        if g not in present_groups:
            present_groups.append(g)
    # Order badges 1-to-1 with Page 2 macro manual sequence (matches 3D compiler: fc=5,6 precede wing)
    canonical_order = (
        "body",
        "corner",
        "collar",
        "nose_lock",
        "nose_reinforce",
        "nose_tuck",
        "wing",
        "winglet",
        "elevon",
    )
    ordered_groups = [g for g in canonical_order if g in present_groups] + [
        g for g in present_groups if g not in canonical_order
    ]
    # Page 2 inserts "胴体キール折り (half-fold along center line)" right before post-keel folds
    idx = 0
    keel_reserved = False
    mapping: Dict[str, str] = {}
    for g in ordered_groups:
        if not keel_reserved and g in ("nose_reinforce", "nose_tuck", "wing"):
            idx += 1  # reserve badge for Step "胴体キール折り (半分に山折り)"
            keel_reserved = True
        mapping[g] = badges[idx] if idx < len(badges) else f"({idx + 1})"
        idx += 1
    return mapping


def resolve_step_crease_style(
    step_label: str,
    step_mountain: bool,
    wing_cfg: ParametricWingSpec,
    badge_map: Optional[Dict[str, str]] = None,
) -> Tuple[bool, str, str]:
    """Resolve crease style for a FoldStep, aligning badges & elevon sense 1-to-1 with Page 2."""
    raw_mtn = step_mountain
    key = str(step_label).lower()
    if "elevon" in key and "gusset" not in key:
        if key.endswith("_r"):
            raw_mtn = float(wing_cfg.elevon_right_deg) >= 0.0
        else:
            raw_mtn = float(wing_cfg.elevon_left_deg) >= 0.0
    is_mtn, badge, name = resolve_canonical_crease_style(step_label, raw_mtn)
    if badge_map:
        for grp in ("body", "corner", "collar", "nose_lock", "nose_reinforce", "nose_tuck", "winglet", "gusset", "elevon", "wing"):
            if grp == "wing" and "winglet" in key:
                continue
            if grp in key and grp in badge_map:
                badge = badge_map[grp]
                break
    return is_mtn, badge, name



# Backward-compatible aliases
_build_dynamic_badge_map = build_dynamic_badge_map
_resolve_step_crease_style = resolve_step_crease_style
