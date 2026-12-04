"""Standalone origami archetype presets and legacy aero-parameter helpers.

Separated from milcy/origami/domain.py to keep the core folding/mesh engine concise.
All symbols remain re-exported from milcy.origami.domain for full backward compatibility.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional

from milcy.origami.domain import (
    ARCHETYPE_DART,
    ARCHETYPE_LABELS,
    ARCHETYPE_NAKAMURA,
    ARCHETYPE_SHAPE_FLAG,
    ARCHETYPE_SKY_KING,
    ARCHETYPES,
    LAYER_AIR_GAP_M,
    LAYER_PITCH_M,
    PACKET_CAMBER_M,
    RESIDUAL_CREASE_DEG,
    SHEET_LENGTH_M,
    SHEET_WIDTH_M,
    VISUAL_THICKNESS_M,
    Crease,
    _HALF_LENGTH,
    _HALF_WIDTH,
    _LEADING_SWEEP_U,
    _REFERENCE_MAC_M,
    collar_crease as _collar_crease,
    corner_crease as _corner_crease,
    mirror_crease as _mirror_crease,
)

logger = logging.getLogger(__name__)


def _archetype_creases(
    archetype: str,
    keel_beta_deg: float,
    fold_leading_deg: float,
    fold_tip_deg: float,
    elevon_deg: float,
    fold_trailing_deg: float,
    dihedral_deg: float,
) -> List[Crease]:
    """Build the ordered crease list of one archetype.

    The creases are listed in the order in which they are physically folded:
    the body is creased first, the nose is folded flat on the table, and the
    wings are folded down last.  Every crease is restricted to the pieces
    that belong to it, so a fold never cuts a flap that was already folded
    onto the stack.
    """
    creases: List[Crease] = []

    keeler = max(keel_beta_deg, 0.0)
    body_angle = 180.0 - keeler
    body_half = body_angle * 0.5

    # -- 1. centre keel fold (the body) -----------------------------------
    creases.append(
        Crease(
            key="body",
            p0=(0.5, 0.0),
            p1=(0.5, 1.0),
            angle_deg=body_angle,
            side=0,
            up=False,
            level=0,
            set_group_pair=("body_l", "body_r"),
            residual_deg=RESIDUAL_CREASE_DEG,
        )
    )

    # -- 2. nose corner folds ----------------------------------------------
    # The corner is folded onto the centre line.  ``nose_v`` is the position
    # on the centre line where the corner lands; it is chosen so that the
    # crease ends exactly on the centre line and never crosses it.
    if archetype == ARCHETYPE_DART:
        # The nose edge lands along the centre line, so the corner travels
        # half the sheet width back from the tip.
        nose_v = 0.5 + (_HALF_LENGTH - _HALF_WIDTH) / SHEET_LENGTH_M
    elif archetype == ARCHETYPE_NAKAMURA:
        nose_v = 0.52
    else:
        nose_v = 0.60
    crease_l = _corner_crease(nose_v)
    crease_r = _mirror_crease(crease_l)
    creases.append(
        Crease(
            key="corner_l",
            p0=crease_l[0],
            p1=crease_l[1],
            angle_deg=180.0,
            side=1,
            up=True,
            level=1,
            groups=("body_l",),
            set_group="flap_l",
        )
    )
    creases.append(
        Crease(
            key="corner_r",
            p0=crease_r[0],
            p1=crease_r[1],
            angle_deg=180.0,
            side=1,
            up=False,
            level=1,
            groups=("body_r",),
            set_group="flap_r",
        )
    )

    # -- 3. double nose / collar / belly fold ------------------------------
    collar_angle = max(0.0, 180.0 - fold_leading_deg)
    if archetype == ARCHETYPE_DART:
        collar_l = _collar_crease(crease_l[0], crease_l[1])
        collar_r = _mirror_crease(collar_l)
        for key, p0, p1, side, group, up in (
            ("collar_l", collar_l[0], collar_l[1], 1, "flap_l", True),
            ("collar_r", collar_r[0], collar_r[1], 1, "flap_r", False),
        ):
            creases.append(
                Crease(
                    key=key,
                    p0=p0,
                    p1=p1,
                    angle_deg=collar_angle,
                    side=side,
                    up=up,
                    level=2,
                    groups=(group,),
                    set_group=key,
                )
            )
    else:
        # Nakamura lock / Sky King: the nose is folded back on itself so the
        # leading edge becomes blunt and the layers stack up.
        if archetype == ARCHETYPE_NAKAMURA:
            belly_v = 0.62
            belly_angle = 180.0
        else:
            belly_v = 0.70
            belly_angle = 165.0
        creases.append(
            Crease(
                key="belly",
                p0=(0.0, belly_v),
                p1=(1.0, belly_v),
                angle_deg=belly_angle,
                side=1,
                up=False,
                level=1,
                groups=("body_l", "body_r", "flap_l", "flap_r"),
            )
        )
        if archetype == ARCHETYPE_NAKAMURA:
            # The belly fold traps the folded nose packet in the centre of
            # the sheet.  The lock is a central triangle: a symmetric base
            # crease folds the nose tip in, and two stepped side creases tuck
            # one side's layer under the other so the packet cannot spring
            # open.
            lock_half = 0.085
            lock_v = 0.5 + lock_half * 1.5
            lock_cv = 0.5 + lock_half * 0.9
            lock_w = lock_half * 0.35
            # Center base crease: both halves fold by half the angle, forming
            # the central locking plane.
            creases.append(
                Crease(
                    key="lock_center",
                    p0=(0.5 - lock_w, lock_v),
                    p1=(0.5 + lock_w, lock_v),
                    angle_deg=24.0,
                    side=0,
                    up=False,
                    level=2,
                    set_group_pair=("lock_l", "lock_r"),
                    groups=("flap_l", "flap_r"),
                )
            )
            creases.append(
                Crease(
                    key="lock_l",
                    p0=(0.5 - lock_w, lock_v),
                    p1=(0.5, lock_cv),
                    angle_deg=24.0,
                    side=1,
                    up=True,
                    level=2,
                    groups=("flap_l",),
                    set_group="lock_l",
                )
            )
            creases.append(
                Crease(
                    key="lock_r",
                    p0=(0.5 + lock_w, lock_v),
                    p1=(0.5, lock_cv),
                    angle_deg=24.0,
                    side=-1,
                    up=True,
                    level=2,
                    groups=("flap_r",),
                    set_group="lock_r",
                )
            )

    # -- 4. main wing fold --------------------------------------------------
    if archetype == ARCHETYPE_NAKAMURA:
        wing_u = 0.34
    elif archetype == ARCHETYPE_SKY_KING:
        wing_u = 0.40
    else:
        wing_u = 0.42
    #: Leading-edge sweep applied to the wing fold near the nose (sheet
    #: units).  The wing crease angles back toward the tail at the wingtip so
    #    the planform is a swept wing instead of a rectangle.
    _LEADING_SWEEP_U: float = 0.05
    wing_angle = body_half + dihedral_deg
    # The nose end of the wing crease sweeps back (toward the tail at the
    # wingtip), mirroring a real dart's swept leading edge.
    wing_l_nose = wing_u - _LEADING_SWEEP_U
    wing_r_nose = 1.0 - wing_u + _LEADING_SWEEP_U
    creases.append(
        Crease(
            key="wing_l",
            p0=(wing_u, 0.0),
            p1=(wing_l_nose, 1.0),
            angle_deg=wing_angle,
            side=1,
            up=True,
            level=0,
            groups=("body_l",),
            set_group="wing_l",
        )
    )
    creases.append(
        Crease(
            key="wing_r",
            p0=(1.0 - wing_u, 0.0),
            p1=(wing_r_nose, 1.0),
            angle_deg=wing_angle,
            side=-1,
            up=True,
            level=0,
            groups=("body_r",),
            set_group="wing_r",
        )
    )

    # -- 5. winglets and elevon trim ---------------------------------------
    if archetype == ARCHETYPE_SKY_KING:
        winglet_u = 0.07
        winglet_angle = 90.0
    elif archetype == ARCHETYPE_NAKAMURA:
        winglet_u = 0.06
        winglet_angle = 70.0
    else:
        winglet_u = 0.07
        winglet_angle = 80.0
    winglet_angle += fold_tip_deg
    creases.append(
        Crease(
            key="winglet_l",
            p0=(winglet_u, 0.0),
            p1=(winglet_u, 1.0),
            angle_deg=winglet_angle,
            side=1,
            up=True,
            level=0,
            groups=("wing_l",),
            set_group="winglet_l",
        )
    )
    creases.append(
        Crease(
            key="winglet_r",
            p0=(1.0 - winglet_u, 0.0),
            p1=(1.0 - winglet_u, 1.0),
            angle_deg=winglet_angle,
            side=-1,
            up=True,
            level=0,
            groups=("wing_r",),
            set_group="winglet_r",
        )
    )

    elevon_v = 0.16
    creases.append(
        Crease(
            key="elevon_l",
            p0=(0.0, elevon_v),
            p1=(1.0, elevon_v),
            angle_deg=abs(elevon_deg),
            side=-1,
            up=(elevon_deg < 0.0),
            level=0,
            groups=("wing_l", "winglet_l"),
            set_group="elevon_l",
        )
    )
    creases.append(
        Crease(
            key="elevon_r",
            p0=(0.0, elevon_v),
            p1=(1.0, elevon_v),
            angle_deg=abs(elevon_deg),
            side=-1,
            up=(elevon_deg < 0.0),
            level=0,
            groups=("wing_r", "winglet_r"),
            set_group="elevon_r",
        )
    )

    trailing_v = 0.055
    # The trailing edge is folded on both wings.  Each half is creased on its
    # own wing so the left and right elevons are mirror images: a single
    # full-width crease with a global moving side would tessellate the two
    # halves differently and break left/right symmetry.
    creases.append(
        Crease(
            key="trailing_l",
            p0=(0.0, trailing_v),
            p1=(0.5, trailing_v),
            angle_deg=fold_trailing_deg,
            side=-1,
            up=False,
            level=0,
            groups=("elevon_l",),
            set_group="trailing_l",
        )
    )
    creases.append(
        Crease(
            key="trailing_r",
            p0=(0.5, trailing_v),
            p1=(1.0, trailing_v),
            angle_deg=fold_trailing_deg,
            side=-1,
            up=False,
            level=0,
            groups=("elevon_r",),
            set_group="trailing_r",
        )
    )
    return creases


def archetype_catalog() -> List[Dict[str, Any]]:
    """Describe the available paper aeroplane archetypes."""
    catalog: List[Dict[str, Any]] = []
    for key in ARCHETYPES:
        catalog.append(
            {
                "key": key,
                "label": ARCHETYPE_LABELS[key],
                "shape_flag": ARCHETYPE_SHAPE_FLAG.get(key, 0),
                "paper_thickness_m": VISUAL_THICKNESS_M,
                "layer_pitch_m": LAYER_PITCH_M,
                "layer_air_gap_m": LAYER_AIR_GAP_M,
                "sheet_width_m": SHEET_WIDTH_M,
                "sheet_length_m": SHEET_LENGTH_M,
            }
        )
    return catalog



def extract_aero_parameters(
    params: Optional[Dict[str, float]] = None,
    archetype: str = ARCHETYPE_DART,
    alpha: float = 1.0,
) -> Dict[str, float]:
    """Extract dimensionless aero parameters from origami geometry.

    Single-interface rule: this module outputs *geometry only* (no CL/CD).
    ``aero_kernel.py`` is the sole aero implementation; this extractor maps
    crease/params to the ``AircraftConfig`` fields it consumes.

    Outputs
    -------
    camber_ratio : float
        Packet bulge ``PACKET_CAMBER_M / _REFERENCE_MAC_M`` plus TE-fold
        camber ``0.5 * sin(fold_trailing) * (trailing_v / chord)``.
        Dimensionless f/c.
    leading_edge_sweep_deg : float
        ``deg(atan((_LEADING_SWEEP_U * SHEET_WIDTH_M) / SHEET_LENGTH_M))``.
        Positive = LE swept back (dart).
    dihedral_eff_deg : float
        Signed ``dihedral_deg`` (kept, not ``abs()``-ed).
    camber_forward : float
        LE packet contribution ``(1-alpha) * 0.5 * leading_edge_sweep_deg/45``.
    """
    p = params or {}
    fold_trailing = float(p.get("fold_trailing_deg", 15.0))
    dihedral = float(p.get("dihedral_deg", 5.0))
    fold_leading = float(p.get("fold_leading_deg", 0.0))
    a = max(min(float(alpha), 1.0), 0.0)
    sweep_deg = math.degrees(math.atan2(_LEADING_SWEEP_U * SHEET_WIDTH_M, SHEET_LENGTH_M))
    packet_fc = PACKET_CAMBER_M / _REFERENCE_MAC_M
    te_fc = 0.5 * math.sin(math.radians(fold_trailing)) * 0.055
    camber_fc = packet_fc + te_fc
    # Leading-edge packet bulge grows with fold_leading (collar/belly stacks).
    le_stack = min(max(fold_leading, 0.0), 90.0) / 90.0
    camber_forward = (1.0 - a) * 0.5 * (sweep_deg / 45.0) * (1.0 + le_stack)
    return {
        "camber_ratio": camber_fc,
        "leading_edge_sweep_deg": sweep_deg,
        "dihedral_eff_deg": dihedral,
        "camber_forward": camber_forward,
    }


def apply_aero_parameters(cfg: Any, params: Optional[Dict[str, float]] = None, archetype: str = ARCHETYPE_DART, alpha: float = 1.0) -> Any:
    """Return a copy of ``cfg`` with origami aero parameters applied.

    Writes ``camber_ratio``/``leading_edge_sweep_deg``/``dihedral_eff_deg``/
    ``camber_forward`` and mirrors ``dihedral_deg``.  No aero computation
    here -- callers pass the result to ``aero_kernel``.
    """
    import dataclasses

    aero = extract_aero_parameters(params, archetype, alpha)
    if dataclasses.is_dataclass(cfg):
        try:
            _ = dataclasses.fields(cfg)[0].name  # type: ignore[arg-type]
        except Exception:
            pass
    updates: Dict[str, Any] = {}
    for k, v in aero.items():
        updates[k] = v
    updates["dihedral_deg"] = aero["dihedral_eff_deg"]
    try:
        return dataclasses.replace(cfg, **updates)  # type: ignore[arg-type]
    except Exception as exc1:
        try:
            cfg2 = cfg.__class__(**{**vars(cfg), **updates})  # type: ignore[call-arg]
            return cfg2
        except Exception as exc2:
            logger.warning(
                "apply_aero_parameters failed to update config of type %s (%s, %s); returning unmodified config",
                type(cfg).__name__,
                exc1,
                exc2,
                exc_info=True,
            )
            return cfg


