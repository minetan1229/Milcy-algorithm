"""Origami archetype crease catalogues and UV sheet-crease construction helpers."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from milcy.origami._domain_core import (
    ARCHETYPE_DART,
    ARCHETYPE_LABELS,
    ARCHETYPE_NAKAMURA,
    ARCHETYPE_SHAPE_FLAG,
    ARCHETYPE_SKY_KING,
    ARCHETYPES,
    KEEL_V_GAP_DEG,
    VISUAL_THICKNESS_M,
    LAYER_AIR_GAP_M,
    LAYER_PITCH_M,
    RESIDUAL_CREASE_DEG,
    SHEET_LENGTH_M,
    SHEET_WIDTH_M,
    Crease,
    CreasePattern,
    Vec2,
    _compile_pattern,
)

_HALF_LENGTH: float = 0.5 * SHEET_LENGTH_M
_HALF_WIDTH: float = 0.5 * SHEET_WIDTH_M

_LEADING_SWEEP_U: float = 0.05

#: Reference mean chord for f/c normalisation (m).  Origami geometry only;
#: consumed via :func:`extract_aero_parameters`.
_REFERENCE_MAC_M: float = 0.10




def _sheet_plane_to_uv(point: Tuple[float, float]) -> Vec2:
    """Convert a point of the sheet plane (x, z) into flat pattern (u, v)."""
    return (point[1] / SHEET_WIDTH_M + 0.5, point[0] / SHEET_LENGTH_M + 0.5)


def _uv_to_sheet_plane(point: Vec2) -> Tuple[float, float]:
    """Convert a flat pattern point (u, v) into the sheet plane (x, z)."""
    return ((point[1] - 0.5) * SHEET_LENGTH_M, (point[0] - 0.5) * SHEET_WIDTH_M)


def _clip_line_to_rect(
    point: Tuple[float, float],
    direction: Tuple[float, float],
    min_z: Optional[float] = None,
    max_z: Optional[float] = None,
) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Clip a line to the sheet rectangle in the sheet plane."""
    hits: List[Tuple[float, float]] = []
    z_lo = -_HALF_WIDTH if min_z is None else min_z
    z_hi = _HALF_WIDTH if max_z is None else max_z
    corners = [
        (-_HALF_LENGTH, z_lo),
        (_HALF_LENGTH, z_lo),
        (_HALF_LENGTH, z_hi),
        (-_HALF_LENGTH, z_hi),
    ]
    for i in range(4):
        a = corners[i]
        b = corners[(i + 1) % 4]
        ex = b[0] - a[0]
        ez = b[1] - a[1]
        denom = direction[0] * ez - direction[1] * ex
        if abs(denom) < 1e-12:
            continue
        rx = a[0] - point[0]
        rz = a[1] - point[1]
        t = (rx * ez - rz * ex) / denom
        u = (rx * direction[1] - rz * direction[0]) / denom
        if -1e-9 <= u <= 1.0 + 1e-9:
            hits.append((point[0] + direction[0] * t, point[1] + direction[1] * t))
    unique: List[Tuple[float, float]] = []
    for hit in hits:
        if not any(
            abs(hit[0] - q[0]) < 1e-9 and abs(hit[1] - q[1]) < 1e-9 for q in unique
        ):
            unique.append(hit)
    if len(unique) < 2:
        return None
    unique.sort(key=lambda q: (q[0], q[1]))
    return (unique[0], unique[-1])


def _perpendicular_bisector_3d(
    p: Tuple[float, float], q: Tuple[float, float]
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Midpoint and direction of the bisector of two points in the sheet plane."""
    mid = ((p[0] + q[0]) * 0.5, (p[1] + q[1]) * 0.5)
    dx = q[0] - p[0]
    dz = q[1] - p[1]
    norm = math.hypot(dx, dz)
    if norm <= 1e-12:
        return mid, (1.0, 0.0)
    return mid, (dz / norm, -dx / norm)


def _corner_crease(nose_v: float) -> Tuple[Vec2, Vec2]:
    """Crease that folds the upper corner onto the centre line.

    The crease is the perpendicular bisector of the corner and its landing
    point, computed in the *real* geometry of the sheet, so the corner lands
    exactly on the centre line even though the sheet is not square.
    """
    corner = _uv_to_sheet_plane((0.0, 1.0))
    target = _uv_to_sheet_plane((0.5, nose_v))
    mid, direction = _perpendicular_bisector_3d(corner, target)
    clipped = _clip_line_to_rect(mid, direction, max_z=0.0)
    if clipped is None:
        return ((0.0, 0.5), (0.5, 1.0))
    return (_sheet_plane_to_uv(clipped[0]), _sheet_plane_to_uv(clipped[1]))


def _mirror_crease(crease: Tuple[Vec2, Vec2]) -> Tuple[Vec2, Vec2]:
    """Mirror a crease across the vertical centre line of the sheet."""
    return (
        (1.0 - crease[1][0], crease[1][1]),
        (1.0 - crease[0][0], crease[0][1]),
    )


def _collar_crease(corner_p0: Vec2, corner_p1: Vec2) -> Tuple[Vec2, Vec2]:
    """Crease that folds the slanted edge of the nose onto the centre line.

    Computes the exact angle bisector between the rearward ray along the
    corner crease and the rearward centreline (-x) passing through their
    intersection on z=0, then clips to the left half-sheet (z <= 0). This
    guarantees the reflected nose edge lands on z=0 without protruding past
    the A4 nose edge or crossing the centreline.
    """
    a = _uv_to_sheet_plane(corner_p0)
    b = _uv_to_sheet_plane(corner_p1)
    if a[0] >= b[0]:
        hi, lo = a, b
    else:
        hi, lo = b, a
    dx = lo[0] - hi[0]
    dz = lo[1] - hi[1]
    if abs(dz) > 1e-12:
        t_c = -hi[1] / dz
        apex = (hi[0] + t_c * dx, 0.0)
    else:
        apex = (0.5 * SHEET_LENGTH_M, 0.0)
    norm = math.hypot(dx, dz)
    edge_dir = (dx / norm, dz / norm) if norm > 1e-12 else (-1.0, 0.0)
    centre_dir = (-1.0, 0.0)
    bisector = (edge_dir[0] + centre_dir[0], edge_dir[1] + centre_dir[1])
    bnorm = math.hypot(*bisector)
    bisector = (bisector[0] / bnorm, bisector[1] / bnorm) if bnorm > 1e-12 else (-1.0, 0.0)
    clipped = _clip_line_to_rect(apex, bisector, max_z=0.0)
    if clipped is None:
        return ((0.0, 0.0), (0.5, 1.0))
    p0 = _sheet_plane_to_uv(clipped[0])
    p1 = _sheet_plane_to_uv(clipped[1])
    return (p0, p1) if p0[1] <= p1[1] else (p1, p0)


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


def build_pattern(
    archetype: str,
    params: Optional[Dict[str, float]] = None,
    alpha: float = 1.0,
) -> CreasePattern:
    """Compile the flat crease pattern of one archetype."""
    params = params or {}
    keel_beta = float(params.get("keel_beta_deg", KEEL_V_GAP_DEG))
    fold_leading = float(params.get("fold_leading_deg", 0.0))
    fold_tip = float(params.get("fold_tip_deg", 0.0))
    elevon = float(params.get("elevon_deg", 0.0))
    fold_trailing = float(params.get("fold_trailing_deg", 15.0))
    dihedral = float(params.get("dihedral_deg", 5.0))
    creases = _archetype_creases(
        archetype, keel_beta, fold_leading, fold_tip, elevon, fold_trailing, dihedral
    )
    sheet = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    return _compile_pattern(
        archetype, ARCHETYPE_LABELS.get(archetype, archetype), sheet, creases, alpha
    )


#: Wing-crease sweep in sheet-u units from the tip to the nose end.
#: Matches ``_LEADING_SWEEP_U`` used for the wing fold (sheet units).
