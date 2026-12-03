"""Legacy air_simulation aero-parameter extraction & mesh aeroelastic helpers.

Kept for backward compatibility; the active Milcy v3 pipeline computes aerodynamics
directly via 3D Mesh-Direct VLM (``milcy/aero/vlm.py``) and nonlinear elastica
(``milcy/origami/mechanics.py`` + ``milcy/aero/benchmark.py``).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from milcy.origami._domain_archetypes import _LEADING_SWEEP_U, _REFERENCE_MAC_M
from milcy.origami._domain_core import (
    ARCHETYPE_DART,
    PACKET_CAMBER_M,
    SHEET_LENGTH_M,
    SHEET_WIDTH_M,
    Vec3,
    logger,
)
from milcy.origami._domain_mesh import OrigamiMesh

def apply_aeroelastic(
    mesh: OrigamiMesh, bend_deg: float = 0.0, twist_deg: float = 0.0
) -> OrigamiMesh:
    """Deform a mesh with the passive aero-elastic bending and twist.

    The deformation is driven by the per-vertex elastic weight (spanwise
    station of the wing) and twist weight (chordwise station), so the
    deformation is C1 continuous and the keel stays rigid.

    This is a **utility of the aero-elastic pipeline and of the unit tests**,
    not part of the production render path: the renderer keeps the mesh
    undeformed and transports the physical values to the shader instead
    (§A-15, the physics stays one-directional).  Calling it therefore changes
    the geometry on purpose and only where the caller asks for it.
    """
    if bend_deg == 0.0 and twist_deg == 0.0:
        return mesh
    bend = math.radians(bend_deg)
    twist = math.radians(twist_deg)
    positions: List[Vec3] = []
    for index, point in enumerate(mesh.positions):
        elastic = mesh.elastic_weights[index]
        chord = mesh.twist_weights[index]
        normal = mesh.normals[index]
        offset = elastic * elastic * bend * 0.25
        lateral = elastic * chord * twist
        positions.append(
            (
                point[0] + normal[0] * lateral,
                point[1] + normal[1] * lateral + offset,
                point[2] + normal[2] * lateral,
            )
        )
    mesh.positions = positions
    return mesh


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
