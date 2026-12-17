"""Origami genome step meshes and aircraft config conversion."""

from __future__ import annotations

import dataclasses
import math
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from milcy.origami.domain import (
    build_pattern_mesh,
    compile_creases,
    mesh_payload,
)

if TYPE_CHECKING:
    from milcy.origami.genome import GenomeGeometry, OrigamiGenome


def genome_to_aircraft_config(
    geometry: GenomeGeometry,
    paper_gsm: float = 80.0,
    base: Optional[Any] = None,
    wingspan_m: Optional[float] = None,
) -> Any:
    """Build the ``AircraftConfig`` that matches a folded genome."""
    config: Any
    if base is None:
        config = SimpleNamespace()
    elif dataclasses.is_dataclass(base) and not isinstance(base, type):
        config = dataclasses.replace(base)
    else:
        config = base
    areal_density = max(float(paper_gsm), 1.0e-3) * 1.0e-3

    span = max(float(geometry.span_m), 1.0e-6)
    area = max(float(geometry.wing_area_m2), 1.0e-9)
    total_area = max(float(geometry.total_area_m2), 1.0e-9)

    fit = 1.0
    if wingspan_m is not None:
        wingspan_target = float(wingspan_m)
        if not math.isfinite(wingspan_target) or wingspan_target <= 0.0:
            raise ValueError(f"wingspan_m must be a finite positive number, got {wingspan_m!r}")
        fit = wingspan_target / span

    span_s = span * fit
    area_s = area * fit * fit
    total_area_s = total_area * fit * fit
    aspect = max((span_s * span_s) / area_s, 1.0e-3)
    taper = 0.5
    fit4 = fit * fit * fit * fit

    config.wingspan_m = span_s
    config.wing_area_m2 = area_s
    config.aspect_ratio = aspect
    config.taper_ratio = taper
    config.mass_kg = max(areal_density * total_area_s, 1.0e-9)
    config.sheet_area_m2 = total_area_s
    config.roll_inertia_kgm2 = max(float(geometry.roll_inertia_kgm2) * fit4, 1.0e-12)
    config.pitch_inertia_kgm2 = max(float(geometry.pitch_inertia_kgm2) * fit4, 1.0e-12)
    config.yaw_inertia_kgm2 = max(float(geometry.yaw_inertia_kgm2) * fit4, 1.0e-12)
    config.inertia_xy_kgm2 = float(geometry.inertia_tensor_kgm2[0][2]) * fit4
    config.inertia_xz_kgm2 = -float(geometry.inertia_tensor_kgm2[0][1]) * fit4
    config.inertia_yz_kgm2 = -float(geometry.inertia_tensor_kgm2[1][2]) * fit4
    return config


def step_meshes(
    genome: OrigamiGenome,
    alpha: float = 1.0,
    wingspan_m: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """The solid of every intermediate fold state."""
    from milcy.origami.genome import _group_order, genome_to_creases

    creases = genome_to_creases(genome)
    meshes = []
    order = _group_order(genome)
    for count in range(len(creases) + 1):
        pattern = compile_creases(creases[:count], genome.sheet, alpha, genome.key)
        mesh = build_pattern_mesh(pattern, alpha, 1.0, genome.key, group_order=order)
        meshes.append((count, mesh))

    factor = 1.0
    if wingspan_m is not None and float(wingspan_m) > 0.0 and meshes:
        final_mesh = meshes[-1][1]
        lo, hi = final_mesh.bounds()
        final_span = hi[2] - lo[2]
        if final_span > 1e-9:
            factor = float(wingspan_m) / final_span

    states: List[Dict[str, Any]] = []
    for count, mesh in meshes:
        if abs(factor - 1.0) > 1e-12:
            mesh.positions = [
                (float(p[0]) * factor, float(p[1]) * factor, float(p[2]) * factor)
                for p in mesh.positions
            ]
            mesh.paper_thickness_m *= factor
            mesh.layer_pitch_m *= factor
            mesh.scale *= factor
        payload = mesh_payload(mesh)
        payload["step_index"] = count
        payload["label"] = (
            "flat sheet"
            if count == 0
            else f"after step {count}: {genome.steps[count - 1].label}"
        )
        states.append(payload)
    return states
