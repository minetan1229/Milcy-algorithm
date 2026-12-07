"""Origami genome recipe instructions, SVG crease export, step meshes, and legacy handover.

Separated from milcy/origami/genome.py to keep the core folding/grip/penetration engine concise.
All symbols remain re-exported from milcy.origami.genome for full backward compatibility.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from milcy.origami.domain import (
    SHEET_LENGTH_M,
    SHEET_WIDTH_M,
    Vec2,
    build_pattern_mesh,
    compile_creases,
    mesh_payload,
)
from milcy.origami.genome import (
    LAYER_ORDER_ABOVE,
    LAYER_ORDER_BELOW,
    SYMMETRY_LEFT,
    SYMMETRY_SYMMETRIC,
    FoldStep,
    GenomeGeometry,
    GripReport,
    OrigamiGenome,
    _group_order,
    genome_to_creases,
)


def genome_to_aircraft_config(
    geometry: GenomeGeometry,
    paper_gsm: float = 80.0,
    base: Optional[Any] = None,
    wingspan_m: Optional[float] = None,
) -> Any:
    """Build the ``AircraftConfig`` that matches a folded genome.

    The geometry of the fold becomes the geometry of the flight model: the
    planform area and the span of the solid, the paper areal density for the
    mass and the inertia tensor of the folded sheet about its centre of
    gravity.

    ``wingspan_m`` applies the same two-stage fit used by the origami API
    (``api/routes/origami.py``): the fold is first generated on the
    sheet-width basis and the real span is measured, then every linear
    dimension is re-scaled so the folded wing span matches ``wingspan_m``.
    Areas scale with ``fit**2``, mass with ``fit**2`` (fixed areal density)
    and the inertia tensor with ``fit**4`` (mass ``fit**2`` times length
    squared ``fit**2``).  When omitted the measured span is used as-is.
    """
    import dataclasses
    from types import SimpleNamespace

    config: Any
    if base is None:
        config = SimpleNamespace()
    elif dataclasses.is_dataclass(base) and not isinstance(base, type):
        config = dataclasses.replace(base)
    else:
        config = base
    try:
        gsm_val = float(paper_gsm)
    except (TypeError, ValueError):
        gsm_val = 80.0
    if not math.isfinite(gsm_val) or gsm_val <= 0.0:
        gsm_val = 80.0
    areal_density = max(gsm_val, 20.0) * 1.0e-3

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


# --------------------------------------------------------------------------
# Recipe and visualisation
# --------------------------------------------------------------------------
def recipe_steps(
    genome: OrigamiGenome,
    geometry: Optional[GenomeGeometry] = None,
) -> List[Dict[str, Any]]:
    """The ordered table of folds a human has to perform.

    Every entry names the line, the sense (mountain / valley), the exact
    angle in degrees, the symmetry, the panels that move and the stack
    order, so the sheet can be folded from the recipe alone.
    """
    steps: List[Dict[str, Any]] = []
    for step in genome.steps:
        entry = step.to_dict()
        entry["instruction"] = _instruction(step)
        steps.append(entry)
    if geometry is not None:
        # Name the panels the crease really cuts.
        for index, step in enumerate(genome.steps):
            if index >= len(steps):
                break
            steps[index]["target_face_ids"] = [
                int(value) for value in _cut_faces(geometry, index)
            ]
    return steps


def _cut_faces(geometry: GenomeGeometry, step_index: int) -> List[int]:
    """Face ids the crease of ``step_index`` cuts, resolved by replaying.

    The programme is replayed up to (but not including) the step, and the
    crease is then tested against every panel with the very same split the
    folding engine uses, so the recipe names exactly the panels a human has
    to move.
    """
    from .domain import _crease_frame, _split_polygon_3d

    creases = genome_to_creases(geometry.genome)
    if step_index >= len(creases):
        return []
    prefix = compile_creases(creases[:step_index], geometry.genome.sheet, 1.0)
    crease = creases[step_index]
    cut: List[int] = []
    for face in prefix.faces:
        if crease.groups is not None and face.group not in crease.groups:
            continue
        origin, axis, side = _crease_frame(face, crease)
        plus, minus, shared = _split_polygon_3d(face.poly3d, origin, axis, side)
        if plus and minus and shared is not None:
            cut.append(int(face.fid))
    return cut


def _instruction(step: FoldStep) -> str:
    """The human readable instruction of one fold."""
    sense = "山折り" if step.mountain else "谷折り"
    if step.symmetry == SYMMETRY_SYMMETRIC:
        shape = "左右対称に"
    elif step.symmetry == SYMMETRY_LEFT:
        shape = "左側を"
    else:
        shape = "右側を"
    angle = abs(step.fold_angle_deg)
    text = f"{shape}{sense} {angle:.1f}°"
    if step.layer_order == LAYER_ORDER_ABOVE:
        text += "（-folded panel above-）"
    elif step.layer_order == LAYER_ORDER_BELOW:
        text += "（folded panel below）"
    return text


def recipe_markdown(
    genome: OrigamiGenome,
    geometry: Optional[GenomeGeometry] = None,
) -> str:
    """Render the fold programme as a Markdown table."""
    steps = recipe_steps(genome, geometry)
    lines: List[str] = []
    lines.append(f"# 折り手順 / Folding recipe - {genome.label}")
    lines.append("")
    lines.append(
        f"seed: `{genome.seed}`  |  strategy: `{genome.strategy}`  |  "
        f"steps: {len(steps)}  |  sheet: {SHEET_WIDTH_M * 1000:.0f} x "
        f"{SHEET_LENGTH_M * 1000:.0f} mm"
    )
    lines.append("")
    lines.append("| # | 折り線 (mm) | 種別 | 角度 | 対象パネル | 層順序 |")
    lines.append("|---|---|---|---|---|---|")
    for entry in steps:
        (p0, p1) = entry["crease_line_mm"]
        line = (
            f"({p0[0]:.1f}, {p0[1]:.1f}) -> ({p1[0]:.1f}, {p1[1]:.1f})"
        )
        sense = "山" if entry["fold_type"] == "mountain" else "谷"
        symmetry = {"symmetric": "左右対称", "left": "左", "right": "右"}[entry["symmetry"]]
        targets = ", ".join(str(value) for value in entry["target_face_ids"]) or "-"
        lines.append(
            f"| {entry['step_index']} | {line} | {symmetry}{sense} | "
            f"{entry['fold_angle_magnitude_deg']:.1f}° | {targets} | "
            f"{entry['layer_order']} |"
        )
    lines.append("")
    lines.append("## 展開図 / Crease pattern")
    lines.append("")
    import base64
    svg_b64 = base64.b64encode(crease_pattern_svg(genome).encode("utf-8")).decode("ascii")
    lines.append(f"![crease pattern](data:image/svg+xml;base64,{svg_b64})")
    return "\n".join(lines)


def crease_pattern_svg(
    genome: OrigamiGenome,
    width_px: int = 620,
    margin_px: int = 40,
) -> str:
    """Render the flat crease pattern as an SVG.

    Mountain folds are red, valley folds blue, the step number and the
    angle are written next to every line.  The sheet is drawn in its real
    aspect ratio, so the drawing can be printed and used as a template.
    """
    margin = float(margin_px)
    sheet_w = SHEET_WIDTH_M * 1000.0
    sheet_h = SHEET_LENGTH_M * 1000.0
    scale = min((width_px - 2.0 * margin) / sheet_w, (width_px * 1.45 - 2.0 * margin) / sheet_h)
    draw_w = sheet_w * scale
    draw_h = sheet_h * scale
    total_w = draw_w + 2.0 * margin
    total_h = draw_h + 2.0 * margin

    def to_canvas(point: Vec2) -> Tuple[float, float]:
        # Sheet space (u across, v along, nose at v = 1) -> canvas, nose up.
        return (margin + point[0] * draw_w, margin + (1.0 - point[1]) * draw_h)

    parts: List[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w:.0f}" '
        f'height="{total_h:.0f}" viewBox="0 0 {total_w:.0f} {total_h:.0f}" '
        f'font-family="DejaVu Sans, sans-serif">'
    )
    parts.append(
        f'<rect x="{margin:.1f}" y="{margin:.1f}" width="{draw_w:.1f}" '
        f'height="{draw_h:.1f}" fill="#fdfcf7" stroke="#202020" stroke-width="1.5"/>'
    )
    parts.append(
        f'<text x="{margin:.1f}" y="{margin - 12:.1f}" font-size="13" fill="#202020">'
        f"crease pattern - {len(genome.steps)} folds (seed {genome.seed})</text>"
    )
    for step in genome.steps:
        (p0, p1) = step.crease_line
        (x0, y0) = to_canvas(p0)
        (x1, y1) = to_canvas(p1)
        colour = "#c02020" if step.mountain else "#2050c0"
        parts.append(
            f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" '
            f'stroke="{colour}" stroke-width="2.0" stroke-dasharray="'
            f'{"6 4" if step.mountain else "2 4"}"/>'
        )
        mx = 0.5 * (x0 + x1)
        my = 0.5 * (y0 + y1)
        label = f"{step.step_index}: {abs(step.fold_angle_deg):.1f}°"
        parts.append(
            f'<text x="{mx + 4:.1f}" y="{my - 4:.1f}" font-size="11" fill="{colour}">'
            f"{label}</text>"
        )
    parts.append(
        '<text x="{:.1f}" y="{:.1f}" font-size="11" fill="#606060">'
        "red dashed = mountain (山折り), blue dotted = valley (谷折り)</text>".format(
            margin, total_h - 10.0
        )
    )
    parts.append("</svg>")
    return "".join(parts)


def step_meshes(
    genome: OrigamiGenome,
    alpha: float = 1.0,
    wingspan_m: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """The solid of every intermediate fold state.

    Index 0 is the flat sheet, index *n* the finished aeroplane.  The
    payload is the same vertex buffer format the 3D viewer already knows, so
    a slider can step through the folding one move at a time.

    When ``wingspan_m`` is supplied, the finished aeroplane (the last step)
    is scaled to match ``wingspan_m`` and the same scale factor is applied to
    every intermediate state so the progression animates at constant scale.
    """
    creases = genome_to_creases(genome)
    meshes = []
    order = _group_order(genome)
    for count in range(len(creases) + 1):
        pattern = compile_creases(creases[:count], genome.sheet, alpha, genome.key)
        mesh = build_pattern_mesh(pattern, alpha, 1.0, genome.key, group_order=order)
        meshes.append((count, mesh))

    factor = 1.0
    if wingspan_m is not None and float(wingspan_m) > 0.0 and meshes:
        # Measure the folded wing span of the final step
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


def genome_payload(
    genome: OrigamiGenome,
    geometry: Optional[GenomeGeometry] = None,
    grip: Optional[GripReport] = None,
) -> Dict[str, Any]:
    """The JSON payload of one genome (geometry, filter result and recipe)."""
    payload: Dict[str, Any] = {"genome": genome.to_dict()}
    if geometry is not None:
        payload["geometry"] = geometry.to_dict()
    if grip is not None:
        payload["grip"] = grip.to_dict()
    payload["recipe"] = recipe_steps(genome, geometry)
    return payload


