"""Regression tests for ISS-402 vectorized VLM panel extraction equivalence."""

from __future__ import annotations

import math

import numpy as np
import pytest

from milcy.aero.vlm import (
    VLMPanel,
    VLMSolver,
    _point_in_tri_xz,
    _triangulate_faces,
    extract_vlm_panels_from_faces,
)
from milcy.interfaces import (
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.genome import fold_genome


def _reference_extract_lifting_panels_scalar(
    faces: list[object],
    elevon_deg: float = 0.0,
    n_span: int = 8,
    n_chord: int = 4,
    min_panel_area: float = 1.0e-5,
    elevon_chord_fraction: float = 0.20,
) -> list[VLMPanel]:
    """Reference scalar barycentric lifting-panel extractor matching pre-ISS-402 logic."""
    lifting_tris: list[tuple[np.ndarray, np.ndarray]] = []
    all_x: list[float] = []
    all_z: list[float] = []

    tris, n_vecs, n_mags = _triangulate_faces(faces)
    if len(tris) > 0:
        valid_m = 0.5 * n_mags >= min_panel_area
        norms = n_vecs / np.where(valid_m, n_mags, 1.0)[:, None]
        flip = norms[:, 1] < 0.0
        norms[flip] = -norms[flip]
        z_means = np.mean(tris[:, :, 2], axis=1)
        for idx in np.flatnonzero(valid_m):
            tri = tris[idx]
            normal = norms[idx]
            z_tri_mean = float(z_means[idx])
            if abs(z_tri_mean) > 0.015 and abs(float(normal[2])) > 0.42:
                continue
            if abs(normal[1]) < 0.25:
                continue
            lifting_tris.append((tri, normal))
            all_x.extend(tri[:, 0].tolist())
            all_z.extend(tri[:, 2].tolist())

    if not lifting_tris or not all_x or not all_z:
        return []

    x_min, x_max = min(all_x), max(all_x)
    z_min, z_max = min(all_z), max(all_z)
    if (z_max - z_min) < 1e-3 or (x_max - x_min) < 1e-3:
        return []

    def _sample_surface(px: float, pz: float) -> tuple[float, np.ndarray] | None:
        best_y = -1.0e9
        best_n: np.ndarray | None = None
        for tri, n_vec in lifting_tris:
            hit = _point_in_tri_xz(px, pz, tri)
            if hit is not None:
                u, v, w = hit
                y_val = float(u * tri[0, 1] + v * tri[1, 1] + w * tri[2, 1])
                if y_val > best_y:
                    best_y = y_val
                    best_n = n_vec
        if best_n is None:
            return None
        return best_y, best_n

    z_edges = np.linspace(z_min, z_max, n_span + 1)
    x_probes = np.linspace(x_min, x_max, 81)
    elevon_rad = math.radians(elevon_deg)

    def _probe_chord(z_val: float) -> tuple[float, float] | None:
        hits = [float(xp) for xp in x_probes if _sample_surface(float(xp), z_val) is not None]
        if len(hits) < 2:
            return None
        return max(hits), min(hits)

    z_span = z_max - z_min
    edge_chords: list[tuple[float, float] | None] = []
    for k in range(n_span + 1):
        z_probe = float(z_edges[k])
        if k == 0:
            z_probe = z_min + 1.0e-3 * z_span
        elif k == n_span:
            z_probe = z_max - 1.0e-3 * z_span
        edge_chords.append(_probe_chord(z_probe))

    panels: list[VLMPanel] = []
    el_start = 1.0 - max(0.05, min(0.50, float(elevon_chord_fraction)))

    for j in range(n_span):
        za, zb = float(z_edges[j]), float(z_edges[j + 1])
        zm, dz = 0.5 * (za + zb), zb - za
        mc = _probe_chord(zm)
        if mc is None or (mc[0] - mc[1]) < 8.0e-3 or abs(zm) < 0.25 * dz:
            eps_z = max(1.0e-3 * z_span, 0.10 * dz)
            cands = [c for c in (mc, _probe_chord(zm - eps_z), _probe_chord(zm + eps_z)) if c is not None]
            if cands:
                mc = (max(c[0] for c in cands), min(c[1] for c in cands))
        if mc is None:
            continue
        x_le_m, x_te_m = mc
        if (x_le_m - x_te_m) < 8.0e-3:
            continue

        ec_a, ec_b = edge_chords[j], edge_chords[j + 1]
        x_le_a, x_te_a = ec_a if ec_a is not None else (x_le_m, x_te_m)
        x_le_b, x_te_b = ec_b if ec_b is not None else (x_le_m, x_te_m)
        if (x_le_a - x_te_a) < 4.0e-3:
            x_le_a, x_te_a = x_le_m, x_te_m
        if (x_le_b - x_te_b) < 4.0e-3:
            x_le_b, x_te_b = x_le_m, x_te_m

        x_edges_a = np.linspace(x_le_a, x_te_a, n_chord + 1)
        x_edges_b = np.linspace(x_le_b, x_te_b, n_chord + 1)
        x_edges_m = 0.5 * (x_edges_a + x_edges_b)
        za_sample = z_min + 1.0e-3 * z_span if j == 0 else za
        zb_sample = z_max - 1.0e-3 * z_span if j == n_span - 1 else zb

        for ic in range(n_chord):
            xf_a, xb_a = float(x_edges_a[ic]), float(x_edges_a[ic + 1])
            xf_b, xb_b = float(x_edges_b[ic]), float(x_edges_b[ic + 1])
            xf, xb = float(x_edges_m[ic]), float(x_edges_m[ic + 1])
            dc = xf - xb
            if dc < 1.0e-4:
                continue
            x_qc_a = xf_a - 0.25 * (xf_a - xb_a)
            x_qc_b = xf_b - 0.25 * (xf_b - xb_b)
            x_tc = xf - 0.75 * dc

            samples = [
                _sample_surface(xf - 0.25 * dc, zm),
                _sample_surface(xf - 0.50 * dc, zm),
                _sample_surface(x_tc, zm),
            ]
            valid_s = [s for s in samples if s is not None]
            if not valid_s:
                eps_z_s = max(1.0e-3 * z_span, 0.10 * dz)
                for z_try in (zm - eps_z_s, zm + eps_z_s):
                    for x_try in (xf - 0.25 * dc, xf - 0.50 * dc, x_tc):
                        s_try = _sample_surface(x_try, z_try)
                        if s_try is not None:
                            valid_s.append(s_try)
            if not valid_s:
                continue

            yc = float(valid_s[-1][0])
            n_avg = np.mean(np.stack([s[1] for s in valid_s], axis=0), axis=0)
            n_norm = float(np.linalg.norm(n_avg))
            if n_norm < 1.0e-9:
                continue
            normal = (n_avg / n_norm).copy()

            ny_safe = max(abs(float(normal[1])), 0.50)
            dy_dz = -float(normal[2]) / ny_safe
            dy_dx = -float(normal[0]) / ny_safe
            sa_hit = _sample_surface(x_qc_a, za_sample)
            sb_hit = _sample_surface(x_qc_b, zb_sample)
            ya = (
                float(sa_hit[0])
                if (sa_hit is not None and float(np.dot(sa_hit[1], normal)) >= 0.85)
                else (yc + dy_dx * (x_qc_a - x_tc) + dy_dz * (za - zm))
            )
            yb = (
                float(sb_hit[0])
                if (sb_hit is not None and float(np.dot(sb_hit[1], normal)) >= 0.85)
                else (yc + dy_dx * (x_qc_b - x_tc) + dy_dz * (zb - zm))
            )

            area = dc * dz / ny_safe
            c_lo = float(ic) / float(n_chord)
            c_hi = float(ic + 1) / float(n_chord)
            el_overlap = max(0.0, min(c_hi, 1.0) - max(c_lo, el_start)) / max(c_hi - c_lo, 1.0e-9)
            if abs(elevon_rad) > 1e-6 and el_overlap > 1e-6:
                eff_el = elevon_rad * el_overlap
                ca = math.cos(eff_el)
                sa = math.sin(eff_el)
                nx = normal[0] * ca + normal[1] * sa
                ny = -normal[0] * sa + normal[1] * ca
                normal = np.array([nx, ny, normal[2]], dtype=float)
                normal /= max(float(np.linalg.norm(normal)), 1e-12)

            panels.append(
                VLMPanel(
                    bound_a=np.array([x_qc_a, ya, za], dtype=float),
                    bound_b=np.array([x_qc_b, yb, zb], dtype=float),
                    collocation=np.array([x_tc, yc, zm], dtype=float),
                    normal=normal,
                    area=float(area),
                    chord=float(dc),
                )
            )
    return panels


@pytest.mark.parametrize(
    ("cfg", "n_span", "n_chord", "elevon_deg"),
    [
        (ParametricOrigamiConfig(), 8, 4, 0.0),
        (ParametricOrigamiConfig(), 12, 6, 0.0),
        (ParametricOrigamiConfig(wing=ParametricWingSpec(has_winglet=False)), 10, 4, 0.0),
        (ParametricOrigamiConfig(wing=ParametricWingSpec(elevon_left_deg=12.0, elevon_right_deg=12.0)), 12, 4, 12.0),
        (
            ParametricOrigamiConfig(
                nose=ParametricNoseSpec(fold_count=5),
                wing=ParametricWingSpec(elevon_left_deg=-8.5, elevon_right_deg=-8.5),
            ),
            12,
            5,
            -8.5,
        ),
    ],
)
def test_vectorized_vlm_panel_extraction_matches_scalar_reference(
    cfg: ParametricOrigamiConfig,
    n_span: int,
    n_chord: int,
    elevon_deg: float,
) -> None:
    """Vectorized extract_vlm_panels_from_faces must match scalar barycentric reference."""
    adapter = OrigamiAdapter()
    candidate = adapter.compile_candidate(cfg, candidate_id="iss402-test")
    faces = fold_genome(candidate.raw_genome).faces

    expected = _reference_extract_lifting_panels_scalar(
        faces, elevon_deg=elevon_deg, n_span=n_span, n_chord=n_chord
    )
    actual_all = extract_vlm_panels_from_faces(
        faces, elevon_deg=elevon_deg, n_span=n_span, n_chord=n_chord
    )
    # Lifting panels come first in extract_vlm_panels_from_faces (winglets appended after).
    assert len(actual_all) >= len(expected)
    assert len(expected) > 0
    actual_lifting = actual_all[: len(expected)]

    for p_act, p_exp in zip(actual_lifting, expected, strict=True):
        assert np.allclose(p_act.bound_a, p_exp.bound_a, rtol=1e-12, atol=1e-12)
        assert np.allclose(p_act.bound_b, p_exp.bound_b, rtol=1e-12, atol=1e-12)
        assert np.allclose(p_act.collocation, p_exp.collocation, rtol=1e-12, atol=1e-12)
        assert np.allclose(p_act.normal, p_exp.normal, rtol=1e-12, atol=1e-12)
        assert np.isclose(p_act.area, p_exp.area, rtol=1e-12, atol=1e-12)
        assert np.isclose(p_act.chord, p_exp.chord, rtol=1e-12, atol=1e-12)


def test_vlm_solver_multi_speed_finite_after_vectorization() -> None:
    """VLMSolver end-to-end polar evaluation stays finite and physically consistent."""
    cfg = ParametricOrigamiConfig()
    adapter = OrigamiAdapter()
    candidate = adapter.compile_candidate(cfg, candidate_id="iss402-polar")
    geom = candidate.geometry
    faces = fold_genome(candidate.raw_genome).faces
    solver = VLMSolver()
    polars = solver.evaluate_mesh_multi_speed(
        faces,
        cg_m=geom.cg_m,
        ref_area_m2=geom.planform_area_m2,
        ref_chord_m=geom.chord_m,
        ref_span_m=geom.wingspan_m,
        speeds=(5.0, 10.0),
        elevon_deg=0.5 * (cfg.wing.elevon_left_deg + cfg.wing.elevon_right_deg),
        dihedral_deg=cfg.wing.dihedral_deg,
        n_span=12,
        n_chord=4,
    )
    assert len(polars) == 2
    for polar in polars:
        assert polar.valid
        assert polar.panel_count > 0
        assert math.isfinite(polar.cl0)
        assert math.isfinite(polar.cl_alpha) and polar.cl_alpha > 0.0
        assert math.isfinite(polar.cd0) and polar.cd0 > 0.0
        assert math.isfinite(polar.cm_alpha)
