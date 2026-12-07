"""Regression tests for ISS-201: VLM interior seam chord pinch and AIC singular divergence."""

from __future__ import annotations

import numpy as np

from milcy.aero.vlm import VLMSolver, extract_vlm_panels_from_faces
from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.genome import fold_genome


def test_iss201_centerline_pinch_eliminated_and_mesh_convergent_for_elevons() -> None:
    """Symmetric keel with el=5..15 deg must stay well-conditioned and mesh-convergent across 8x4..16x8."""
    adapter = OrigamiAdapter()
    solver = VLMSolver(device="cpu")

    for el in (0.0, 5.0, 10.0, 15.0):
        cfg = ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=3, taper_ratio=0.62, nose_length_ratio=0.28, nose_ballast_g=1.2),
            wing=ParametricWingSpec(wingspan_ratio=0.76, dihedral_deg=6.5, elevon_left_deg=el, elevon_right_deg=el),
        )
        cand = adapter.compile_candidate(cfg, candidate_id=f"iss201-sym-el-{el}")
        assert cand.geometry is not None and cand.raw_genome is not None
        folded = fold_genome(cand.raw_genome, paper_gsm=100.0)
        geom = cand.geometry

        cl_alphas: list[float] = []
        for ns, nc in ((8, 4), (10, 5), (12, 6), (16, 8)):
            panels = extract_vlm_panels_from_faces(folded.faces, n_span=ns, n_chord=nc)
            aic = solver._build_aic(panels)
            cond = float(np.linalg.cond(aic))
            pol = solver.evaluate_mesh(
                folded.faces,
                geom.cg_m,
                geom.planform_area_m2,
                geom.chord_m,
                geom.wingspan_m,
                n_span=ns,
                n_chord=nc,
            )

            assert cond < 100.0, f"el={el} {ns}x{nc}: AIC ill-conditioned (cond={cond:.1f})"
            assert abs(pol.cl0) < 1.0, f"el={el} {ns}x{nc}: cl0 diverged ({pol.cl0:.4f})"
            assert abs(pol.cm0) < 0.5, f"el={el} {ns}x{nc}: cm0 diverged ({pol.cm0:.4f})"
            assert 1.4 <= pol.cl_alpha <= 2.2, f"el={el} {ns}x{nc}: cl_alpha distorted ({pol.cl_alpha:.4f})"

            # Root panels must not stretch diagonally across the chord (> 60 mm) due to seam pinch
            root_panels = [p for p in panels if abs(float(p.bound_a[2])) < 1e-6 or abs(float(p.bound_b[2])) < 1e-6]
            assert root_panels
            max_root_dx = max(abs(float(p.bound_b[0] - p.bound_a[0])) for p in root_panels)
            assert max_root_dx < 0.06, f"el={el} {ns}x{nc}: root bound vortex pinched (max_dx={max_root_dx:.4f}m)"

            # Adjacent main-wing strips must share identical bound-vortex endpoints (Helmholtz continuity)
            strips_by_z: dict[float, list] = {}
            for pn in panels:
                zm_key = round(float(pn.collocation[2]), 5)
                strips_by_z.setdefault(zm_key, []).append(pn)
            ordered_strips = [strips_by_z[k] for k in sorted(strips_by_z)]
            max_gap = max(
                float(np.linalg.norm(ordered_strips[j][ic].bound_b - ordered_strips[j + 1][ic].bound_a))
                for j in range(len(ordered_strips) - 1)
                if len(ordered_strips[j]) == nc and len(ordered_strips[j + 1]) == nc
                for ic in range(nc)
            )
            assert max_gap < 1.0e-6, f"el={el} {ns}x{nc}: shared vertex discontinuity ({max_gap:.6f}m)"
            if ns >= 10:
                cl_alphas.append(pol.cl_alpha)

        # Mesh convergence across 10x5, 12x6, 16x8: spread must remain tight (< 5%)
        rel_spread = (max(cl_alphas) - min(cl_alphas)) / min(cl_alphas)
        assert rel_spread < 0.05, f"el={el}: cl_alpha failed mesh convergence ({cl_alphas})"


def test_iss201_asymmetric_keel_seam_no_pinch_or_helmholtz_discontinuity() -> None:
    """Asymmetric keel (crease_offset_u=0.52, seam at z!=0) must not pinch or break Helmholtz continuity."""
    adapter = OrigamiAdapter()
    solver = VLMSolver(device="cpu")

    for el in (0.0, 5.0, 10.0):
        cfg = ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=3, taper_ratio=0.62, nose_length_ratio=0.28, nose_ballast_g=1.2),
            keel=ParametricKeelSpec(keel_depth_ratio=0.08, crease_offset_u=0.52),
            wing=ParametricWingSpec(wingspan_ratio=0.76, dihedral_deg=6.5, elevon_left_deg=el, elevon_right_deg=el),
        )
        cand = adapter.compile_candidate(cfg, candidate_id=f"iss201-asym-el-{el}")
        assert cand.geometry is not None and cand.raw_genome is not None
        folded = fold_genome(cand.raw_genome, paper_gsm=100.0)
        geom = cand.geometry

        for ns, nc in ((10, 5), (12, 6), (16, 8)):
            panels = extract_vlm_panels_from_faces(folded.faces, n_span=ns, n_chord=nc)
            aic = solver._build_aic(panels)
            cond = float(np.linalg.cond(aic))
            pol = solver.evaluate_mesh(
                folded.faces,
                geom.cg_m,
                geom.planform_area_m2,
                geom.chord_m,
                geom.wingspan_m,
                n_span=ns,
                n_chord=nc,
            )

            assert cond < 100.0, f"asym el={el} {ns}x{nc}: AIC diverged (cond={cond:.1f})"
            assert abs(pol.cl0) < 1.0, f"asym el={el} {ns}x{nc}: cl0 diverged ({pol.cl0:.4f})"
            assert abs(pol.cm0) < 0.5, f"asym el={el} {ns}x{nc}: cm0 diverged ({pol.cm0:.4f})"
            assert 1.4 <= pol.cl_alpha <= 2.2, f"asym el={el} {ns}x{nc}: cl_alpha distorted ({pol.cl_alpha:.4f})"

            max_gap = max(
                float(np.linalg.norm(panels[j * nc + ic].bound_b - panels[(j + 1) * nc + ic].bound_a))
                for j in range(ns - 1)
                for ic in range(nc)
            )
            assert max_gap < 1.0e-4, f"asym el={el} {ns}x{nc}: Helmholtz gap ({max_gap:.6f}m)"


def test_iss201_outer_wingtip_taper_preserved() -> None:
    """Ratio guard must apply only to interior edges so tapered outer wingtips are not distorted."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=3, taper_ratio=0.45, nose_length_ratio=0.28, nose_ballast_g=1.2),
        wing=ParametricWingSpec(wingspan_ratio=0.55, has_winglet=False, dihedral_deg=4.0, elevon_left_deg=0.0, elevon_right_deg=0.0),
    )
    cand = adapter.compile_candidate(cfg, candidate_id="iss201-taper-tip")
    assert cand.raw_genome is not None
    folded = fold_genome(cand.raw_genome, paper_gsm=100.0)
    ns, nc = 10, 5
    panels = extract_vlm_panels_from_faces(folded.faces, n_span=ns, n_chord=nc)
    # Compare outer-edge chord vs inner-edge chord of the leftmost tip strip (j=0)
    tip_strip = panels[:nc]
    outer_chord = float(tip_strip[0].bound_a[0] - tip_strip[-1].bound_a[0])
    inner_chord = float(tip_strip[0].bound_b[0] - tip_strip[-1].bound_b[0])
    assert outer_chord < inner_chord, (
        f"Tapered outer tip should remain shorter than inner edge (outer={outer_chord:.4f}, inner={inner_chord:.4f})"
    )
