"""Stage A audit verification regression tests (T001-T006)."""

from __future__ import annotations

import pytest

from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter, check_uncut_continuity
from milcy.origami.domain import SHEET_LENGTH_M, SHEET_WIDTH_M


@pytest.mark.parametrize("ku", [0.48, 0.49, 0.50, 0.51, 0.52])
@pytest.mark.parametrize("el_pair", [(-10.0, -10.0), (5.0, -5.0), (10.0, 10.0)])
def test_t001_asymmetric_keel_preserves_a4_area_and_mass(ku: float, el_pair: tuple[float, float]) -> None:
    """T001: Elevon clipping uses actual keel center plane z_keel, preserving A4 area and 4.9896g mass."""
    a4_area = SHEET_WIDTH_M * SHEET_LENGTH_M
    a4_mass_kg = a4_area * 0.080
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.65, nose_length_ratio=0.28, nose_ballast_g=0.0),
        keel=ParametricKeelSpec(keel_depth_ratio=0.08, crease_offset_u=ku),
        wing=ParametricWingSpec(
            wingspan_ratio=0.65,
            dihedral_deg=4.0,
            elevon_left_deg=el_pair[0],
            elevon_right_deg=el_pair[1],
            has_winglet=True,
            winglet_angle_deg=60.0,
        ),
        paper_gsm=80.0,
    )
    cand = OrigamiAdapter().compile_candidate(cfg, include_macro=False)
    folded = cand._folded_cache[1]
    assert cand.geometry is not None
    assert abs(folded.total_area_m2 - a4_area) < 1.0e-12
    assert abs(cand.geometry.mass_kg - a4_mass_kg) < 1.0e-12
    ok_u, gap_m, _ = check_uncut_continuity(folded.pattern, allow_elevon_slit=False)
    assert ok_u and gap_m < 1.0e-6
    assert cand.metadata.get("tier0_valid") is True


def test_t002_csg_union_stl_has_zero_degenerate_normals_and_watertight_edges(tmp_path) -> None:
    """T002: csg_union=True applies manifold-preserving simplify(1e-5) with zero zero-normals and watertight edges."""
    import numpy as np
    from milcy.cfd.stl_export import export_candidate_to_stl

    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.65, nose_length_ratio=0.28, nose_ballast_g=0.0),
        keel=ParametricKeelSpec(keel_depth_ratio=0.08),
        wing=ParametricWingSpec(wingspan_ratio=0.65, dihedral_deg=4.0, elevon_left_deg=3.0, elevon_right_deg=3.0, has_winglet=True),
        paper_gsm=80.0,
    )
    cand = OrigamiAdapter().compile_candidate(cfg, candidate_id="t002_csg", include_macro=False)
    stl_p, _ = export_candidate_to_stl(cand, tmp_path, thickness_m=0.0008, csg_union=True, strict_csg=True)
    lines = stl_p.read_text(encoding="utf-8").splitlines()
    edge_counts: dict[tuple[tuple[int, int, int], tuple[int, int, int]], int] = {}
    zero_n = 0
    tri_count = 0

    def _vk(v: np.ndarray) -> tuple[int, int, int]:
        return (round(float(v[0]) * 1e7), round(float(v[1]) * 1e7), round(float(v[2]) * 1e7))

    i = 0
    while i < len(lines):
        if lines[i].strip().startswith("facet normal"):
            tri_count += 1
            n = np.array([float(x) for x in lines[i].split()[2:5]])
            v0 = np.array([float(x) for x in lines[i + 2].split()[1:4]])
            v1 = np.array([float(x) for x in lines[i + 3].split()[1:4]])
            v2 = np.array([float(x) for x in lines[i + 4].split()[1:4]])
            if float(np.linalg.norm(n)) < 0.5:
                zero_n += 1
            ks = (_vk(v0), _vk(v1), _vk(v2))
            for a, b in ((ks[0], ks[1]), (ks[1], ks[2]), (ks[2], ks[0])):
                ek = (a, b) if a < b else (b, a)
                edge_counts[ek] = edge_counts.get(ek, 0) + 1
            i += 7
        else:
            i += 1

    assert tri_count > 0
    assert zero_n == 0
    assert sum(1 for c in edge_counts.values() if c == 1) == 0
    assert sum(1 for c in edge_counts.values() if c > 2) == 0


def test_t003_6dof_polar_guards_and_vlm_nonfinite_vertices() -> None:
    """T003: 6DoF rejects invalid/anti-damped/negative-cd0/None polars; VLM rejects non-finite vertices."""
    from dataclasses import replace
    from milcy.aero.flight_6dof import LightweightFlight6DoF
    from milcy.aero.vlm import VLMPolar, VLMSolver

    sim = LightweightFlight6DoF(device="cpu")
    base = VLMPolar(
        cl0=0.15, cl_alpha=2.8, cm0=0.02, cm_alpha=-0.35, cd0=0.05, induced_k=0.18,
        cl_max=0.95, stall_alpha_deg=18.0, panel_count=32,
        ref_area_m2=0.025, ref_chord_m=0.18, ref_span_m=0.16,
        static_margin_norm=0.12, dihedral_deg=4.0, elevon_deg=2.0, valid=True,
    )
    ok_res = sim.simulate_batch([base], [0.005], [8.0], duration_s=1.0)[0]
    assert ok_res.status != "invalid_input" and ok_res.distance_m > 0.0

    # Inviscid cd0_const=0.0 boundary must pass
    inviscid_p = replace(base, cd0_const=0.0, cd0_lam=0.03, cd0_re_form=0.02)
    inv_res = sim.simulate_batch([inviscid_p], [0.005], [8.0], duration_s=1.0)[0]
    assert inv_res.status != "invalid_input" and inv_res.distance_m > 0.0

    # Invalid polars must be rejected cleanly without raising TypeError
    for bad_polar in (
        replace(base, valid=False),
        replace(base, cm_alpha_dot=2.0),
        replace(base, cd0_lam=-0.5),
        replace(base, cd0_lam=float("nan")),
        replace(base, cd0_re_form=-0.01),
        replace(base, cd0_const=-0.01),
        replace(base, cm_q=None),  # type: ignore[arg-type]
    ):
        res = sim.simulate_batch([bad_polar], [0.005], [8.0], duration_s=1.0)[0]
        assert res.status == "invalid_input" and res.crashed is True

    # VLM must reject NaN/Inf vertices with valid=False
    bad_face = type("_F", (), {
        "poly3d": [(0.0, 0.0, 0.0), (0.1, 0.0, float("nan")), (0.0, 0.0, 0.1)],
        "group": "wing_r",
    })()
    vlm = VLMSolver()
    pol = vlm.evaluate_mesh([bad_face], cg_m=(0.05, 0.0, 0.0), ref_area_m2=0.02, ref_chord_m=0.15, ref_span_m=0.15)
    assert pol.valid is False


def test_t004_nonfinite_benchmark_and_clamp_propagation() -> None:
    """T004: Explicit NaN/Inf fail closed in benchmark factors and propagate through _clamp/behavior descriptor."""
    import math
    from milcy.aero.benchmark import (
        DeterministicFlightBenchmark,
        stall_and_zoom_factor,
        static_pitch_stability_factor,
    )
    from milcy.aero.vlm import VLMPolar
    from milcy.interfaces import AirframeGeometry
    from milcy.origami.compiler import _clamp as comp_clamp
    from milcy.origami.layout import _clamp as lay_clamp
    from milcy.search.mutation import _clamp as mut_clamp

    pol = VLMPolar(
        cl0=0.1, cl_alpha=2.5, cm0=0.02, cm_alpha=-0.3, cd0=0.05, induced_k=0.2,
        cl_max=0.9, stall_alpha_deg=18.0, panel_count=16,
        ref_area_m2=0.02, ref_chord_m=0.15, ref_span_m=0.15,
        static_margin_norm=0.1, dihedral_deg=4.0, elevon_deg=2.0, valid=True,
    )
    assert stall_and_zoom_factor(pol, float("nan"), 2.0, 1.5) == 0.0
    assert stall_and_zoom_factor(pol, 1.6, float("inf"), 1.5) == 0.0
    assert static_pitch_stability_factor(float("nan")) == 0.0
    assert static_pitch_stability_factor(-0.025, cl_alpha=float("nan")) == 0.0
    assert static_pitch_stability_factor(-0.025, cl_alpha=2.5, cn_beta=float("nan")) == 0.0
    assert static_pitch_stability_factor(-0.025, cl_alpha=2.5, cl_beta=float("inf")) == 0.0
    # Valid cl_alpha is None fallback preserved
    assert static_pitch_stability_factor(-0.025, cl_alpha=None) == 1.0

    with pytest.raises(ValueError, match="perturbation_weight"):
        DeterministicFlightBenchmark(perturbation_weight=float("nan"))

    geom = AirframeGeometry(
        mass_kg=0.005, wing_area_m2=0.02, wingspan_m=0.16, chord_m=0.18, aspect_ratio=1.28,
        cg_m=(0.05, 0.0, 0.0), keel_height_m=0.015, keel_length_m=0.15, keel_layers=4, step_count=16,
    )
    bd = geom.compute_behavior_descriptor(stability=float("nan"))
    assert bd.is_finite() is False

    for fn in (comp_clamp, lay_clamp, mut_clamp):
        assert math.isnan(fn(float("nan"), 0.0, 1.0))


def test_t005_nelder_mead_cli_grid_bool_and_calibration_guards() -> None:
    """T005: Projected/finite simplex, top_k<0, grid bins/ranges, np.bool_ guards, and calibration validation."""
    import math
    import numpy as np
    from milcy.aero.benchmark import DeterministicFlightBenchmark
    from milcy.cfd.calibration import CFDCalibrationPoint, fit_calibration_from_cfd_dataset
    from milcy.cli import run_pipeline
    from milcy.origami.geometry_utils import validate_flat_foldable_vertex
    from milcy.search.grid import MAPElitesGridArchive
    from milcy.trim.nelder_mead import NelderMeadTrimOptimizer

    # 1. Nelder-Mead non-finite input and Tier-0 fail return projected finite coordinates
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=1.0, dt=0.005, device="cpu")
    opt = NelderMeadTrimOptimizer(adapter=adapter, benchmark=bench, elevon_bounds=(-4.0, 8.0), dihedral_bounds=(0.0, 8.0))
    cand_ok = adapter.compile_candidate(ParametricOrigamiConfig(), include_macro=False)
    cost_nan, pt_nan, _ = opt._evaluate_point(float("nan"), 3.0, cand_ok)
    assert math.isfinite(cost_nan) and all(math.isfinite(x) for x in pt_nan)
    assert -4.0 <= pt_nan[0] <= 8.0 and 0.0 <= pt_nan[1] <= 8.0
    # Tier-0 fail (ballast > 0) must return clamped coordinates, not unclamped (99.0, -50.0)
    cfg_bad = ParametricOrigamiConfig(nose=ParametricNoseSpec(nose_ballast_g=1.0))
    cand_bad = adapter.compile_candidate(cfg_bad, include_macro=False)
    _, pt_bad, _ = opt._evaluate_point(99.0, -50.0, cand_bad)
    assert pt_bad == (8.0, 0.0)

    # 2. CLI top_k < 0 rejected
    with pytest.raises(ValueError, match="top_k"):
        run_pipeline(top_k=-1)

    # 3. Grid bins <= 0 and invalid ranges rejected
    with pytest.raises(ValueError, match="bins"):
        MAPElitesGridArchive(bins=(0, 6, 6))
    with pytest.raises(ValueError, match="ranges"):
        MAPElitesGridArchive(ranges=((0.24, 0.14), (0.0, 0.3), (0.62, 1.25)))
    with pytest.raises(ValueError, match="ranges"):
        MAPElitesGridArchive(ranges=((float("nan"), 0.24), (0.0, 0.3), (0.62, 1.25)))

    # 4. np.bool_ rejected in geometry_utils
    ok_v, _ = validate_flat_foldable_vertex(
        [math.pi / 2] * 4,
        [np.bool_(True), np.bool_(True), np.bool_(True), -1],  # type: ignore[list-item]
    )
    assert ok_v is False

    # 5. Calibration validates ar > 0, speed_mps > 0, reynolds > 0, and rejects np.bool_
    bad_pt = CFDCalibrationPoint(
        candidate_id="c1", speed_mps=8.0, alpha_deg=4.0, reynolds=-100.0, ar=1.2,
        vlm_cl=0.2, vlm_cd=0.05, vlm_cm=-0.01, cfd_cl=0.2, cfd_cd=0.06, cfd_cm=-0.01,
    )
    with pytest.raises(ValueError, match="reynolds"):
        fit_calibration_from_cfd_dataset([bad_pt], _run_cv=False)
    bad_ar = CFDCalibrationPoint(
        candidate_id="c1", speed_mps=8.0, alpha_deg=4.0, reynolds=50000.0, ar=0.0,
        vlm_cl=0.2, vlm_cd=0.05, vlm_cm=-0.01, cfd_cl=0.2, cfd_cd=0.06, cfd_cm=-0.01,
    )
    with pytest.raises(ValueError, match="ar"):
        fit_calibration_from_cfd_dataset([bad_ar], _run_cv=False)
