"""Regression tests for Cluster 01 (Physics Core & Anti-Cheat Invariants): T-01, T-02, T-03."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest


from milcy.aero.benchmark import DeterministicFlightBenchmark, stall_and_zoom_factor
from milcy.aero.vlm import VLMPolar
from milcy.interfaces import (
    AirframeGeometry,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter


def _sample_geometry(**overrides) -> AirframeGeometry:
    base = dict(
        mass_kg=0.005,
        wing_area_m2=0.02,
        wingspan_m=0.14,
        chord_m=0.20,
        aspect_ratio=0.98,
        cg_m=(0.02, 0.0, 0.0),
        keel_height_m=0.02,
        keel_length_m=0.15,
        keel_layers=2,
        step_count=16,
        planform_area_m2=0.02,
        planform_aspect_ratio=0.98,
    )
    base.update(overrides)
    return AirframeGeometry(**base)


def _sample_polar(**overrides) -> VLMPolar:
    base = dict(
        cl0=0.20,
        cl_alpha=2.50,
        cd0=0.025,
        induced_k=0.20,
        cm0=0.02,
        cm_alpha=-0.25,
        cl_max=1.10,
        stall_alpha_deg=18.0,
        panel_count=30,
        static_margin_norm=0.10,
        ref_area_m2=0.02,
        ref_chord_m=0.20,
        ref_span_m=0.14,
    )
    base.update(overrides)
    return VLMPolar(**base)


# ---------------------------------------------------------------------------
# T-01: NaN promotion in descriptor/stall & stale high_fidelity_lattice tag
# ---------------------------------------------------------------------------


def test_t01_descriptor_rejects_nan_and_nonpositive_geometry() -> None:
    g_ok = _sample_geometry()
    bd_nan_stab = g_ok.compute_behavior_descriptor(stability=float("nan"))
    assert math.isnan(bd_nan_stab.static_stability)
    assert not bd_nan_stab.is_finite()

    bd_inf_stab = g_ok.compute_behavior_descriptor(stability=float("inf"))
    assert math.isnan(bd_inf_stab.static_stability)
    assert not bd_inf_stab.is_finite()

    for bad_area in (float("nan"), float("inf"), 0.0, -0.01):
        bd = _sample_geometry(wing_area_m2=bad_area).compute_behavior_descriptor(stability=0.5, use_planform=False)
        assert not bd.is_finite(), f"wing_area_m2={bad_area} must produce non-finite descriptor"

    for bad_chord in (float("nan"), float("inf"), 0.0, -0.1):
        bd = _sample_geometry(chord_m=bad_chord).compute_behavior_descriptor(stability=0.5, use_planform=False)
        assert not bd.is_finite(), f"chord_m={bad_chord} must produce non-finite descriptor"

    bd_nan_pf = _sample_geometry(planform_area_m2=float("nan")).compute_behavior_descriptor(
        stability=0.5, use_planform=True
    )
    assert not bd_nan_pf.is_finite()


def test_t01_stall_and_zoom_factor_rejects_nonfinite_inputs() -> None:
    p = _sample_polar()
    assert stall_and_zoom_factor(p, float("nan"), 1.6) == 0.0
    assert stall_and_zoom_factor(p, 1.6, float("nan")) == 0.0
    assert stall_and_zoom_factor(p, 1.6, 1.6, launch_alt_m=float("nan")) == 0.0
    assert stall_and_zoom_factor(replace(p, cm0=float("nan")), 1.6, 1.6) == 0.0
    assert stall_and_zoom_factor(replace(p, cm_alpha=float("nan")), 1.6, 1.6) == 0.0
    assert stall_and_zoom_factor(replace(p, stall_alpha_deg=float("nan")), 1.6, 1.6) == 0.0
    assert stall_and_zoom_factor(p, float("inf"), 1.6) == 0.0


def test_t01_evaluate_high_fidelity_clears_stale_tag_on_buckling() -> None:
    adapter = OrigamiAdapter()
    # Thin paper + no winglet reliably triggers aeroelastic buckling (tip_ratio > 0.60)
    cfg = ParametricOrigamiConfig(
        wing=ParametricWingSpec(has_winglet=False),
        paper_gsm=80.0,
    )
    cand = adapter.compile_candidate(cfg, candidate_id="t01-buckle")
    cand.metadata["vlm_polar"] = {"high_fidelity_lattice": [12, 6]}

    bench = DeterministicFlightBenchmark(device="cpu", duration_s=2.0)
    res = bench.evaluate_high_fidelity(cand)
    assert not res.valid
    assert res.low_speed.status == "aeroelastic_buckled"
    assert "high_fidelity_lattice" not in cand.metadata.get("vlm_polar", {})


# ---------------------------------------------------------------------------
# T-02: flight_6dof inertia PD/triangle invariants & None/bool/invalid guards
# ---------------------------------------------------------------------------


def test_t02_flight6dof_rejects_none_polar_fields_without_typeerror() -> None:
    from milcy.aero.flight_6dof import LightweightFlight6DoF

    sim = LightweightFlight6DoF(device="cpu")
    p_base = _sample_polar()
    for field in ("cl_p", "cm_q", "cn_r", "ref_speed_mps", "polhamus_kv"):
        p_bad = replace(p_base, **{field: None})
        res = sim.simulate(p_bad, mass_kg=0.005, launch_speed_mps=8.0, duration_s=1.0)
        assert res.status == "invalid_input", f"{field}=None must return invalid_input"


def test_t02_flight6dof_rejects_invalid_rho_gravity_bool_and_neg_kv() -> None:
    from milcy.aero.flight_6dof import LightweightFlight6DoF

    for bad_rho in (0.0, -1.225, float("nan"), True):
        with pytest.raises(ValueError):
            LightweightFlight6DoF(rho=bad_rho, device="cpu")
    for bad_g in (0.0, -9.8, float("nan"), False):
        with pytest.raises(ValueError):
            LightweightFlight6DoF(gravity=bad_g, device="cpu")

    sim = LightweightFlight6DoF(device="cpu")
    p_base = _sample_polar()
    assert sim.simulate(p_base, mass_kg=True, launch_speed_mps=8.0, duration_s=1.0).status == "invalid_input"
    assert sim.simulate(p_base, mass_kg=0.005, launch_speed_mps=True, duration_s=1.0).status == "invalid_input"
    assert (
        sim.simulate(replace(p_base, polhamus_kv=-2.0), mass_kg=0.005, launch_speed_mps=8.0, duration_s=1.0).status
        == "invalid_input"
    )


def test_t02_flight6dof_enforces_inertia_pd_triangle_and_preserves_tiny_pd() -> None:
    from milcy.aero.flight_6dof import LightweightFlight6DoF, _safe_symmetric_inertia_inv

    sim = LightweightFlight6DoF(device="cpu")
    p_base = _sample_polar()

    # Non-PD (Sylvester minor Ixx*Iyy - Ixy^2 < 0)
    res_nonpd = sim.simulate(
        p_base,
        mass_kg=0.005,
        launch_speed_mps=8.0,
        duration_s=1.0,
        inertia_kg_m2=(1.0e-5, 1.0e-5, 1.5e-5),
        inertia_products_kg_m2=(2.0e-5, 0.0, 0.0),
    )
    assert res_nonpd.status == "invalid_input"

    # Synthetic PD diagonal inertia (ISS-205 stiffness compatibility) must be accepted
    res_pd_syn = sim.simulate(
        p_base,
        mass_kg=0.005,
        launch_speed_mps=8.0,
        duration_s=1.0,
        inertia_kg_m2=(1.0e-6, 1.5e-7, 1.5e-7),
    )
    assert res_pd_syn.status != "invalid_input"

    # Non-PD 3D inertia where 2x2 minor > 0 but det(I) <= 0 must be rejected
    res_det3 = sim.simulate(
        p_base,
        mass_kg=0.005,
        launch_speed_mps=8.0,
        duration_s=1.0,
        inertia_kg_m2=(1.0e-5, 1.0e-5, 1.0e-5),
        inertia_products_kg_m2=(0.0, 8.0e-6, 8.0e-6),
    )
    assert res_det3.status == "invalid_input"

    # Bool inside inertia tuple
    res_bool = sim.simulate(
        p_base,
        mass_kg=0.005,
        launch_speed_mps=8.0,
        duration_s=1.0,
        inertia_kg_m2=(True, 1.0e-5, 1.0e-5),
    )
    assert res_bool.status == "invalid_input"

    # Tiny valid PD inertia must preserve off-diagonal Ixy (not zeroed by absolute 1e-9 threshold)
    mat, _ = _safe_symmetric_inertia_inv(5.0e-10, 5.0e-10, 5.0e-10, 2.0e-10, 0.0, 0.0)
    assert abs(float(mat[0, 1]) - 2.0e-10) < 1.0e-15


# ---------------------------------------------------------------------------
# T-03: VLM degenerate panels/vortex cores & unified solve_alpha/batch path
# ---------------------------------------------------------------------------


def test_t03_vlm_zero_span_bound_vortex_no_nan() -> None:
    import numpy as np
    from milcy.aero.vlm import VLMPanel, VLMSolver

    solver = VLMSolver(device="cpu")
    p_degen = VLMPanel(
        collocation=np.array([0.05, 0.0, 0.02], dtype=float),
        normal=np.array([0.0, 1.0, 0.0], dtype=float),
        bound_a=np.array([0.0, 0.0, 0.0], dtype=float),
        bound_b=np.array([0.0, 0.0, 0.0], dtype=float),
        area=1.0e-4,
        chord=0.05,
    )
    cl, cdi, cm, cl_r, cn_y = solver.solve_alpha(
        [p_degen], None, 5.0, 8.0, (0.0, 0.0, 0.0), 0.02, 0.1, 0.1
    )
    assert all(math.isfinite(x) for x in (cl, cdi, cm, cl_r, cn_y))


def test_t03_vlm_evaluate_mesh_negative_grid_returns_invalid() -> None:
    from milcy.aero.vlm import VLMSolver
    from milcy.origami.domain import FoldedFace

    solver = VLMSolver(device="cpu")
    face = FoldedFace(
        fid=0,
        poly3d=[(0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.1, 0.0, -0.1), (0.0, 0.0, -0.1)],
        normal=(0.0, 1.0, 0.0),
        front=True,
        level=0,
        group="wing_l",
        role="wing",
        parent=None,
        centroid3d=(0.05, 0.0, -0.05),
        area_m2=0.01,
    )
    pol_ns = solver.evaluate_mesh([face], (0.05, 0.0, 0.0), 0.01, 0.1, 0.1, n_span=-2, n_chord=3)
    assert pol_ns.valid is False
    pol_nc = solver.evaluate_mesh([face], (0.05, 0.0, 0.0), 0.01, 0.1, 0.1, n_span=4, n_chord=-1)
    assert pol_nc.valid is False


def test_t03_vlm_solve_alpha_and_batch_unified_guards_and_scale() -> None:
    import numpy as np
    from milcy.aero.vlm import VLMPanel, VLMSolver

    solver = VLMSolver(device="cpu")
    p_ok = VLMPanel(
        collocation=np.array([0.005, 0.0, 0.002], dtype=float),
        normal=np.array([0.0, 1.0, 0.0], dtype=float),
        bound_a=np.array([0.0, 0.0, 0.0], dtype=float),
        bound_b=np.array([0.0, 0.0, 0.004], dtype=float),
        area=1.0e-5,
        chord=0.0025,
    )
    # Empty panels, NaN alpha, non-positive ref dimensions must raise ValueError in both methods
    with pytest.raises(ValueError):
        solver.solve_alpha([], None, 4.0, 8.0, (0.0, 0.0, 0.0), 0.01, 0.1, 0.1)
    with pytest.raises(ValueError):
        solver.solve_alphas_batch([], None, [4.0], 8.0, (0.0, 0.0, 0.0), 0.01, 0.1, 0.1)
    with pytest.raises(ValueError):
        solver.solve_alpha([p_ok], None, float("nan"), 8.0, (0.0, 0.0, 0.0), 0.01, 0.1, 0.1)
    with pytest.raises(ValueError):
        solver.solve_alphas_batch([p_ok], None, [float("nan")], 8.0, (0.0, 0.0, 0.0), 0.01, 0.1, 0.1)
    with pytest.raises(ValueError):
        solver.solve_alpha([p_ok], None, 4.0, 8.0, (0.0, 0.0, 0.0), 0.0, 0.1, 0.1)
    with pytest.raises(ValueError):
        solver.solve_alphas_batch([p_ok], None, [4.0], 8.0, (0.0, 0.0, 0.0), -0.01, 0.1, 0.1)

    # Micro-scale reference dimensions must match between solve_alpha and solve_alphas_batch
    r_single = solver.solve_alpha([p_ok], None, 5.0, 8.0, (0.0, 0.0, 0.0), 1.0e-5, 2.5e-3, 4.0e-3)
    r_batch = solver.solve_alphas_batch([p_ok], None, [5.0], 8.0, (0.0, 0.0, 0.0), 1.0e-5, 2.5e-3, 4.0e-3)
    for k in range(5):
        assert abs(r_single[k] - r_batch[k][0]) < 1.0e-12
