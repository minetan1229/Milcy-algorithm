"""Regression tests for Cluster 01 audit tickets (T-01a, T-01b, T-02, T-03)."""

from __future__ import annotations

import math
from dataclasses import replace


from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar
from milcy.interfaces import AirframeGeometry, EvaluationMetric


def _base_polar(**overrides) -> VLMPolar:
    kwargs = dict(
        cl0=0.10,
        cl_alpha=3.0,
        cm0=0.02,
        cm_alpha=-0.30,
        cd0=0.03,
        induced_k=0.20,
        cl_max=1.10,
        stall_alpha_deg=18.0,
        panel_count=32,
        ref_area_m2=0.025,
        ref_chord_m=0.20,
        ref_span_m=0.14,
        static_margin_norm=0.35,
        dihedral_deg=5.0,
        cl_beta=-0.08,
    )
    kwargs.update(overrides)
    return VLMPolar(**kwargs)


# ---------------------------------------------------------------------------
# T-01a: flight_6dof.py & interfaces.py NaN clamp bypasses & VLMPolar guards
# ---------------------------------------------------------------------------
def test_t01a_6dof_rejects_nan_static_margin_and_invalid_polar_fields() -> None:
    sim_sc = LightweightFlight6DoF(device="cpu")
    sim_vec = LightweightFlight6DoF(device="cpu")
    sim_vec._SCALAR_FASTPATH_MAX_BATCH = 0

    bad_cases = [
        {"static_margin_norm": float("nan")},
        {"valid": False},
        {"cd0": -0.05},
        {"induced_k": -0.10},
        {"dihedral_deg": float("nan"), "cl_beta": None},
        {"cl_beta": float("nan")},
        {"cm_q": float("nan")},
        {"cl_p": float("nan")},
        {"cn_r": float("nan")},
        {"polhamus_kv": float("nan")},
        {"cm_alpha_dot": float("nan")},
        {"ref_speed_mps": float("nan")},
        {"cd0_re_exp": float("nan")},
    ]
    for ov in bad_cases:
        pol = _base_polar(**ov)
        r_sc = sim_sc.simulate(pol, 0.005, 8.0, duration_s=0.1)
        r_vc = sim_vec.simulate(pol, 0.005, 8.0, duration_s=0.1)
        assert r_sc.status == "invalid_input" and r_sc.diverged and r_sc.stability == 0.0, f"scalar failed for {ov}: {r_sc}"
        assert r_vc.status == "invalid_input" and r_vc.diverged and r_vc.stability == 0.0, f"vec failed for {ov}: {r_vc}"


def test_t01a_interfaces_non_finite_max_altitude_and_behavior_descriptor() -> None:
    m_nan_alt = EvaluationMetric(
        speed_mps=8.0,
        flight_time_s=3.0,
        max_ld_ratio=10.0,
        steady_glide_fraction=0.8,
        stability=0.8,
        distance_m=18.0,
        max_altitude_m=float("nan"),
        landed=True,
        crashed=False,
        diverged=False,
        status="landed",
    )
    assert m_nan_alt.deterministic_score == 0.0

    geom = AirframeGeometry(
        mass_kg=0.005,
        wing_area_m2=0.025,
        wingspan_m=0.14,
        chord_m=0.20,
        aspect_ratio=0.784,
        cg_m=(0.0, 0.0, 0.0),
        keel_height_m=0.02,
        keel_length_m=0.20,
        keel_layers=4,
        step_count=10,
    )
    bd_nan_stab = geom.compute_behavior_descriptor(stability=float("nan"))
    assert math.isnan(bd_nan_stab.static_stability)
    assert not bd_nan_stab.is_finite()

    geom_nan_area = replace(geom, wing_area_m2=float("nan"))
    bd_nan_area = geom_nan_area.compute_behavior_descriptor(stability=0.5)
    assert not bd_nan_area.is_finite()


# ---------------------------------------------------------------------------
# T-01b: benchmark.py NaN guards in stall_and_zoom_factor & static_pitch_stability_factor
# ---------------------------------------------------------------------------
def test_t01b_benchmark_nan_guards() -> None:
    from milcy.aero.benchmark import stall_and_zoom_factor, static_pitch_stability_factor

    pol_ok = _base_polar()
    assert stall_and_zoom_factor(_base_polar(cm0=float("nan")), 1.5, 1.5) == 0.05
    assert stall_and_zoom_factor(_base_polar(cm_alpha=float("nan")), 1.5, 1.5) == 0.05
    assert stall_and_zoom_factor(_base_polar(stall_alpha_deg=float("nan")), 1.5, 1.5) == 0.05
    assert stall_and_zoom_factor(pol_ok, float("nan"), 1.5) == 0.05
    assert stall_and_zoom_factor(pol_ok, 1.5, float("inf")) == 0.05
    assert stall_and_zoom_factor(pol_ok, 1.5, 1.5, launch_alt_m=float("nan")) == 0.05

    assert static_pitch_stability_factor(-0.3, cl_alpha=float("nan")) == 0.02
    assert static_pitch_stability_factor(-0.3, cl_alpha=float("inf")) == 0.02
    assert static_pitch_stability_factor(float("nan"), cl_alpha=3.0) == 0.02


# ---------------------------------------------------------------------------
# T-02: 6DoF passivity, pure sideslip orthogonality, inertia SPD, fail-closed tier0
# ---------------------------------------------------------------------------
def test_t02_inertia_spd_rejects_nonfinite_and_nonpositive() -> None:
    import pytest
    from milcy.aero.flight_6dof import _safe_symmetric_inertia_inv

    with pytest.raises(ValueError):
        _safe_symmetric_inertia_inv(float("nan"), 1e-5, 1e-5, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        _safe_symmetric_inertia_inv(1e-5, 1e-5, 1e-5, float("inf"), 0.0, 0.0)
    with pytest.raises(ValueError):
        _safe_symmetric_inertia_inv(-1e-5, 1e-5, 1e-5, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        _safe_symmetric_inertia_inv(0.0, 1e-5, 1e-5, 0.0, 0.0, 0.0)


def test_t02_pure_sideslip_orthogonality_and_scalar_vec_parity() -> None:
    # At pure sideslip (v_body = (0, 0, +4)), e_Y must be (0, 0, 0) so cy_beta exerts zero force along v_hat
    sim_sc = LightweightFlight6DoF(gravity=0.0, device="cpu")
    sim_vec = LightweightFlight6DoF(gravity=0.0, device="cpu")
    sim_vec._SCALAR_FASTPATH_MAX_BATCH = 0

    p_lo = _base_polar(cl0=0.0, cl_alpha=0.0, cm0=0.0, cm_alpha=0.0, cl_beta=0.0, cn_beta=0.0, cy_beta=-0.2)
    p_hi = _base_polar(cl0=0.0, cl_alpha=0.0, cm0=0.0, cm_alpha=0.0, cl_beta=0.0, cn_beta=0.0, cy_beta=-5.0)
    kw = dict(mass_kg=0.005, launch_speed_mps=5.0, wind_mps=(5.0, 0.0, -4.0), duration_s=0.02, dt=0.002)
    r_lo_sc = sim_sc.simulate(p_lo, **kw)
    r_hi_sc = sim_sc.simulate(p_hi, **kw)
    r_lo_vc = sim_vec.simulate(p_lo, **kw)
    r_hi_vc = sim_vec.simulate(p_hi, **kw)
    assert math.isclose(r_lo_sc.distance_m, r_hi_sc.distance_m, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(r_lo_vc.distance_m, r_hi_vc.distance_m, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(r_lo_sc.distance_m, r_lo_vc.distance_m, rel_tol=1e-12, abs_tol=1e-12)


def test_t02_rotational_damping_passivity_under_weak_damping_high_cl() -> None:
    # Weak cl_p=-0.06, cn_r=-0.015 with high CL=1.2 would have positive eigenvalue in D_sym without passivity scaling
    sim_sc = LightweightFlight6DoF(gravity=0.0, device="cpu")
    sim_vec = LightweightFlight6DoF(gravity=0.0, device="cpu")
    sim_vec._SCALAR_FASTPATH_MAX_BATCH = 0
    pol = _base_polar(
        cl0=1.2, cl_alpha=0.0, cm0=0.0, cm_alpha=0.0, cl_max=1.5,
        cl_p=-0.06, cn_r=-0.015, cl_beta=0.0, cn_beta=0.0, cy_beta=0.0,
        cl_roll0=0.001, cn_yaw0=0.001,
    )
    r_sc = sim_sc.simulate(pol, mass_kg=0.005, launch_speed_mps=12.0, inertia_kg_m2=(1e-6, 1e-6, 1e-6), duration_s=1.0, dt=0.002)
    r_vc = sim_vec.simulate(pol, mass_kg=0.005, launch_speed_mps=12.0, inertia_kg_m2=(1e-6, 1e-6, 1e-6), duration_s=1.0, dt=0.002)
    assert not r_sc.diverged and not r_vc.diverged
    assert math.isclose(r_sc.distance_m, r_vc.distance_m, rel_tol=1e-12, abs_tol=1e-12)


def test_t02_robustness_fail_closed_when_tier0_valid_missing() -> None:
    from milcy.eval.robustness import RobustnessEvaluator
    from milcy.interfaces import AircraftCandidate, ParametricOrigamiConfig

    cand = AircraftCandidate(candidate_id="missing_tier0", config=ParametricOrigamiConfig(), step_count=10, metadata={})
    rep = RobustnessEvaluator(device="cpu").evaluate(cand)
    assert rep.overall_robustness_score == 0.0
    assert rep.details.get("error") == "tier0_invalid"


# ---------------------------------------------------------------------------
# T-03: benchmark.py evaluate_batch multi-speed VLM SSOT parity
# ---------------------------------------------------------------------------
def test_t03_evaluate_batch_matches_vlm_multi_speed_cd0_ssot() -> None:
    from milcy.aero.benchmark import DeterministicFlightBenchmark
    from milcy.interfaces import ParametricOrigamiConfig
    from milcy.origami.adapter import OrigamiAdapter
    from milcy.origami.compiler import folded_nose_thickness_m
    from milcy.origami.genome import fold_genome
    from milcy.origami.layout import compute_origami_layout_params

    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig()
    cand = adapter.compile_candidate(cfg, candidate_id="t03_ssot")
    assert cand.geometry is not None
    bench = DeterministicFlightBenchmark(device="cpu", duration_s=1.0)
    res = bench.evaluate(cand)
    assert res.valid

    layout = compute_origami_layout_params(cfg)
    folded = fold_genome(cand.raw_genome, paper_gsm=cfg.paper_gsm)
    geom = cand.geometry
    p_low, p_mid = bench.vlm.evaluate_mesh_multi_speed(
        faces=folded.faces,
        cg_m=geom.cg_m,
        ref_area_m2=geom.planform_area_m2 or geom.wing_area_m2,
        ref_chord_m=geom.chord_m,
        ref_span_m=geom.wingspan_m,
        speeds=(bench.LOW_SPEED_MPS, bench.MID_SPEED_MPS),
        elevon_deg=0.0,
        dihedral_deg=float(layout.dihedral),
        n_span=10,
        n_chord=5,
        layer_count=int(getattr(geom, "keel_layers", 4) or 4),
        nose_thickness_m=folded_nose_thickness_m(paper_gsm=float(cfg.paper_gsm), fold_count=int(layout.fold_count)),
    )
    meta = cand.metadata["vlm_polar"]
    assert math.isclose(meta["cd0_low"], p_low.cd0, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(meta["cd0_mid"], p_mid.cd0, rel_tol=1e-12, abs_tol=1e-12)
