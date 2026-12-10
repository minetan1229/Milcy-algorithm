"""Regression tests for Cluster 01 (Physics Core & Anti-Cheat Invariants): T-01, T-02, T-03."""

from __future__ import annotations

import math
from dataclasses import replace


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
