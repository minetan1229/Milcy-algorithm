"""Regression tests for Audit 2026 T005: NaN coercion, elastica domain, and VLM batch floor parity."""

from __future__ import annotations

import math

import numpy as np
import pytest

from milcy.aero.aero_model import (
    evaluate_attached_aero,
    evaluate_attached_aero_scalar,
    induced_k_effective,
    polhamus_kv_effective,
)
from milcy.aero.aeroelastic import elastica_cantilever_tip
from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.vlm import VLMPanel, VLMSolver
from milcy.origami.layout import _clamp


def test_t005_aero_model_nan_propagation() -> None:
    assert math.isnan(polhamus_kv_effective(float("nan"), 1.0))
    assert math.isnan(induced_k_effective(0.8, float("nan"), 0.85))
    assert math.isnan(induced_k_effective(float("nan"), 0.8, 0.85))
    assert math.isnan(induced_k_effective(0.8, 0.8, float("nan")))

    # Nominal finite values stay exact
    k_nom = induced_k_effective(0.8, 0.85, 0.9)
    assert math.isclose(k_nom, 1.0 / (math.pi * 0.85 * 0.9 * 0.8), rel_tol=0.0, abs_tol=1e-15)
    kv_nom = polhamus_kv_effective(0.8, 1.0)
    assert math.isclose(kv_nom, 1.0 - 0.8 / 3.0, rel_tol=0.0, abs_tol=1e-15)


def test_t005_evaluate_attached_aero_scalar_inf_parity() -> None:
    for bad_alpha in (float("inf"), float("-inf"), float("nan")):
        s_out = evaluate_attached_aero_scalar(bad_alpha, 0.2, -0.05, 0.03, 0.4, 0.5, -0.1, cl_max=1.2)
        v_out = evaluate_attached_aero(np.array([bad_alpha]), 0.2, -0.05, 0.03, 0.4, 0.5, -0.1, cl_max=1.2)
        assert all(math.isnan(x) for x in s_out)
        assert all(math.isnan(float(x[0])) for x in v_out)

    # Finite parity
    s_fin = evaluate_attached_aero_scalar(0.12, 0.35, -0.04, 0.025, 0.42, 0.65, -0.08, cl_max=1.4)
    v_fin = evaluate_attached_aero(np.array([0.12]), 0.35, -0.04, 0.025, 0.42, 0.65, -0.08, cl_max=1.4)
    for sv, vv in zip(s_fin, v_fin):
        assert sv == float(vv[0])


def test_t005_elastica_rejects_non_positive_ei_and_semispan() -> None:
    for bad_L in (0.0, -0.1, float("-inf")):
        with pytest.raises(ValueError):
            elastica_cantilever_tip(bad_L, 1.0, 1.0e-3)
    for bad_ei in (0.0, -1.0e-3, float("-inf")):
        with pytest.raises(ValueError):
            elastica_cantilever_tip(0.1, 1.0, bad_ei)
    # +inf EI remains valid rigid limit
    z, y, th = elastica_cantilever_tip(0.1, 1.0, float("inf"))
    assert (z, y, th) == (0.1, 0.0, 0.0)


def test_t005_layout_clamp_propagates_nan() -> None:
    assert math.isnan(_clamp(float("nan"), -15.0, 15.0))
    assert math.isnan(_clamp(float("nan"), 0.05, 0.15))
    assert _clamp(0.10, 0.05, 0.15) == 0.10
    assert _clamp(-20.0, -15.0, 15.0) == -15.0
    assert _clamp(20.0, -15.0, 15.0) == 15.0


def test_t005_benchmark_rejects_non_finite_perturbation_weight() -> None:
    for bad_w in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="perturbation_weight"):
            DeterministicFlightBenchmark(perturbation_weight=bad_w)
    b = DeterministicFlightBenchmark(perturbation_weight=0.25)
    assert b.perturbation_weight == 0.25


def _make_single_panel(scale: float) -> list[VLMPanel]:
    c = 0.2 * scale
    b = 0.2 * scale
    bound_a = np.array([0.25 * c, 0.0, -0.5 * b], dtype=float)
    bound_b = np.array([0.25 * c, 0.0, 0.5 * b], dtype=float)
    collocation = np.array([0.75 * c, 0.0, 0.0], dtype=float)
    normal = np.array([0.0, 1.0, 0.0], dtype=float)
    return [
        VLMPanel(
            bound_a=bound_a,
            bound_b=bound_b,
            collocation=collocation,
            normal=normal,
            area=c * b,
            chord=c,
        )
    ]


@pytest.mark.parametrize("scale", [1.0, 1e-3])
def test_t005_vlm_solve_alphas_batch_matches_solve_alpha(scale: float) -> None:
    solver = VLMSolver()
    panels = _make_single_panel(scale)
    s_ref = (0.2 * scale) ** 2
    c_ref = 0.2 * scale
    b_ref = 0.2 * scale
    cg = (0.1 * scale, 0.0, 0.0)
    alphas = [-4.0, 0.0, 4.0, 8.0]

    cls, cdis, cms, rolls, yaws = solver.solve_alphas_batch(
        panels=panels,
        aic=None,
        alphas_deg=alphas,
        speed_mps=8.0,
        cg_m=cg,
        ref_area_m2=s_ref,
        ref_chord_m=c_ref,
        ref_span_m=b_ref,
    )
    for idx, alpha in enumerate(alphas):
        cl_s, cdi_s, cm_s, roll_s, yaw_s = solver.solve_alpha(
            panels=panels,
            aic=None,
            alpha_deg=alpha,
            speed_mps=8.0,
            cg_m=cg,
            ref_area_m2=s_ref,
            ref_chord_m=c_ref,
            ref_span_m=b_ref,
        )
        assert abs(cls[idx] - cl_s) <= 1e-15
        assert abs(cdis[idx] - cdi_s) <= 1e-15
        assert abs(cms[idx] - cm_s) <= 1e-15
        assert abs(rolls[idx] - roll_s) <= 1e-15
        assert abs(yaws[idx] - yaw_s) <= 1e-15
