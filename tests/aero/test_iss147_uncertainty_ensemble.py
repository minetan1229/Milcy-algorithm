"""Tests for Issue #147 [5-2]: model-uncertainty ensemble rank stability & robust quantile objective."""
from __future__ import annotations

import math

import numpy as np

from tools.eval_model_uncertainty_ensemble import (
    build_default_uncertainty_ensemble,
    compute_robust_quantile_scores,
    evaluate_model_uncertainty_ensemble,
)


def test_build_default_ensemble_structure_and_determinism() -> None:
    ens1 = build_default_uncertainty_ensemble(n_posterior=4, seed=123, include_added_mass=True)
    ens2 = build_default_uncertainty_ensemble(n_posterior=4, seed=123, include_added_mass=True)
    assert len(ens1) == 11  # nominal + 3 grids + 2 cm_q + added_mass + 4 posterior
    assert [m.name for m in ens1] == [m.name for m in ens2]
    assert ens1[-1].calibration == ens2[-1].calibration

    names = {m.name: m for m in ens1}
    assert (names["vlm_8x4"].n_span, names["vlm_8x4"].n_chord) == (8, 4)
    assert (names["vlm_12x6"].n_span, names["vlm_12x6"].n_chord) == (12, 6)
    assert (names["vlm_16x8"].n_span, names["vlm_16x8"].n_chord) == (16, 8)
    assert math.isclose(names["cm_q_minus50"].calibration.cm_q_base, 0.5 * names["nominal_10x5"].calibration.cm_q_base)
    assert math.isclose(names["cm_q_plus50"].calibration.cm_q_base, 1.5 * names["nominal_10x5"].calibration.cm_q_base)
    assert names["added_mass_on"].enable_added_mass is True

    for m in ens1:
        if m.category == "posterior":
            assert 0.30 <= m.calibration.polhamus_kv <= 2.50
            assert 0.0 <= m.calibration.cd0_form_offset <= 0.030
            assert 0.35 <= m.calibration.oswald_efficiency_cap <= 0.90
            assert -0.05 <= m.calibration.x_ac_shift_c <= 0.08


def test_compute_robust_quantile_scores_monotonicity() -> None:
    mat = np.array(
        [
            [10.0, 11.0, 12.0, 13.0, 14.0],
            [2.0, 15.0, 16.0, 17.0, 18.0],
        ],
        dtype=np.float64,
    )
    out = compute_robust_quantile_scores(mat, quantile=0.10)
    assert np.all(out["min"] <= out["q10"] + 1e-12)
    assert np.all(out["q10"] <= out["q25"] + 1e-12)
    assert np.all(out["q25"] <= np.median(mat, axis=1) + 1e-12)
    # Design 0 is safer at q10 despite Design 1 having higher mean
    assert out["mean"][1] > out["mean"][0]
    assert out["robust_quantile"][0] > out["robust_quantile"][1]


def test_evaluate_model_uncertainty_ensemble_smoke() -> None:
    res = evaluate_model_uncertainty_ensemble(
        n_designs=4,
        n_posterior=2,
        seed=7,
        robust_quantile=0.10,
        include_added_mass=True,
    )
    assert res["n_evaluated"] == 4
    assert res["n_members"] == 9
    assert -1.0 <= res["mean_kendall_tau_vs_nominal"] <= 1.0
    assert -1.0 <= res["mean_pairwise_kendall_tau"] <= 1.0
    assert -1.0 <= res["mean_pairwise_spearman_rho"] <= 1.0
    assert len(res["designs"]) == 4
    for d in res["designs"]:
        assert d["min_score"] <= d["q10_score"] + 1e-9
        assert d["q10_score"] <= d["q25_score"] + 1e-9


def test_evaluate_model_uncertainty_ensemble_strict_v2_no_attr_error() -> None:
    res = evaluate_model_uncertainty_ensemble(n_designs=2, n_posterior=1, seed=7, strict_v2=True)
    assert res["strict_v2"] is True
    assert res["n_evaluated"] >= 1
