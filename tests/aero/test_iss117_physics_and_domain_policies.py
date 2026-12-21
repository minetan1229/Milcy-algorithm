from __future__ import annotations

from dataclasses import replace

import pytest

from milcy.aero.flight_6dof import _safe_symmetric_inertia_inv
from milcy.interfaces import EvaluationMetric, ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter


def test_iss117_inertia_triangle_inequality_enforced() -> None:
    """Rigid-body inertia triangle inequality must reject unphysical tensors and accept valid ones."""
    mat, inv = _safe_symmetric_inertia_inv(1.0e-6, 6.0e-7, 6.0e-7, 0.0, 0.0, 0.0)
    assert mat.shape == (3, 3) and inv.shape == (3, 3)

    with pytest.raises(ValueError, match="triangle inequality"):
        _safe_symmetric_inertia_inv(1.0e-6, 1.5e-7, 1.5e-7, 0.0, 0.0, 0.0)

    with pytest.raises(ValueError, match="triangle inequality"):
        _safe_symmetric_inertia_inv(2.0e-7, 2.0e-7, 1.0e-6, 0.0, 0.0, 0.0)

    with pytest.raises(ValueError, match="positive and finite"):
        _safe_symmetric_inertia_inv(0.0, 1.0e-6, 1.0e-6, 0.0, 0.0, 0.0)


def test_iss117_evaluation_metric_windless_energy_speed_bound() -> None:
    """Windless mean speed exceeding sqrt(v0^2 + 2*g*h0) + 0.5 must yield zero score."""
    # v0=8.0, h0=1.5 -> v_max = sqrt(64 + 29.42) = 9.665 m/s -> limit = 10.165 m/s
    valid_metric = EvaluationMetric(
        speed_mps=8.0,
        flight_time_s=2.0,
        max_ld_ratio=6.0,
        steady_glide_fraction=0.8,
        stability=0.9,
        distance_m=15.0,  # mean speed = 7.5 m/s <= 10.165
        max_altitude_m=1.5,
        landed=True,
        crashed=False,
        diverged=False,
        status="landed",
    )
    assert valid_metric.deterministic_score > 0.0

    cheat_metric = replace(valid_metric, distance_m=30.0)  # mean speed = 15.0 m/s > 10.165
    assert cheat_metric.deterministic_score == 0.0


def test_iss117_out_of_domain_gene_policy_clamp_vs_strict() -> None:
    """Formalized domain_policy='clamp' clamps finite out-of-domain genes; 'strict' raises ValueError."""
    base = ParametricOrigamiConfig()
    ood_cfg = replace(
        base,
        nose=replace(base.nose, fold_count=10, nose_length_ratio=0.90),
        wing=replace(base.wing, wingspan_ratio=1.20),
    )

    clamp_adapter = OrigamiAdapter(domain_policy="clamp")
    cand = clamp_adapter.compile_candidate(ood_cfg, candidate_id="iss117-clamp", include_macro=False)
    assert cand.metadata["domain_policy"] == "clamp"
    assert set(cand.metadata["clamped_genes"]) == {
        "nose.fold_count",
        "nose.nose_length_ratio",
        "wing.wingspan_ratio",
    }
    assert cand.config.nose.fold_count == 6
    assert cand.config.nose.nose_length_ratio == pytest.approx(0.55)
    assert cand.config.wing.wingspan_ratio == pytest.approx(0.88)

    strict_adapter = OrigamiAdapter(domain_policy="strict")
    with pytest.raises(ValueError, match="Out-of-domain gene"):
        strict_adapter.compile_candidate(ood_cfg, candidate_id="iss117-strict", include_macro=False)
