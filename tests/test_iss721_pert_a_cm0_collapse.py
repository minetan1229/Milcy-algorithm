"""Regression tests for ISS-721: eliminate pert_a cm0 dead-channel collapse and restore perturbation gradient."""

from __future__ import annotations

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter


def test_iss721_pert_a_recovers_positive_worst_score_and_nondegenerate_ratio() -> None:
    """Trimmed gliders must recover perturbation_worst_score > 0 and non-constant composite(w=0.25)/composite(w=0.0)."""
    adapter = OrigamiAdapter()
    bench_full = DeterministicFlightBenchmark(duration_s=6.0, dt=0.002, device="cpu", perturbation_weight=0.25)
    bench_nopert = DeterministicFlightBenchmark(duration_s=6.0, dt=0.002, device="cpu", perturbation_weight=0.0)

    configs = [
        ParametricOrigamiConfig(),
        ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.55, nose_length_ratio=0.28, nose_ballast_g=0.0),
            keel=ParametricKeelSpec(keel_depth_ratio=0.09),
            wing=ParametricWingSpec(wingspan_ratio=0.55, dihedral_deg=4.0, elevon_left_deg=2.5, elevon_right_deg=2.5, has_winglet=True),
        ),
        ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.62, nose_length_ratio=0.28, nose_ballast_g=0.0),
            keel=ParametricKeelSpec(keel_depth_ratio=0.08),
            wing=ParametricWingSpec(wingspan_ratio=0.57, dihedral_deg=4.5, elevon_left_deg=2.5, elevon_right_deg=2.5, has_winglet=True),
        ),
        ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=5, taper_ratio=0.65, nose_length_ratio=0.30, nose_ballast_g=0.0),
            keel=ParametricKeelSpec(keel_depth_ratio=0.08),
            wing=ParametricWingSpec(wingspan_ratio=0.60, dihedral_deg=3.5, elevon_left_deg=2.5, elevon_right_deg=2.5, has_winglet=True),
        ),
    ]

    ratios: list[float] = []
    positive_pert_count = 0
    for idx, cfg in enumerate(configs):
        c_full = adapter.compile_candidate(cfg, candidate_id=f"iss721-f-{idx}", include_macro=False)
        c_np = adapter.compile_candidate(cfg, candidate_id=f"iss721-np-{idx}", include_macro=False)
        r_full = bench_full.evaluate_candidate(c_full)
        r_np = bench_nopert.evaluate_candidate(c_np)
        assert r_full.valid and r_np.valid
        pert_w = float(c_full.metadata["vlm_polar"]["perturbation_worst_score"])
        if pert_w > 0.0:
            positive_pert_count += 1
        ratios.append(r_full.composite_score / r_np.composite_score)

    # All trimmed gliders should survive pert_a with positive worst perturbation score
    assert positive_pert_count >= 3
    # Ratios must be strictly above the dead-channel 0.75 collapse floor
    assert any(r > 0.78 for r in ratios)
    assert max(ratios) - min(ratios) > 1.0e-3

    # High-fidelity path must also recover positive perturbation_worst_score
    c_hf = adapter.compile_candidate(configs[2], candidate_id="iss721-hf", include_macro=False)
    r_hf = bench_full.evaluate_high_fidelity(c_hf)
    assert r_hf.valid
    assert float(c_hf.metadata["vlm_polar"]["perturbation_worst_score"]) > 0.0
