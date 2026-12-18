"""Regression & verification tests for Issue #90: opt-in GP MLE hyperparameter tuning and Stage 2 component-wise Re scaling."""

from __future__ import annotations

import math
import random

import numpy as np

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter
from milcy.search.mutation import mutate_parametric_config
from milcy.search.surrogate import RBFSurrogateModel


def test_iss90_surrogate_default_preserves_v1_length_scale() -> None:
    """Default RBFSurrogateModel preserves frozen v1 length_scale=0.65 and tune_hyperparams=False."""
    model = RBFSurrogateModel()
    assert model.length_scale == 0.65
    assert model.tune_hyperparams is False


def test_iss90_surrogate_mle_tuning_improves_lml_and_stays_bounded() -> None:
    """Opt-in MLE tuning adapts length_scale and noise_var within safe bounds and improves LML."""
    rng = random.Random(90)
    base = ParametricOrigamiConfig()
    cfgs = [mutate_parametric_config(base, rng=rng) for _ in range(28)]

    # Smooth synthetic target depending on wingspan & nose_length_ratio
    def _target(c: ParametricOrigamiConfig) -> float:
        return 0.5 + 0.4 * (c.wing.wingspan_ratio - 0.65) - 0.3 * (c.nose.nose_length_ratio - 0.30)

    # Mis-specified initial length_scale=0.10 should be corrected upward by bounded MLE
    model_fixed = RBFSurrogateModel(length_scale=0.10, noise_var=0.05, tune_hyperparams=False)
    model_mle = RBFSurrogateModel(length_scale=0.10, noise_var=0.05, tune_hyperparams=True, min_mle_samples=16)
    for c in cfgs[:24]:
        y = _target(c)
        model_fixed.observe(c, y, feasible=True)
        model_mle.observe(c, y, feasible=True)

    mu_f, std_f = model_fixed.predict(cfgs[24:])
    mu_m, std_m = model_mle.predict(cfgs[24:])
    assert np.all(np.isfinite(mu_m)) and np.all(np.isfinite(std_m))
    assert 0.35 <= model_mle.length_scale <= 2.50
    assert 0.02 <= model_mle.noise_var <= 0.25
    assert model_mle.log_marginal_likelihood is not None
    assert model_fixed.log_marginal_likelihood is not None
    assert model_mle.log_marginal_likelihood > model_fixed.log_marginal_likelihood
    # Predictions should be strictly better than mis-specified l=0.10
    y_test = np.array([_target(c) for c in cfgs[24:]], dtype=np.float64)
    rmse_f = float(np.sqrt(np.mean((mu_f - y_test) ** 2)))
    rmse_m = float(np.sqrt(np.mean((mu_m - y_test) ** 2)))
    assert rmse_m <= rmse_f


def test_iss90_stage2_component_re_scaling_matches_physical_law_without_extra_vlm() -> None:
    """Opt-in Stage 2 component-wise C_D0(Re) scaling scales laminar/form/const parts at 6 & 10 m/s with 0 extra VLM calls."""
    adapter = OrigamiAdapter()
    cand_v1 = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss90-v1", include_macro=False)
    cand_comp = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss90-comp", include_macro=False)

    bench_v1 = DeterministicFlightBenchmark(device="cpu", use_component_re_scaling=False)
    bench_comp = DeterministicFlightBenchmark(device="cpu", use_component_re_scaling=True)

    assert bench_v1.use_component_re_scaling is False
    assert bench_comp.use_component_re_scaling is True

    vlm_calls = 0
    orig_build = bench_comp.build_polar

    def _counted_build(*args, **kwargs):
        nonlocal vlm_calls
        vlm_calls += 1
        return orig_build(*args, **kwargs)

    bench_comp.build_polar = _counted_build  # type: ignore[method-assign]

    res_v1 = bench_v1.evaluate(cand_v1)
    res_comp = bench_comp.evaluate(cand_comp)
    assert res_v1.valid and res_comp.valid
    assert vlm_calls == 1, f"Expected exactly 1 VLM call in Stage 2, got {vlm_calls}"

    pol_ref = bench_comp.build_polar(cand_comp, speed_mps=8.0)
    assert pol_ref.cd0_lam is not None and pol_ref.cd0_re_form is not None and pol_ref.cd0_const is not None
    re_exp = float(bench_comp.vlm.calibration.cd0_re_exp)
    exp_cd0_low = max(
        pol_ref.cd0_lam * ((8.0 / bench_comp.LOW_SPEED_MPS) ** 0.5)
        + pol_ref.cd0_re_form * ((8.0 / bench_comp.LOW_SPEED_MPS) ** re_exp)
        + pol_ref.cd0_const,
        0.008,
    )
    exp_cd0_mid = max(
        pol_ref.cd0_lam * ((8.0 / bench_comp.MID_SPEED_MPS) ** 0.5)
        + pol_ref.cd0_re_form * ((8.0 / bench_comp.MID_SPEED_MPS) ** re_exp)
        + pol_ref.cd0_const,
        0.008,
    )
    meta_comp = cand_comp.metadata["vlm_polar"]
    assert math.isclose(float(meta_comp["cd0_low"]), exp_cd0_low, rel_tol=1.0e-6)
    assert math.isclose(float(meta_comp["cd0_mid"]), exp_cd0_mid, rel_tol=1.0e-6)
    # Laminar (Re^-0.5) increases cd0 more strongly at 6 m/s than uniform re_exp power-law
    assert float(meta_comp["cd0_low"]) > float(meta_comp["cd0_mid"])
