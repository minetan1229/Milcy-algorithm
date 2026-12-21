"""Regression tests for ISS-601: non-finite (NaN/Inf) and non-physical paper_gsm guardrails."""

from __future__ import annotations

import math

import numpy as np
import pytest

from milcy.aero.aeroelastic import orthotropic_spanwise_modulus
from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.vlm import VLMSolver
from milcy.interfaces import (
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from milcy.origami.genome import fold_genome
from milcy.search.surrogate import RBFSurrogateModel
from milcy.trim.nelder_mead import NelderMeadTrimOptimizer


def test_iss601_glitch1_nan_grain_and_tissue_gsm_rejected() -> None:
    """GLITCH #1: 15gsm + grain_angle_deg=NaN must fail Tier 0 and benchmark safely."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark()
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, nose_ballast_g=0.0),
        wing=ParametricWingSpec(
            wingspan_ratio=0.75,
            dihedral_deg=3.5,
            elevon_left_deg=1.5,
            elevon_right_deg=1.5,
        ),
        paper_gsm=15.0,
        grain_angle_deg=float("nan"),
    )
    cand = adapter.compile_candidate(cfg, candidate_id="glitch1", include_macro=False)
    ok, reasons = validate_tier0(cand)
    assert not ok
    assert any("paper_gsm" in r for r in reasons)
    assert any("grain_angle_deg" in r for r in reasons)

    res = bench.evaluate_candidate(cand)
    assert not res.valid
    assert res.composite_score == 0.0

    # Also verify compute_aeroelastic_flex directly when called with NaN/Inf grain
    cand_ok = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="base", include_macro=False)
    polar = bench.build_polar(cand_ok, speed_mps=8.0)
    cand_ok.config = ParametricOrigamiConfig(grain_angle_deg=float("nan"))
    tip, dih, stiff = bench.compute_aeroelastic_flex(cand_ok, polar, speed_mps=10.0)
    assert (tip, dih, stiff) == (1.0, 30.0, 0.0)


def test_iss601_part2_1_inf_grain_no_math_domain_error() -> None:
    """Part 2 #1: grain_angle_deg=inf must not raise ValueError: math domain error."""
    assert math.isnan(orthotropic_spanwise_modulus(4.5e9, 1.8, float("inf")))
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark()
    cand = adapter.compile_candidate(
        ParametricOrigamiConfig(grain_angle_deg=float("inf")),
        candidate_id="inf-grain",
        include_macro=False,
    )
    assert cand.metadata["tier0_valid"] is False
    res = bench.evaluate_candidate(cand)
    assert not res.valid
    assert res.composite_score == 0.0


def test_iss601_glitch2_nan_ballast_no_free_1_5g() -> None:
    """GLITCH #2: nose_ballast_g=NaN must not grant 1.5g ballast and must fail Tier 0."""
    adapter = OrigamiAdapter()
    base = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="base", include_macro=False)
    nan_b = adapter.compile_candidate(
        ParametricOrigamiConfig(nose=ParametricNoseSpec(nose_ballast_g=float("nan"))),
        candidate_id="nan-ballast",
        include_macro=False,
    )
    assert nan_b.metadata["tier0_valid"] is False
    assert nan_b.geometry is not None and base.geometry is not None
    assert math.isclose(nan_b.geometry.mass_kg, base.geometry.mass_kg, rel_tol=1e-9)


def test_iss601_part2_7_negative_and_tiny_paper_gsm_rejected() -> None:
    """Part 2 #7: negative or sub-50gsm paper_gsm must fail Tier 0."""
    adapter = OrigamiAdapter()
    for bad_gsm in (-100.0, 0.0, 1e-6, 15.0, 49.9, 300.0, float("nan"), float("inf")):
        cand = adapter.compile_candidate(
            ParametricOrigamiConfig(paper_gsm=bad_gsm),
            candidate_id=f"gsm-{bad_gsm}",
            include_macro=False,
        )
        ok, _ = validate_tier0(cand)
        assert not ok, f"Expected paper_gsm={bad_gsm} to fail Tier 0"


def test_iss601_part2_4_vlm_zero_speed_and_nan_inputs() -> None:
    """Part 2 #4: VLM must return valid=False without ZeroDivisionError or NaN polars."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig()
    cand = adapter.compile_candidate(cfg, candidate_id="vlm-guard", include_macro=False)
    assert cand.geometry is not None
    folded = fold_genome(cand.raw_genome, paper_gsm=cfg.paper_gsm)
    vlm = VLMSolver()

    p_zero = vlm.evaluate_mesh(
        folded.faces,
        cand.geometry.cg_m,
        cand.geometry.planform_area_m2,
        cand.geometry.chord_m,
        cand.geometry.wingspan_m,
        speed_mps=0.0,
    )
    assert not p_zero.valid

    p_nan_spd = vlm.evaluate_mesh(
        folded.faces,
        cand.geometry.cg_m,
        cand.geometry.planform_area_m2,
        cand.geometry.chord_m,
        cand.geometry.wingspan_m,
        speed_mps=float("nan"),
    )
    assert not p_nan_spd.valid

    p_nan_cg = vlm.evaluate_mesh(
        folded.faces,
        (float("nan"), 0.0, 0.0),
        cand.geometry.planform_area_m2,
        cand.geometry.chord_m,
        cand.geometry.wingspan_m,
        speed_mps=8.0,
    )
    assert not p_nan_cg.valid


def test_iss601_part2_8_surrogate_and_nelder_mead_guards() -> None:
    """Part 2 #8: Surrogate returns finite fallback; Nelder-Mead rejects inverted bounds and clamps NaN."""
    surr = RBFSurrogateModel()
    base = ParametricOrigamiConfig()
    for i in range(6):
        c = ParametricOrigamiConfig(
            wing=ParametricWingSpec(elevon_left_deg=float(i) * 0.5, elevon_right_deg=float(i) * 0.5)
        )
        surr.observe(c, 0.5 + 0.05 * i, feasible=True)

    nan_cfg = ParametricOrigamiConfig(paper_gsm=float("nan"), grain_angle_deg=float("inf"))
    mu, std = surr.predict([base, nan_cfg])
    pf = surr.predict_feasibility([base, nan_cfg])
    assert np.all(np.isfinite(mu)) and np.all(np.isfinite(std))
    assert float(mu[1]) == 0.0
    assert np.all(np.isfinite(pf))
    assert float(pf[1]) == 0.0

    with pytest.raises(ValueError, match="elevon_bounds"):
        NelderMeadTrimOptimizer(elevon_bounds=(10.0, -5.0))
    with pytest.raises(ValueError, match="dihedral_bounds"):
        NelderMeadTrimOptimizer(dihedral_bounds=(8.0, 2.0))

    opt = NelderMeadTrimOptimizer(max_iter=2, max_restarts=0, elevon_bounds=(-4.0, 6.0))
    adapter = OrigamiAdapter()
    cand_nan_e = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(elevon_left_deg=float("nan"), elevon_right_deg=2.0)),
        candidate_id="nan-e",
        include_macro=False,
    )
    res = opt.optimize_trim(cand_nan_e)
    assert math.isfinite(res.optimal_elevon_deg)
    assert -4.0 <= res.optimal_elevon_deg <= 6.0
