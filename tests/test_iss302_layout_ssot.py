"""Regression tests for ISS-302: benchmark VLM & aeroelasticity must use clamped layout SSOT."""

from __future__ import annotations

import math

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter


def test_iss302_unclamped_dihedral_matches_clamped_layout_ssot() -> None:
    """dihedral_deg=45/-15 must produce identical cl_beta and score to clamped +15/-5."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark()

    c15 = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(dihedral_deg=15.0, has_winglet=False, elevon_left_deg=1.5, elevon_right_deg=1.5)),
        candidate_id="d15",
        include_macro=False,
    )
    c45 = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(dihedral_deg=45.0, has_winglet=False, elevon_left_deg=1.5, elevon_right_deg=1.5)),
        candidate_id="d45",
        include_macro=False,
    )
    p15 = bench.build_polar(c15)
    p45 = bench.build_polar(c45)
    assert p15.cl_beta is not None and p45.cl_beta is not None
    assert math.isclose(p15.cl_beta, p45.cl_beta, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(p15.dihedral_deg, 15.0, abs_tol=1e-9)
    assert math.isclose(p45.dihedral_deg, 15.0, abs_tol=1e-9)

    cm5 = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(dihedral_deg=-5.0, has_winglet=False, elevon_left_deg=1.5, elevon_right_deg=1.5)),
        candidate_id="dm5",
        include_macro=False,
    )
    cm15 = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(dihedral_deg=-15.0, has_winglet=False, elevon_left_deg=1.5, elevon_right_deg=1.5)),
        candidate_id="dm15",
        include_macro=False,
    )
    pm5 = bench.build_polar(cm5)
    pm15 = bench.build_polar(cm15)
    assert pm5.cl_beta is not None and pm15.cl_beta is not None
    assert math.isclose(pm5.cl_beta, pm15.cl_beta, rel_tol=1e-9, abs_tol=1e-9)


def test_iss302_unclamped_fold_count_cannot_inflate_stiffness() -> None:
    """fold_count=30 must produce identical aeroelastic stiffness & HF score to clamped fold_count=6."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark()

    c6 = adapter.compile_candidate(
        ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=6), paper_gsm=80.0),
        candidate_id="fc6",
        include_macro=False,
    )
    c30 = adapter.compile_candidate(
        ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=30), paper_gsm=80.0),
        candidate_id="fc30",
        include_macro=False,
    )
    r6 = bench.evaluate_candidate(c6)
    r30 = bench.evaluate_candidate(c30)
    vp6 = c6.metadata["vlm_polar"]
    vp30 = c30.metadata["vlm_polar"]
    assert math.isclose(vp6["aeroelastic_tip_ratio"], vp30["aeroelastic_tip_ratio"], rel_tol=1e-9)
    assert math.isclose(vp6["stiffness_factor"], vp30["stiffness_factor"], rel_tol=1e-9)
    assert math.isclose(r6.composite_score, r30.composite_score, rel_tol=1e-9)

    hf6 = bench.evaluate_high_fidelity(c6)
    hf30 = bench.evaluate_high_fidelity(c30)
    assert math.isclose(hf6.composite_score, hf30.composite_score, rel_tol=1e-9)
