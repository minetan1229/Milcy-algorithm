"""Regression tests for low-difficulty scientific-audit fixes."""

from __future__ import annotations

import math
from unittest.mock import patch

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.compiler import ParametricOrigamiCompiler, validate_crease_pattern_physics


def test_use_component_re_scaling_flag_changes_stage2_cd0_rescaling() -> None:
    """DeterministicFlightBenchmark.use_component_re_scaling must actually toggle component vs legacy Re scaling."""
    adapter = OrigamiAdapter()
    cand_comp = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="audit-re-comp", include_macro=False)
    cand_legacy = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="audit-re-legacy", include_macro=False)

    bench_comp = DeterministicFlightBenchmark(device="cpu", use_component_re_scaling=True)
    bench_legacy = DeterministicFlightBenchmark(device="cpu", use_component_re_scaling=False)

    res_comp = bench_comp.evaluate(cand_comp)
    res_legacy = bench_legacy.evaluate(cand_legacy)
    assert res_comp.valid and res_legacy.valid

    cd0_low_comp = float(cand_comp.metadata["vlm_polar"]["cd0_low"])
    cd0_low_legacy = float(cand_legacy.metadata["vlm_polar"]["cd0_low"])
    assert not math.isclose(cd0_low_comp, cd0_low_legacy, rel_tol=1e-6, abs_tol=1e-7), (
        f"Expected component vs legacy Re scaling to differ, both gave {cd0_low_comp}"
    )


def test_25d_replay_exception_fails_closed() -> None:
    """Exceptions inside 2.5D crease replay must fail closed rather than silently passing."""
    compiler = ParametricOrigamiCompiler()
    steps = compiler.compile_steps(ParametricOrigamiConfig())

    with patch("milcy.origami.kernel_25d.Sequential2DOrigamiKernel", side_effect=RuntimeError("boom")):
        audit = validate_crease_pattern_physics(steps, paper_gsm=80.0, nose_fold_count=4, actual_nose_length_m=0.10)

    assert audit.flat_foldable_ok is False
    assert any("2.5D crease replay failed" in r for r in audit.reasons)
