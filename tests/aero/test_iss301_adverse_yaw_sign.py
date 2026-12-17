"""Regression tests for ISS-301: physical adverse-yaw sign in fold-asymmetry perturbations."""

from __future__ import annotations

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.vlm import VLMSolver
from milcy.eval.robustness import RobustnessEvaluator
from milcy.interfaces import ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.genome import fold_genome


def test_iss301_vlm_adverse_yaw_has_same_sign_as_roll() -> None:
    """Verify right-hand +Y-up VLM physics: cl_roll0 and cn_yaw0 share the same sign (~+0.25 ratio)."""
    adapter = OrigamiAdapter()
    vlm = VLMSolver()
    cfg = ParametricOrigamiConfig(
        wing=ParametricWingSpec(elevon_left_deg=2.75, elevon_right_deg=1.25)
    )
    cand = adapter.compile_candidate(cfg, candidate_id="asym-1p5", include_macro=False)
    assert cand.geometry is not None
    folded = fold_genome(cand.raw_genome, paper_gsm=cfg.paper_gsm)
    polar = vlm.evaluate_mesh(
        folded.faces,
        cand.geometry.cg_m,
        cand.geometry.planform_area_m2,
        cand.geometry.chord_m,
        cand.geometry.wingspan_m,
        speed_mps=8.0,
        dihedral_deg=cfg.wing.dihedral_deg,
        n_span=10,
        n_chord=5,
    )
    assert polar.valid
    assert polar.cl_roll0 * polar.cn_yaw0 > 0.0
    ratio = polar.cn_yaw0 / polar.cl_roll0
    assert 0.15 <= ratio <= 0.55


def test_iss301_robustness_fold_asymmetry_recovers_nonzero_score() -> None:
    """With physical adverse yaw (same sign), a well-trimmed airframe survives fold-asymmetry perturbation."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark()
    evaluator = RobustnessEvaluator(benchmark=bench)
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="default-rob", include_macro=False)
    res = evaluator.evaluate_candidate(cand)
    assert res.overall_robustness_score > 0.0
    assert float(res.details['fold_asymmetry_score']) > 0.2


def test_iss301_benchmark_perturbation_uses_same_sign_adverse_yaw() -> None:
    """Benchmark trim perturbations must inject adverse yaw (same sign as cl_roll0), not pro-spiral."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="default-bench", include_macro=False)
    captured = []
    orig_sim = bench.sim.simulate_batch

    def _spy_sim(*args, **kwargs):
        captured.extend(kwargs["polars"])
        return orig_sim(*args, **kwargs)

    bench.sim.simulate_batch = _spy_sim  # type: ignore[method-assign]
    bench.evaluate_candidate(cand)
    assert len(captured) == 5
    polar_base = captured[1]
    polar_pos, polar_neg = captured[3], captured[4]
    d_roll_pos = polar_pos.cl_roll0 - polar_base.cl_roll0
    d_yaw_pos = polar_pos.cn_yaw0 - polar_base.cn_yaw0
    d_roll_neg = polar_neg.cl_roll0 - polar_base.cl_roll0
    d_yaw_neg = polar_neg.cn_yaw0 - polar_base.cn_yaw0
    assert d_roll_pos > 0.0 and d_yaw_pos > 0.0
    assert d_roll_neg < 0.0 and d_yaw_neg < 0.0
    assert 0.20 <= (d_yaw_pos / d_roll_pos) <= 0.30
    assert 0.20 <= (d_yaw_neg / d_roll_neg) <= 0.30
