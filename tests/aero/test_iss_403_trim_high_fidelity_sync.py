"""Regression tests for ISS-403: high_fidelity Nelder-Mead score and metadata consistency."""

from __future__ import annotations

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.interfaces import (
    EvaluationMetric,
    FlightBenchmarkResult,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter
from milcy.trim.nelder_mead import NelderMeadTrimOptimizer


def _dummy_metric() -> EvaluationMetric:
    return EvaluationMetric(6.0, 2.0, 5.0, 0.8, 0.8, 10.0, 1.5, True, False, False, "landed")


class _MockHighFidelityBench(DeterministicFlightBenchmark):
    def __init__(self, *, asym_bonus: float = 0.0, fail_hf: bool = False) -> None:
        super().__init__(device="cpu")
        self.asym_bonus = asym_bonus
        self.fail_hf = fail_hf

    def evaluate_high_fidelity(self, candidate, n_span: int = 12, n_chord: int = 6) -> FlightBenchmarkResult:
        m = _dummy_metric()
        if self.fail_hf:
            res = FlightBenchmarkResult(m, m, composite_score=0.0, valid=False)
            candidate.benchmark = res
            candidate.metadata["vlm_polar"] = {"high_fidelity_lattice": f"{n_span}x{n_chord}", "valid": False}
            return res
        e = 0.5 * (candidate.config.wing.elevon_left_deg + candidate.config.wing.elevon_right_deg)
        d = candidate.config.wing.dihedral_deg
        asym = abs(candidate.config.wing.elevon_left_deg - candidate.config.wing.elevon_right_deg)
        sc = max(0.1, 1.0 - 0.1 * ((e - 2.0) ** 2 + (d - 3.5) ** 2) + self.asym_bonus * asym)
        res = FlightBenchmarkResult(m, m, composite_score=sc, valid=True)
        candidate.benchmark = res
        candidate.metadata["vlm_polar"] = {
            "high_fidelity_lattice": f"{n_span}x{n_chord}",
            "cm0": 0.01,
            "cl0": 0.1,
            "cl_alpha": 2.0,
            "cm_alpha": -0.2,
        }
        return res


def test_non_improving_high_fidelity_syncs_12x6_score_and_lattice() -> None:
    """When a 10x5 candidate is already optimal at 12x6, initial_score == optimized_score == 12x6 and lattice syncs."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(elevon_left_deg=2.0, elevon_right_deg=2.0, dihedral_deg=3.5)),
        candidate_id="iss403-sym",
    )
    cand.benchmark = FlightBenchmarkResult(_dummy_metric(), _dummy_metric(), composite_score=1.50, valid=True)
    cand.metadata["vlm_polar"] = {"cm0": 0.01, "cl0": 0.1}

    nm = NelderMeadTrimOptimizer(
        adapter=adapter, benchmark=_MockHighFidelityBench(), max_iter=3, high_fidelity=True, n_span=12, n_chord=6
    )
    tr = nm.optimize_trim(cand)

    assert abs(tr.initial_score - 1.0) < 1.0e-9
    assert abs(tr.optimized_score - tr.initial_score) < 1.0e-9
    assert cand.benchmark is not None
    assert abs(cand.benchmark.composite_score - 1.0) < 1.0e-9
    assert cand.metadata["vlm_polar"]["high_fidelity_lattice"] == "12x6"


def test_asymmetric_elevon_input_never_mismatches_config_and_benchmark() -> None:
    """Asymmetric elevon input must evaluate itself at 12x6 so config and benchmark remain consistent."""
    adapter = OrigamiAdapter()
    # Case A: Asymmetric input scores higher at 12x6 (1.20) than symmetric p0 (1.00) -> keep asymmetric config + its 12x6 benchmark
    c_keep = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(elevon_left_deg=1.0, elevon_right_deg=3.0, dihedral_deg=3.5)),
        candidate_id="iss403-asym-keep",
    )
    c_keep.benchmark = FlightBenchmarkResult(_dummy_metric(), _dummy_metric(), composite_score=1.50, valid=True)
    c_keep.metadata["vlm_polar"] = {"cm0": 0.01, "cl0": 0.1}

    nm_keep = NelderMeadTrimOptimizer(
        adapter=adapter,
        benchmark=_MockHighFidelityBench(asym_bonus=0.1),
        max_iter=3,
        high_fidelity=True,
        n_span=12,
        n_chord=6,
    )
    tr_keep = nm_keep.optimize_trim(c_keep)
    assert abs(tr_keep.initial_score - 1.2) < 1.0e-9
    assert abs(tr_keep.optimized_score - 1.2) < 1.0e-9
    assert (c_keep.config.wing.elevon_left_deg, c_keep.config.wing.elevon_right_deg) == (1.0, 3.0)
    assert c_keep.benchmark is not None and abs(c_keep.benchmark.composite_score - 1.2) < 1.0e-9
    assert c_keep.metadata["vlm_polar"]["high_fidelity_lattice"] == "12x6"

    # Case B: Asymmetric input scores lower at 12x6 (0.90) than symmetric p0 (1.00) -> apply symmetric p0 config + benchmark together
    c_imp = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(elevon_left_deg=1.0, elevon_right_deg=3.0, dihedral_deg=3.5)),
        candidate_id="iss403-asym-imp",
    )
    c_imp.benchmark = FlightBenchmarkResult(_dummy_metric(), _dummy_metric(), composite_score=1.50, valid=True)
    c_imp.metadata["vlm_polar"] = {"cm0": 0.01, "cl0": 0.1}

    nm_imp = NelderMeadTrimOptimizer(
        adapter=adapter,
        benchmark=_MockHighFidelityBench(asym_bonus=-0.05),
        max_iter=3,
        high_fidelity=True,
        n_span=12,
        n_chord=6,
    )
    tr_imp = nm_imp.optimize_trim(c_imp)
    assert abs(tr_imp.initial_score - 0.9) < 1.0e-9
    assert abs(tr_imp.optimized_score - 1.0) < 1.0e-9
    assert (c_imp.config.wing.elevon_left_deg, c_imp.config.wing.elevon_right_deg) == (2.0, 2.0)
    assert c_imp.benchmark is not None and abs(c_imp.benchmark.composite_score - 1.0) < 1.0e-9
    assert c_imp.metadata["vlm_polar"]["high_fidelity_lattice"] == "12x6"


def test_invalid_high_fidelity_eval_clears_lattice_and_reports_zero() -> None:
    """When 12x6 evaluation fails/is invalid, high_fidelity_lattice must be cleared and reported score must be 0.0."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(elevon_left_deg=2.0, elevon_right_deg=2.0, dihedral_deg=3.5)),
        candidate_id="iss403-invalid",
    )
    cand.benchmark = FlightBenchmarkResult(_dummy_metric(), _dummy_metric(), composite_score=1.50, valid=True)
    cand.metadata["vlm_polar"] = {"high_fidelity_lattice": "10x5", "cm0": 0.01}

    nm = NelderMeadTrimOptimizer(
        adapter=adapter,
        benchmark=_MockHighFidelityBench(fail_hf=True),
        max_iter=2,
        high_fidelity=True,
        n_span=12,
        n_chord=6,
    )
    tr = nm.optimize_trim(cand)
    assert tr.initial_score == 0.0
    assert tr.optimized_score == 0.0
    assert "high_fidelity_lattice" not in cand.metadata.get("vlm_polar", {})
