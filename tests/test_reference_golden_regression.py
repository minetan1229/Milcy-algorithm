"""Golden regression and provenance tests for paper reference hand-designed airframes (Review 8-1).

Verifies that:
1. The three canonical reference designs (`ref_classic_dart`, `ref_balanced_glider`,
   `ref_wide_glider`) reproduce their golden benchmark metrics (`composite_score`,
   `low_distance_m`, `mid_distance_m`, `robustness_score`) within tight tolerance.
   Any drift signals that physics, aerodynamics, calibration, or evaluation code changed
   and `docs/data/paper_benchmarks.json` / `.md` must be regenerated.
2. Reference design evaluation is strictly deterministic (bit-for-bit identical across
   repeated runs).
3. `docs/data/paper_benchmarks.json` contains valid schema and provenance metadata
   (`git_commit`, `git_dirty`, `git_diff_sha256`, `input_hashes`, etc.).
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Dict

import pytest

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.eval.robustness import RobustnessEvaluator
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from tools.run_paper_benchmarks import reference_hand_designs

REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_BENCHMARKS_JSON = REPO_ROOT / "docs" / "data" / "paper_benchmarks.json"

# Golden reference metrics measured on current HEAD with:
#   DeterministicFlightBenchmark(duration_s=6.0, dt=0.002, device="cpu", perturbation_weight=0.25)
#   RobustnessEvaluator(..., seed=42)
GOLDEN_REFERENCE_METRICS: Dict[str, Dict[str, float]] = {
    "ref_classic_dart": {
        "composite_score": 0.210996046837,
        "low_distance_m": 4.946935081919,
        "mid_distance_m": 7.686292411390,
        "robustness_score": 0.210537413822,
    },
    "ref_balanced_glider": {
        "composite_score": 0.225292416961,
        "low_distance_m": 5.256669819629,
        "mid_distance_m": 8.099351163748,
        "robustness_score": 0.335912935555,
    },
    "ref_wide_glider": {
        "composite_score": 0.228531128508,
        "low_distance_m": 5.726186471321,
        "mid_distance_m": 8.746664267794,
        "robustness_score": 0.481075177442,
    },
}

GOLDEN_ABS_TOL = 1.0e-4
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _evaluate_reference_designs(seed: int = 42) -> Dict[str, Dict[str, float]]:
    """Run the exact reference-design evaluation pipeline used by tools/run_paper_benchmarks.py."""
    eval_bench = DeterministicFlightBenchmark(
        duration_s=6.0,
        dt=0.002,
        device="cpu",
        perturbation_weight=0.25,
    )
    robustness_eval = RobustnessEvaluator(
        benchmark=eval_bench,
        duration_s=6.0,
        dt=0.002,
        device="cpu",
    )
    adapter = OrigamiAdapter()

    results: Dict[str, Dict[str, float]] = {}
    for name, cfg in reference_hand_designs().items():
        cand = adapter.compile_candidate(cfg, candidate_id=name)
        tier0_ok, tier0_reasons = validate_tier0(cand, strict_v2=True)
        assert tier0_ok, f"Reference design '{name}' failed validate_tier0: {tier0_reasons}"
        res = eval_bench.evaluate_candidate(cand)
        assert res.valid, f"Reference design '{name}' failed benchmark evaluation"
        rob = robustness_eval.evaluate(cand, seed=seed)
        results[name] = {
            "composite_score": float(res.composite_score),
            "low_distance_m": float(res.low_speed.distance_m),
            "mid_distance_m": float(res.mid_speed.distance_m),
            "robustness_score": float(rob.overall_robustness_score),
        }
    return results


@pytest.fixture(scope="module")
def evaluated_reference_runs() -> tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
    """Evaluate all three reference designs twice to verify both golden values and determinism."""
    run1 = _evaluate_reference_designs(seed=42)
    run2 = _evaluate_reference_designs(seed=42)
    return run1, run2


def test_reference_designs_match_golden_values(
    evaluated_reference_runs: tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]],
) -> None:
    """Detect any drift in reference aircraft scores that invalidates paper benchmark tables."""
    run1, _ = evaluated_reference_runs
    assert set(run1.keys()) == set(GOLDEN_REFERENCE_METRICS.keys())

    mismatches: list[str] = []
    for name, expected in GOLDEN_REFERENCE_METRICS.items():
        actual = run1[name]
        for metric, exp_val in expected.items():
            act_val = actual[metric]
            if not math.isclose(act_val, exp_val, rel_tol=0.0, abs_tol=GOLDEN_ABS_TOL):
                mismatches.append(
                    f"  {name}.{metric}: actual={act_val:.10f}, golden={exp_val:.10f}, "
                    f"diff={act_val - exp_val:+.3e} (tol={GOLDEN_ABS_TOL:.1e})"
                )

    assert not mismatches, (
        "Reference hand-designed airframe metrics drifted beyond tolerance:\n"
        + "\n".join(mismatches)
        + "\nモデル変更時は論文ベンチマークデータ（docs/data/paper_benchmarks.json / .md）の再生成が必要です "
        "(python tools/run_paper_benchmarks.py ... を再実行し、本テストの GOLDEN_REFERENCE_METRICS を更新してください)。"
    )


def test_reference_designs_evaluation_is_deterministic(
    evaluated_reference_runs: tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]],
) -> None:
    """Two consecutive evaluations of the 3 reference designs must produce bit-identical results."""
    run1, run2 = evaluated_reference_runs
    assert run1 == run2, f"Non-deterministic reference design evaluation detected:\nrun1={run1}\nrun2={run2}"


def test_paper_benchmarks_json_schema_and_provenance() -> None:
    """Verify docs/data/paper_benchmarks.json has complete provenance fields and reference schema."""
    assert PAPER_BENCHMARKS_JSON.is_file(), f"Missing benchmark artifact: {PAPER_BENCHMARKS_JSON}"
    data = json.loads(PAPER_BENCHMARKS_JSON.read_text(encoding="utf-8"))
    assert isinstance(data, dict)

    # Provenance metadata fields
    assert isinstance(data.get("git_commit"), str) and len(data["git_commit"].strip()) >= 7
    assert isinstance(data.get("git_dirty"), bool)
    assert isinstance(data.get("git_diff_sha256"), str) and SHA256_RE.match(data["git_diff_sha256"]), (
        f"Invalid git_diff_sha256: {data.get('git_diff_sha256')!r}"
    )
    assert isinstance(data.get("timestamp_utc"), str) and len(data["timestamp_utc"].strip()) > 0
    assert isinstance(data.get("cfd_calibration_version"), str) and len(data["cfd_calibration_version"].strip()) > 0

    input_hashes = data.get("input_hashes")
    assert isinstance(input_hashes, dict), "input_hashes must be a dict"
    for required_input in ("config/milcy_map_elites.yaml", "config/cfd_calibration.json"):
        digest = input_hashes.get(required_input)
        assert isinstance(digest, str) and SHA256_RE.match(digest), (
            f"input_hashes[{required_input!r}] must be a 64-char hex SHA-256 digest, got {digest!r}"
        )

    # Reference hand designs block schema
    ref_block = data.get("reference_hand_designs")
    assert isinstance(ref_block, dict), "reference_hand_designs must be a dict"
    for name in GOLDEN_REFERENCE_METRICS:
        assert name in ref_block, f"Missing reference design {name!r} in paper_benchmarks.json"
        entry = ref_block[name]
        assert isinstance(entry, dict)
        for metric in ("composite_score", "low_distance_m", "mid_distance_m", "robustness_score"):
            val = entry.get(metric)
            assert isinstance(val, (int, float)) and math.isfinite(float(val)), (
                f"Invalid {name}.{metric} in paper_benchmarks.json: {val!r}"
            )
        assert entry.get("valid") == 1.0, f"Expected {name}.valid == 1.0, got {entry.get('valid')!r}"
