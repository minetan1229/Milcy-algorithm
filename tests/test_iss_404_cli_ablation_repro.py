"""Regression tests for ISS-404: CLI QD-Score/config instrumentation, ablation flags, and fixed-seed reproducibility."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from milcy.cli import main, run_pipeline
from milcy.origami.mcts import MCTSOrigamiGenerator
from milcy.trim.nelder_mead import NelderMeadTrimOptimizer


def test_pipeline_fixed_seed_reproducibility_and_qd_instrumentation(tmp_path: Path) -> None:
    """Two runs with the same seed must produce identical summary.json (QD-Score, coverage, elites, IDs)."""
    d1 = tmp_path / "run1"
    d2 = tmp_path / "run2"

    s1 = run_pipeline(
        iterations=4,
        seed=42,
        output_dir=str(d1),
        top_k=2,
        trim_iterations=2,
        bootstrap_count=2,
        mcts_iterations=6,
        device="cpu",
        batch_size=4,
    )
    s2 = run_pipeline(
        iterations=4,
        seed=42,
        output_dir=str(d2),
        top_k=2,
        trim_iterations=2,
        bootstrap_count=2,
        mcts_iterations=6,
        device="cpu",
        batch_size=4,
    )

    # Instrumentation fields present and physically valid
    assert s1["qd_score"] >= 0.0
    assert s1["total_evaluations"] >= s1["archive_elites"]
    assert s1["rejected_evaluations"] >= 0
    snap = s1["config_snapshot"]
    assert snap["use_surrogate"] is True
    assert snap["use_mcts"] is True
    assert snap["use_trim"] is True
    assert snap["grid_bins"] == [6, 6, 6]
    assert snap["grid_ranges"][1] == [0.02, 0.28]
    assert isinstance(snap["cfd_calibration_version"], str) and len(snap["cfd_calibration_version"]) > 0

    # Strict bit-for-bit JSON reproducibility across runs
    raw1 = json.loads((d1 / "summary.json").read_text(encoding="utf-8"))
    raw2 = json.loads((d2 / "summary.json").read_text(encoding="utf-8"))
    assert raw1 == raw2
    assert s1["qd_score"] == s2["qd_score"]
    assert [e["candidate_id"] for e in s1["top_results"]] == [e["candidate_id"] for e in s2["top_results"]]


def test_cli_ablation_flags_disable_surrogate_mcts_trim_and_override_perturbation(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """CLI ablation flags must strictly skip MCTS/trim (0 spy calls) and record clamped perturbation_weight."""
    mcts_calls: list[tuple[int, int]] = []
    trim_calls: list[str] = []

    orig_mcts = MCTSOrigamiGenerator.search_valid_candidates
    orig_trim = NelderMeadTrimOptimizer.optimize_trim

    def spy_mcts(self: MCTSOrigamiGenerator, iterations: int = 50, top_k: int = 5) -> Any:
        mcts_calls.append((iterations, top_k))
        return orig_mcts(self, iterations=iterations, top_k=top_k)

    def spy_trim(self: NelderMeadTrimOptimizer, candidate: Any) -> Any:
        trim_calls.append(str(candidate.candidate_id))
        return orig_trim(self, candidate)

    monkeypatch.setattr(MCTSOrigamiGenerator, "search_valid_candidates", spy_mcts)
    monkeypatch.setattr(NelderMeadTrimOptimizer, "optimize_trim", spy_trim)

    out_dir = tmp_path / "ablation"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "milcy",
            "--device", "cpu",
            "--iterations", "4",
            "--batch-size", "4",
            "--bootstrap-count", "2",
            "--top-k", "1",
            "--seed", "77",
            "--output-dir", str(out_dir),
            "--no-surrogate",
            "--no-mcts",
            "--no-trim",
            "--perturbation-weight", "0.0",
        ],
    )
    main()

    # Strict ablation guarantees: zero MCTS and zero Nelder-Mead calls
    assert mcts_calls == [], f"--no-mcts must never invoke MCTS, got calls={mcts_calls}"
    assert trim_calls == [], f"--no-trim must never invoke NelderMeadTrimOptimizer, got calls={trim_calls}"

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    snap = summary["config_snapshot"]
    assert summary["seed"] == 77
    assert snap["use_surrogate"] is False
    assert snap["use_mcts"] is False
    assert snap["use_trim"] is False
    assert snap["perturbation_weight"] == 0.0
    assert snap["mcts_iterations"] == 0
    assert snap["trim_iterations"] == 0
    assert summary["archive_elites"] >= 1
    assert summary["qd_score"] > 0.0
    assert summary["total_evaluations"] >= summary["archive_elites"]

    # Out-of-range perturbation_weight (1.5) must record clamped benchmark value (1.0) and still never invoke MCTS
    s_clamp = run_pipeline(
        iterations=2,
        seed=77,
        output_dir=str(tmp_path / "ablation_clamped"),
        top_k=1,
        trim_iterations=2,
        bootstrap_count=1,
        device="cpu",
        batch_size=2,
        use_surrogate=False,
        perturbation_weight=1.5,
        use_mcts=False,
        use_trim=False,
    )
    assert mcts_calls == [], f"clamped --no-mcts run must never invoke MCTS, got calls={mcts_calls}"
    assert trim_calls == [], f"clamped --no-trim run must never invoke trim, got calls={trim_calls}"
    assert s_clamp["config_snapshot"]["perturbation_weight"] == 1.0
    assert s_clamp["qd_score"] >= 0.0
