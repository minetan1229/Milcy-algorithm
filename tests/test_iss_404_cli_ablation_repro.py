"""Regression tests for ISS-404: CLI QD-Score/config instrumentation, ablation flags, and fixed-seed reproducibility."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from milcy.cli import main, run_pipeline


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
    assert snap["grid_ranges"][1] == [0.10, 0.65]
    assert isinstance(snap["cfd_calibration_version"], str) and len(snap["cfd_calibration_version"]) > 0

    # Strict bit-for-bit JSON reproducibility across runs
    raw1 = json.loads((d1 / "summary.json").read_text(encoding="utf-8"))
    raw2 = json.loads((d2 / "summary.json").read_text(encoding="utf-8"))
    assert raw1 == raw2
    assert s1["qd_score"] == s2["qd_score"]
    assert [e["candidate_id"] for e in s1["top_results"]] == [e["candidate_id"] for e in s2["top_results"]]


def test_cli_ablation_flags_disable_surrogate_mcts_trim_and_override_perturbation(
    tmp_path: Path, monkeypatch
) -> None:
    """CLI ablation flags (--no-surrogate, --no-mcts, --no-trim, --perturbation-weight) must propagate cleanly."""
    out_dir = tmp_path / "ablation"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "milcy",
            "--device", "cpu",
            "--iterations", "4",
            "--batch-size", "4",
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

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    snap = summary["config_snapshot"]
    assert summary["seed"] == 77
    assert snap["use_surrogate"] is False
    assert snap["use_mcts"] is False
    assert snap["use_trim"] is False
    assert snap["perturbation_weight"] == 0.0
    assert snap["mcts_iterations"] == 0
    assert snap["trim_iterations"] == 0
    assert summary["qd_score"] >= 0.0
    assert summary["total_evaluations"] >= summary["archive_elites"]
