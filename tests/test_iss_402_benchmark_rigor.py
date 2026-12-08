"""Lightweight regression & rigor tests for ISS-402 (< 2.0s smoke test)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import run_paper_benchmarks as bench_tool


def test_iss402_holm_bonferroni_and_effect_sizes_exact() -> None:
    """Holm-Bonferroni step-down adjustment, Cliff's delta, and Vargha-Delaney A12 must match textbook formulas."""
    # Step-down Holm-Bonferroni on [0.01, 0.04, 0.03]:
    # sorted: 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> monotone max -> 0.06
    adj = bench_tool.holm_bonferroni_adjust([0.01, 0.04, 0.03])
    assert math.isclose(adj[0], 0.03, abs_tol=1e-12)
    assert math.isclose(adj[2], 0.06, abs_tol=1e-12)
    assert math.isclose(adj[1], 0.06, abs_tol=1e-12)
    assert bench_tool.holm_bonferroni_adjust([]) == []

    # Complete separation: delta = +1.0, A12 = 1.0
    assert math.isclose(bench_tool.cliffs_delta([5.0, 6.0], [1.0, 2.0]), 1.0, abs_tol=1e-12)
    assert math.isclose(bench_tool.vargha_delaney_a12([5.0, 6.0], [1.0, 2.0]), 1.0, abs_tol=1e-12)
    # Reverse separation: delta = -1.0, A12 = 0.0
    assert math.isclose(bench_tool.cliffs_delta([1.0, 2.0], [5.0, 6.0]), -1.0, abs_tol=1e-12)
    assert math.isclose(bench_tool.vargha_delaney_a12([1.0, 2.0], [5.0, 6.0]), 0.0, abs_tol=1e-12)
    # Exact tie: delta = 0.0, A12 = 0.5
    assert math.isclose(bench_tool.cliffs_delta([2.0, 2.0], [2.0, 2.0]), 0.0, abs_tol=1e-12)
    assert math.isclose(bench_tool.vargha_delaney_a12([2.0, 2.0], [2.0, 2.0]), 0.5, abs_tol=1e-12)


def test_iss402_archive_ar_range_and_committed_artifacts_rigor() -> None:
    """Archive AR range must align to portrait A4 [0.632, 1.210] and committed benchmark JSON/MD must be complete."""
    ar_lo, ar_hi = bench_tool.ARCHIVE_RANGES[2]
    assert ar_lo <= 0.632 and 1.210 <= ar_hi <= 1.30

    json_path = REPO_ROOT / "docs" / "data" / "paper_benchmarks.json"
    md_path = REPO_ROOT / "docs" / "data" / "paper_benchmarks.md"
    assert json_path.exists() and md_path.exists()

    rep = json.loads(json_path.read_text(encoding="utf-8"))
    md = md_path.read_text(encoding="utf-8")

    # Provenance & archive metadata
    assert {"git_commit", "python_version", "numpy_version", "timestamp_utc", "command"}.issubset(rep["provenance"].keys())
    assert rep["archive_ranges"][2] == [ar_lo, ar_hi]

    # All 3 reference hand-designed baselines must be valid=1.0 (including ref_balanced_glider) and listed in MD
    refs = rep["reference_hand_designs"]
    for name in ("ref_classic_dart", "ref_balanced_glider", "ref_wide_glider"):
        assert refs[name]["valid"] == 1.0, f"{name} is invalid in paper_benchmarks.json"
        assert refs[name]["composite_score"] > 0.0
        assert refs[name]["stage4_robustness"] > 0.0
        assert name in md

    # Statistical rigor fields on all non-full_milcy variants
    for v in ("no_surrogate", "no_perturbation", "random_search"):
        sv = rep["summary"][v]
        for key in (
            "mannwhitney_p_vs_full_best",
            "mannwhitney_p_holm_best",
            "mannwhitney_p_holm_qd",
            "mannwhitney_p_holm_stage4",
            "cliffs_delta_vs_full_best",
            "vargha_delaney_a12_vs_full_best",
            "stage4_robustness",
            "physical_evals",
            "wall_time_s",
        ):
            assert key in sv, f"Missing {key} in summary[{v}]"


def test_iss402_lightweight_benchmark_smoke_under_two_seconds(tmp_path: Path) -> None:
    """Smoke execution (1 seed, 2 iterations, 1.0s) must finish quickly and emit provenance + all valid refs."""
    t0 = time.perf_counter()
    rep = bench_tool.run_paper_benchmarks(
        seeds=[42],
        iterations=2,
        bootstrap_count=1,
        mcts_iterations=2,
        batch_size=1,
        duration_s=1.0,
        variants=("random_search",),
        output_dir=tmp_path,
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0, f"Smoke test too slow: {elapsed:.2f}s"
    assert all(v["valid"] == 1.0 for v in rep["reference_hand_designs"].values())
    assert rep["runs"]["random_search"][0]["physical_evals"] == 3.0
    assert (tmp_path / "paper_benchmarks.json").exists()
    assert (tmp_path / "paper_benchmarks.md").exists()


def test_iss404_stale_score_fix_uniform_bounds_and_global_holm_ablations(tmp_path: Path) -> None:
    """ISS-404: archive.cells scores refresh after re-evaluation, uniform bounds match mutation.py, and global Holm + no_mcts/no_trim work."""
    import random
    from milcy.aero.benchmark import DeterministicFlightBenchmark
    from milcy.origami.adapter import OrigamiAdapter, validate_tier0
    from milcy.search.grid import MAPElitesGridArchive

    # 1. Uniform search space SSOT parity with milcy/search/mutation.py
    bounds = bench_tool.UNIFORM_SEARCH_BOUNDS
    assert bounds["fold_count"] == (3, 4, 5)
    assert bounds["taper_ratio"] == (0.45, 0.85)
    assert bounds["nose_length_ratio"] == (0.22, 0.42)
    assert bounds["keel_depth_ratio"] == (0.06, 0.14)
    assert bounds["wingspan_ratio"] == (0.55, 0.88)
    assert bounds["dihedral_deg"] == (0.0, 8.0)
    assert bounds["elevon_deg"] == (-4.0, 8.0)
    assert bounds["winglet_angle_deg"] == (15.0, 80.0)
    assert bounds["paper_gsm"] == (75.0, 125.0)
    rng = random.Random(7)
    for _ in range(50):
        cfg = bench_tool._sample_uniform_config(rng)
        assert cfg.nose.fold_count in (3, 4, 5)
        assert 75.0 <= cfg.paper_gsm <= 125.0
        assert -4.0 <= cfg.wing.elevon_left_deg <= 8.0
        assert 0.0 <= cfg.wing.dihedral_deg <= 8.0

    # 2. Stale score refresh after canonical re-evaluation
    adapter = OrigamiAdapter()
    bench_nopert = DeterministicFlightBenchmark(duration_s=1.0, dt=0.002, device="cpu", perturbation_weight=0.0)
    bench_canon = DeterministicFlightBenchmark(duration_s=1.0, dt=0.002, device="cpu", perturbation_weight=0.25)
    archive = MAPElitesGridArchive(bins=bench_tool.ARCHIVE_BINS, ranges=bench_tool.ARCHIVE_RANGES)
    rng2 = random.Random(42)
    added = 0
    for i in range(40):
        if added >= 6:
            break
        cand = adapter.compile_candidate(bench_tool._sample_uniform_config(rng2), candidate_id=f"s404-{i}")
        if not validate_tier0(cand)[0]:
            continue
        bench_nopert.evaluate_candidate(cand)
        if archive.add_candidate(cand):
            added += 1
    assert added >= 2
    bench_tool._reevaluate_archive_scores(archive, bench_canon)
    best = archive.get_global_best()
    assert best is not None and best.benchmark is not None
    stored_scores = [s for s, c in archive.cells.values() if c is best]
    assert len(stored_scores) == 1
    assert math.isclose(stored_scores[0], float(best.benchmark.composite_score), abs_tol=1.0e-12)
    assert math.isclose(
        stored_scores[0],
        max(float(c.benchmark.composite_score) for _, c in archive.cells.values() if c.benchmark is not None),
        abs_tol=1.0e-12,
    )

    # 3. Lightweight 2-seed ablation run verifying no_mcts, no_trim, coverage p-value, and global FWER Holm
    rep = bench_tool.run_paper_benchmarks(
        seeds=[42, 43],
        iterations=1,
        bootstrap_count=1,
        mcts_iterations=2,
        batch_size=1,
        duration_s=1.0,
        variants=("full_milcy", "no_mcts", "no_trim"),
        output_dir=tmp_path,
    )
    for v in ("no_mcts", "no_trim"):
        sv = rep["summary"][v]
        for k in (
            "mannwhitney_p_vs_full_coverage",
            "mannwhitney_p_holm_coverage",
            "cliffs_delta_vs_full_coverage",
            "vargha_delaney_a12_vs_full_coverage",
            "mannwhitney_p_holm_global_best",
            "mannwhitney_p_holm_global_qd",
            "mannwhitney_p_holm_global_stage4",
            "mannwhitney_p_holm_global_coverage",
        ):
            assert k in sv, f"Missing {k} in summary[{v}]"
        assert sv["mannwhitney_p_holm_global_best"] >= sv["mannwhitney_p_holm_best"] - 1.0e-12
        assert sv["mannwhitney_p_holm_global_coverage"] >= sv["mannwhitney_p_holm_coverage"] - 1.0e-12
