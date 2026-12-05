"""Regression tests for ISS-509 (PAPER_RIGOR):
- Surrogate stable sort tie-break determinism (kind="stable")
- Nelder-Mead cost parity & narrowed analytical-seed exception handling
- Benchmark YAML SSOT loading, 3 valid reference baselines, provenance & full Markdown output
- Code / documentation parity & non-selective Limitations reporting
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.cli import collect_provenance
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter
from milcy.search.surrogate import RBFSurrogateModel
import milcy.trim.nelder_mead as nelder_mead_mod
from milcy.trim.nelder_mead import NelderMeadTrimOptimizer
from tools.run_paper_benchmarks import (
    _resolve_ssot_settings,
    reference_hand_designs,
    run_paper_benchmarks,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_surrogate_stable_argsort_tie_breaking_determinism() -> None:
    surr = RBFSurrogateModel(min_samples=4, max_samples=16)
    cfgs = [ParametricOrigamiConfig() for _ in range(12)]
    # Force exact ties in acquisition score across all 12 candidates
    surr.predict = lambda cs: (np.zeros(len(cs)), np.zeros(len(cs)))  # type: ignore[method-assign]
    surr.predict_feasibility = lambda cs: np.ones(len(cs))  # type: ignore[method-assign]
    selected = surr.select_top_indices(cfgs, k=5, kappa=0.5)
    assert selected == [0, 1, 2, 3, 4]

    # Also verify observe() elite-retention tie-breaking is deterministic under identical scores
    surr2 = RBFSurrogateModel(min_samples=4, max_samples=8)
    for _ in range(12):
        surr2.observe(ParametricOrigamiConfig(), score=1.0, feasible=True)
    assert surr2.sample_count == 8


def test_nelder_mead_cost_parity_and_narrowed_exception(monkeypatch) -> None:
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, dt=0.004, device="cpu")
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss509-nm")
    opt = NelderMeadTrimOptimizer(
        adapter=adapter,
        benchmark=bench,
        max_iter=1,
        elevon_bounds=(-4.0, 8.0),
        dihedral_bounds=(0.0, 8.0),
        high_fidelity=False,
    )

    simplex = opt._build_simplex(1.5, 3.0, scale=0.12, base_candidate=cand)
    for simp_cost, (ev, dv), _ in simplex:
        eval_cost, _, _ = opt._evaluate_point(ev, dv, cand)
        assert abs(simp_cost - eval_cost) <= 1.0e-12

    # ValueError in analytical trim seed must fall back cleanly to e0
    def raise_value_error(*args, **kwargs):
        raise ValueError("singular polar")

    monkeypatch.setattr(nelder_mead_mod, "estimate_analytical_trim_elevon_deg", raise_value_error)
    tr = opt.optimize_trim(cand)
    assert tr.iterations >= 1

    # Programming bugs like AttributeError / TypeError must NOT be silently swallowed
    def raise_attr_error(*args, **kwargs):
        raise AttributeError("unexpected bug")

    monkeypatch.setattr(nelder_mead_mod, "estimate_analytical_trim_elevon_deg", raise_attr_error)
    with pytest.raises(AttributeError, match="unexpected bug"):
        opt.optimize_trim(cand)


def test_paper_benchmarks_ssot_valid_references_provenance_and_markdown(tmp_path: Path) -> None:
    ssot = _resolve_ssot_settings()
    assert ssot["duration_s"] == pytest.approx(6.0)
    assert ssot["bins"] == (6, 6, 6)
    assert ssot["ranges"] == ((0.18, 0.34), (0.10, 0.65), (0.75, 1.85))
    assert ssot["dt"] == pytest.approx(0.002)
    assert ssot["perturbation_weight"] == pytest.approx(0.25)

    # All 3 hand-designed reference baselines must be valid flyers
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(
        duration_s=ssot["duration_s"],
        dt=ssot["dt"],
        device="cpu",
        perturbation_weight=ssot["perturbation_weight"],
    )
    refs = reference_hand_designs()
    assert set(refs.keys()) == {"ref_classic_dart", "ref_balanced_glider", "ref_wide_glider"}
    for name, cfg in refs.items():
        cand = adapter.compile_candidate(cfg, candidate_id=name)
        res = bench.evaluate_candidate(cand)
        assert res.valid, f"Reference baseline {name} failed validity"
        assert res.composite_score > 0.0

    # Provenance helper contract
    prov = collect_provenance(wall_time_s=0.123)
    for key in ("git_commit_sha", "python_version", "numpy_version", "scipy_version", "wall_time_s"):
        assert key in prov
    assert prov["wall_time_s"] == pytest.approx(0.123)

    # End-to-end minimal benchmark run verifying JSON provenance & complete Markdown report
    rep = run_paper_benchmarks(
        seeds=(42, 43),
        iterations=1,
        bootstrap_count=1,
        mcts_iterations=2,
        batch_size=1,
        duration_s=1.5,
        variants=("full_milcy", "random_search"),
        output_dir=tmp_path,
    )
    assert "provenance" in rep
    for key in ("git_commit_sha", "python_version", "numpy_version", "scipy_version", "wall_time_s"):
        assert key in rep["provenance"]
    for name in ("ref_classic_dart", "ref_balanced_glider", "ref_wide_glider"):
        assert rep["reference_hand_designs"][name]["valid"] == 1.0

    md_text = (tmp_path / "paper_benchmarks.md").read_text(encoding="utf-8")
    assert "Best (median / IQR)" in md_text
    assert "QD (median / IQR)" in md_text
    assert "p-val QD" in md_text
    assert "ref_classic_dart" in md_text
    assert "ref_balanced_glider" in md_text
    assert "ref_wide_glider" in md_text
    assert "Provenance:" in md_text


def test_code_and_documentation_parity() -> None:
    # 1. No stale "16-24" / "16〜24" step claims
    for rel in (
        "AGENTS.md",
        "README.md",
        "milcy/interfaces.py",
        "milcy/origami/compiler.py",
        "milcy/origami/mcts.py",
        "docs/MILCY_PROJECT_GUIDE.md",
    ):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "16〜24" not in text, f"Stale 16〜24 step claim in {rel}"
        for stale in ("16-24 step", "16-24 fold", "16-24 FoldStep", "16 to 24 step"):
            assert stale not in text, f"Stale {stale!r} claim in {rel}"

    # 2. No false "(CFD-calibrated)" label on uncalibrated dynamic damping derivatives in vlm.py
    vlm_text = (REPO_ROOT / "milcy/aero/vlm.py").read_text(encoding="utf-8")
    assert "(CFD-calibrated)" not in vlm_text

    # 3. Stage 4 robustness flight count is 16 (not 10)
    for rel in ("README.md", "milcy/eval/robustness.py", "docs/MILCY_PROJECT_GUIDE.md"):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "10 フライト" not in text, f"Stale 10-flight claim in {rel}"
        assert "10-flight" not in text, f"Stale 10-flight claim in {rel}"
        assert "10 stress" not in text, f"Stale 10-stress claim in {rel}"

    # 4. grid.py docstring matches YAML SSOT defaults
    grid_text = (REPO_ROOT / "milcy/search/grid.py").read_text(encoding="utf-8")
    assert "[0.18, 0.34]" in grid_text
    assert "[0.10, 0.65]" in grid_text
    assert "[0.75, 1.85]" in grid_text

    # 5. PAPER_VERIFICATION_AND_LIMITATIONS.md transparently discloses GCI/y+/holdout limits
    lim_text = (REPO_ROOT / "docs/PAPER_VERIFICATION_AND_LIMITATIONS.md").read_text(encoding="utf-8")
    for required_token in ("107.15", "1.1508", "0.0118", "0.500"):
        assert required_token in lim_text, f"Missing honest disclosure token {required_token}"
