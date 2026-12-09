"""Regression tests for Cluster 04 (T-10, T-11, T-12): paper docs, benchmarks, calibration, and field-test tools."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DOC_PATH = REPO_ROOT / "docs" / "PAPER_VERIFICATION_AND_LIMITATIONS.md"
README_PATH = REPO_ROOT / "README.md"


def test_t10_paper_doc_factual_discrepancies_and_limitations_disclosed() -> None:
    """T-10: PAPER_VERIFICATION_AND_LIMITATIONS.md must match live JSON data and honestly disclose limitations."""
    doc = DOC_PATH.read_text(encoding="utf-8")
    vv = json.loads((REPO_ROOT / "docs" / "data" / "cfd_vv_report.json").read_text(encoding="utf-8"))
    bench = json.loads((REPO_ROOT / "docs" / "data" / "paper_benchmarks.json").read_text(encoding="utf-8"))

    # 1. §2 convergence gate synced with tightened thresholds and diverged-tail rejection
    assert "0.002" in doc
    assert "0.005" in doc
    assert "末尾発散" in doc

    # 2. §4 field-test composition matches prepare_field_test_kit.py (3 baselines + 2 elites) and launch speed
    assert "ベースライン 3 機体" in doc
    assert "エリート上位 2 機体" in doc
    assert "投射初速" in doc

    # 3. §5.1 mesh_ok=false on all 3 grids & CD divergent (R=17.245 > 1, ASME GCI N/A)
    assert "mesh_ok=false" in doc
    assert "divergent" in doc
    assert "17.245" in doc
    assert "ASME GCI 適用外" in doc

    # 4. §5.1.1 corrected cell counts matching cfd_vv_report.json (no stale 1,528,654 / 320,268)
    assert "1,528,654" not in doc
    assert "320,268" not in doc
    assert f"{vv['cases']['grid_fine_asme']['cells']:,}" in doc
    assert f"{vv['cases']['grid_yplus_refined']['cells']:,}" in doc
    assert f"{vv['cases']['a12_steady_vv']['cells']:,}" in doc

    # 5. §5.3 5-fold CV (not 7-fold), generation mixing / Cm sign-inversion bias, uncovered_low_ar_range
    assert "7-fold" not in doc
    assert "5-fold" in doc
    assert "vlm_cm > cfd_cm" in doc
    assert "uncovered_low_ar_range" in doc

    # 6. §5.4 old AR range / commit provenance, stability_range dead-zone Coverage=0.031, Holm-Bonferroni p>=0.31
    assert bench["git_commit"][:7] in doc
    assert "0.10, 0.65" in doc
    assert "到達不能" in doc
    assert "Holm-Bonferroni" in doc
    assert "0.31" in doc

    # 7. §5.5 all 4 cases mesh_ok=false and ref_balanced_glider absolute Cm sign inversion
    assert "絶対 $C_m$ 符号反転" in doc or "絶対 Cm 符号反転" in doc

    # 8. README.md lists tools/prepare_field_test_kit.py
    readme = README_PATH.read_text(encoding="utf-8")
    assert "tools/prepare_field_test_kit.py" in readme


def test_t11_benchmark_ssot_uniform_random_no_mcts_and_effect_sizes(monkeypatch, tmp_path: Path) -> None:
    """T-11: _make_archive uses YAML SSOT, _sample_uniform_config is uniform, no_mcts uses random bootstrap, and stats include A12/Cliff's delta/Holm."""
    import random
    import tools.run_paper_benchmarks as rpb
    from milcy.origami.mcts import MCTSOrigamiGenerator

    # 1. _make_archive uses ARCHIVE_BINS / ARCHIVE_RANGES (YAML SSOT)
    monkeypatch.setattr(rpb, "ARCHIVE_BINS", (4, 5, 6))
    monkeypatch.setattr(rpb, "ARCHIVE_RANGES", ((0.15, 0.25), (0.12, 0.60), (0.65, 1.20)))
    arch = rpb._make_archive()
    assert arch.bins == (4, 5, 6)
    assert arch.ranges == ((0.15, 0.25), (0.12, 0.60), (0.65, 1.20))

    # 2. _sample_uniform_config spans the declared box uniformly (not clustered near default)
    rng = random.Random(123)
    samples = [rpb._sample_uniform_config(rng) for _ in range(200)]
    dihedrals = [c.wing.dihedral_deg for c in samples]
    elevons = [c.wing.elevon_left_deg for c in samples]
    assert min(dihedrals) < 1.0 and max(dihedrals) > 7.0
    assert min(elevons) < -2.5 and max(elevons) > 6.5
    assert all(c.paper_gsm == 80.0 and c.nose.nose_ballast_g == 0.0 for c in samples)

    # Restore real SSOT for mini benchmark run
    monkeypatch.undo()

    # 3. no_mcts must never invoke MCTSOrigamiGenerator.search_valid_candidates
    mcts_calls = []
    orig_mcts = MCTSOrigamiGenerator.search_valid_candidates

    def _spy_mcts(self, iterations=50, top_k=5):
        mcts_calls.append((iterations, top_k))
        return orig_mcts(self, iterations=iterations, top_k=top_k)

    monkeypatch.setattr(MCTSOrigamiGenerator, "search_valid_candidates", _spy_mcts)
    rep = rpb.run_paper_benchmarks(
        seeds=(42, 43),
        iterations=2,
        bootstrap_count=1,
        mcts_iterations=4,
        batch_size=2,
        duration_s=1.0,
        variants=("full_milcy", "no_mcts", "random_search"),
        output_dir=tmp_path / "bench_t11",
    )
    # Only full_milcy (2 seeds) should invoke MCTS; no_mcts must have 0 MCTS calls
    assert len(mcts_calls) == 2

    # 4. Vargha-Delaney A12, Cliff's delta, and Holm-Bonferroni p-values present & valid
    for v in ("no_mcts", "random_search"):
        sv = rep["summary"][v]
        for metric in ("best", "qd", "robustness"):
            a12 = sv[f"vargha_delaney_a12_vs_full_{metric}"]
            delta = sv[f"cliffs_delta_vs_full_{metric}"]
            p_raw = sv[f"mannwhitney_p_vs_full_{metric}"]
            p_holm = sv[f"mannwhitney_p_holm_vs_full_{metric}"]
            assert 0.0 <= a12 <= 1.0
            assert abs(delta - (2.0 * a12 - 1.0)) < 1.0e-12
            assert p_raw <= p_holm + 1.0e-12 and 0.0 <= p_holm <= 1.0
