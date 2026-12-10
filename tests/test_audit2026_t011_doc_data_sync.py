"""Regression tests for T011: Holm-Bonferroni p-values in paper_benchmarks.md and divergent CD GCI in cfd_vv_report.json."""
from __future__ import annotations

import json
from pathlib import Path

from tools.run_openfoam_vv_suite import compute_asme_gci
from tools.run_paper_benchmarks import render_paper_benchmarks_markdown

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_t011_paper_benchmarks_md_synced_with_json_and_shows_holm_pvalues() -> None:
    report = json.loads((REPO_ROOT / "docs" / "data" / "paper_benchmarks.json").read_text(encoding="utf-8"))
    md = (REPO_ROOT / "docs" / "data" / "paper_benchmarks.md").read_text(encoding="utf-8")

    assert md == render_paper_benchmarks_markdown(report)
    assert "Holm-adj p vs full (Best / QD / Rob)" in md
    # Verify exact Holm-12 adjusted p-values for random_search vs full_milcy
    assert "0.0505 / 0.0070 / 0.2113" in md


def test_t011_cfd_vv_report_divergent_cd_gci_matches_compute_asme_gci() -> None:
    vv = json.loads((REPO_ROOT / "docs" / "data" / "cfd_vv_report.json").read_text(encoding="utf-8"))
    cd_gci = vv["gci_asme_summary"]["cd"]
    recomputed = compute_asme_gci(
        cd_gci["coarse"], cd_gci["medium"], cd_gci["fine"], cd_gci["r32"], cd_gci["r21"]
    )

    assert cd_gci["convergence_type"] == "divergent"
    assert cd_gci["p_obs"] is None
    assert cd_gci["p_used"] is None
    assert cd_gci["extrapolated_fine"] is None
    assert cd_gci["gci_fine_pct"] is None
    assert cd_gci == recomputed
