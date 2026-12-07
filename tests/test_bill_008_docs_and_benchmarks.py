"""Regression tests for BILL-008: paper benchmark sync, honest limitations disclosure, README & Sim-to-Real protocol."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import analyze_sim_to_real as s2r  # noqa: E402
from tools import run_paper_benchmarks as rpb  # noqa: E402


def test_bill008_paper_benchmarks_json_md_and_doc_sync() -> None:
    """PAPER_VERIFICATION_AND_LIMITATIONS.md §5.5 must match paper_benchmarks.json commit, iters, variants, and numbers."""
    json_path = REPO_ROOT / "docs" / "data" / "paper_benchmarks.json"
    md_path = REPO_ROOT / "docs" / "data" / "paper_benchmarks.md"
    doc_path = REPO_ROOT / "docs" / "PAPER_VERIFICATION_AND_LIMITATIONS.md"

    rep = json.loads(json_path.read_text(encoding="utf-8"))
    md = md_path.read_text(encoding="utf-8")
    doc = doc_path.read_text(encoding="utf-8")

    # All 6 ablation/baseline variants and global Holm-Bonferroni fields present
    expected_variants = ("full_milcy", "no_surrogate", "no_mcts", "no_trim", "no_perturbation", "random_search")
    for v in expected_variants:
        assert v in rep["summary"], f"Missing variant {v} in paper_benchmarks.json"
        assert v in md and v in doc
        if v != "full_milcy":
            assert "mannwhitney_p_holm_global_best" in rep["summary"][v]

    # Exact commit hash, iterations, and top-level metrics synced in PAPER_VERIFICATION_AND_LIMITATIONS.md
    commit12 = rep["provenance"]["git_commit"][:12]
    assert commit12 in doc and commit12 in md
    assert f"{rep['iterations']}反復" in doc
    assert f"{rep['summary']['full_milcy']['best_score']['mean']:.3f}" in doc
    assert f"{rep['summary']['random_search']['best_score']['mean']:.3f}" in doc
    assert f"{rep['summary']['random_search']['mannwhitney_p_holm_best']:.4f}" in doc
    assert f"{rep['summary']['random_search']['mannwhitney_p_holm_global_best']:.4f}" in doc


def test_bill008_honest_limitations_and_readme_sync() -> None:
    """README.md and PAPER_VERIFICATION_AND_LIMITATIONS.md must reflect AR [0.62, 1.25], non-watertight STL, and OpenFOAM v1912/v2512."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    doc = (REPO_ROOT / "docs" / "PAPER_VERIFICATION_AND_LIMITATIONS.md").read_text(encoding="utf-8")

    assert "[0.62, 1.25]" in readme and "[0.14, 0.28]" in readme
    assert "水密薄肉 STL" not in readme
    assert "非多様体" in readme
    assert "80g/m²" in readme

    # OpenFOAM version mix & simulation-only disclosure
    assert "OpenFOAM v1912" in doc
    assert "OpenFOAM-v2512" in doc
    assert "Simulation-only" in doc
    assert "checkMesh mesh_ok=false" in doc


def test_bill008_sim_to_real_protocol_defaults_and_csv_columns(tmp_path: Path) -> None:
    """analyze_sim_to_real.py must default to trials=10, duration=6.0 and include required physical protocol columns."""
    import inspect

    sig = inspect.signature(s2r.init_template)
    assert sig.parameters["trials_per_design"].default == 10
    assert sig.parameters["duration_s"].default == 6.0

    for col in ("nose_ballast_g", "grain_angle_deg", "launch_height_m", "crash_or_diverge"):
        assert col in s2r.CSV_FIELDNAMES

    out_csv = tmp_path / "s2r_template.csv"
    res = s2r.init_template(out_csv)
    assert res["row_count"] == 30  # 3 reference designs * 10 trials
    header = out_csv.read_text(encoding="utf-8").splitlines()[0]
    assert "nose_ballast_g" in header and "crash_or_diverge" in header

    # Also verify run_paper_benchmarks exposes no_mcts and no_trim in default signature
    sig_rpb = inspect.signature(rpb.run_paper_benchmarks)
    default_vars = sig_rpb.parameters["variants"].default
    assert "no_mcts" in default_vars and "no_trim" in default_vars
