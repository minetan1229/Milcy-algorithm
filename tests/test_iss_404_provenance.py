"""Regression tests for ISS-404: reproducibility provenance and portrait A4 AR domain metadata."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import calibrate_from_openfoam as cal_tool
from tools import run_paper_benchmarks as bench_tool

REQUIRED_PROVENANCE_KEYS = {
    "git_commit",
    "python_version",
    "numpy_version",
    "timestamp_utc",
    "command",
}


def _assert_valid_provenance(prov: dict[str, str]) -> None:
    assert REQUIRED_PROVENANCE_KEYS.issubset(prov.keys())
    assert len(prov["git_commit"]) >= 7
    assert prov["python_version"]
    assert prov["numpy_version"]
    # ISO-8601 UTC timestamp parses cleanly
    ts = datetime.fromisoformat(prov["timestamp_utc"])
    assert ts.tzinfo is not None


def test_iss404_provenance_helpers_structure_and_determinism() -> None:
    """Both tool provenance builders must return all 5 fields and be deterministic excluding timestamp_utc."""
    for mod in (cal_tool, bench_tool):
        p1 = mod._build_provenance(command="pytest --iss404")
        p2 = mod._build_provenance(command="pytest --iss404")
        _assert_valid_provenance(p1)
        _assert_valid_provenance(p2)
        p1_no_ts = {k: v for k, v in p1.items() if k != "timestamp_utc"}
        p2_no_ts = {k: v for k, v in p2.items() if k != "timestamp_utc"}
        assert p1_no_ts == p2_no_ts


def test_iss404_calibration_refit_emits_provenance_and_portrait_a4_ar_domain(tmp_path: Path) -> None:
    """refit_from_openfoam_report must emit provenance, portrait A4 AR domain, and deterministic payload."""
    src_report = REPO_ROOT / "docs" / "data" / "openfoam_calibration_report.json"
    out1 = tmp_path / "cal_1.json"
    out2 = tmp_path / "cal_2.json"

    rep1 = cal_tool.refit_from_openfoam_report(src_report, output_report_path=out1, write_config=False)
    rep2 = cal_tool.refit_from_openfoam_report(src_report, output_report_path=out2, write_config=False)

    disk1 = json.loads(out1.read_text(encoding="utf-8"))
    disk2 = json.loads(out2.read_text(encoding="utf-8"))
    assert disk1 == rep1 and disk2 == rep2

    _assert_valid_provenance(disk1["provenance"])
    _assert_valid_provenance(disk2["provenance"])

    ar_dom = disk1["ar_domain"]
    assert ar_dom["portrait_a4_reachable_ar_range"] == [0.632, 1.210]
    assert ar_dom["uncovered_low_ar_range"] == [0.632, 0.703]
    assert ar_dom["next_recalibration_target_ar_range"] == [0.65, 1.21]
    assert len(ar_dom["measured_suite_ar_range"]) == 2
    assert 0.632 <= ar_dom["measured_suite_ar_range"][0] < ar_dom["measured_suite_ar_range"][1] <= 1.210
    assert "cal_glider_high_ar" in ar_dom["naming_note"]

    # Deterministic output once timestamp_utc is separated
    disk1["provenance"].pop("timestamp_utc")
    disk2["provenance"].pop("timestamp_utc")
    assert disk1 == disk2


def test_iss404_run_paper_benchmarks_emits_provenance_json(tmp_path: Path) -> None:
    """run_paper_benchmarks must include provenance block in returned report and paper_benchmarks.json."""
    out_dir = tmp_path / "bench"
    rep = bench_tool.run_paper_benchmarks(
        seeds=[42],
        iterations=1,
        bootstrap_count=1,
        mcts_iterations=2,
        duration_s=1.0,
        batch_size=1,
        output_dir=out_dir,
        variants=["random_search"],
    )
    disk = json.loads((out_dir / "paper_benchmarks.json").read_text(encoding="utf-8"))
    assert "provenance" in rep and "provenance" in disk
    _assert_valid_provenance(disk["provenance"])
    assert disk["provenance"] == rep["provenance"]
