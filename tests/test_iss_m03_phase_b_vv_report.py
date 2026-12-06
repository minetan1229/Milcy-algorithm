"""Regression checks for the separately archived ISS-M03 Phase B V&V run."""
from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = REPO_ROOT / "docs" / "data" / "cfd_vv_phase_b_report.json"


def test_phase_b_gci_run_records_oscillatory_results_and_failed_mesh_checks() -> None:
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    assert report["provenance"]["openfoam_version"] == "OpenFOAM-v2512"
    assert report["provenance"]["git_commit"].startswith("f14fe5c")
    assert report["run_context"]["gci_alpha_deg"] == 12.0

    cases = report["cases"]
    expected = {
        "grid_coarse_phase_b": (52801, 2),
        "grid_medium_phase_b": (324570, 2),
        "grid_fine_phase_b": (1699780, 3),
    }
    for name, (cells, failed_checks) in expected.items():
        case = cases[name]
        assert case["cells"] == cells
        assert case["converged"] == 1.0  # Force histories only; not a mesh-quality pass.
        assert case["checkMesh"]["mesh_ok"] is False
        assert case["checkMesh_details"]["failed_check_count"] == failed_checks

    for coefficient in ("cl", "cd", "cm_pitch"):
        gci = report["gci_asme_summary"][coefficient]
        assert gci["convergence_type"] == "oscillatory"
        assert gci["p_obs"] is None
        assert gci["p_used"] == 2.0
        assert gci["Fs"] == 3.0


def test_phase_b_pimple_comparison_is_short_and_uses_failed_medium_mesh() -> None:
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    cases = report["cases"]
    steady = cases["a12_steady_simplefoam"]
    pimple = cases["a12_pimple_unsteady"]
    assert steady["cells"] == pimple["cells"] == 324570
    assert steady["checkMesh"]["mesh_ok"] is False
    assert pimple["checkMesh"]["mesh_ok"] is False
    assert pimple["pimple_end_time"] == 0.5
    assert pimple["pimple_actual_end_time_s"] == 0.500063
    assert pimple["samples"] == 1611.0
    assert pimple["pimple_max_co"] == 5.0
