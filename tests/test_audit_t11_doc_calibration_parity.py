"""Audit T-11 regression tests: P-01 historical VLM preservation + mixed-geometry guard, P-02/P-03 divergent GCI null & doc parity."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.calibrate_from_openfoam import refit_from_openfoam_report

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_t11_p02_p03_divergent_cd_gci_is_null_and_doc_discloses_limitations() -> None:
    """P-02/P-03/ATK-W-6: Divergent C_D (R >= 1) must have null GCI in JSON and honest disclosure in paper doc."""
    vv = json.loads((REPO_ROOT / "docs" / "data" / "cfd_vv_report.json").read_text(encoding="utf-8"))
    cd_asme = vv["gci_asme_summary"]["cd"]
    assert cd_asme["convergence_type"] == "divergent"
    assert cd_asme["R"] >= 1.0
    assert cd_asme["gci_fine_pct"] is None
    assert cd_asme["extrapolated_fine"] is None

    doc = (REPO_ROOT / "docs" / "PAPER_VERIFICATION_AND_LIMITATIONS.md").read_text(encoding="utf-8")
    assert "9.6986%" not in doc
    assert "cv_ld_spearman_rho = 0.818" in doc
    assert "nutLowReWallFunction" in doc
    assert "MCTS" in doc
    assert "R^2 = -0.22" in doc


def test_t11_p01_refit_guards_mixed_geometry_overwrite(tmp_path: Path) -> None:
    """P-01: refit_from_openfoam_report must block writing production config when recorded AR drifts from current geometry."""
    cal_report = json.loads((REPO_ROOT / "docs" / "data" / "openfoam_calibration_report.json").read_text(encoding="utf-8"))
    # Mutate one case's AR to simulate mixed-geometry drift
    cal_report["cases"][0]["ar"] = float(cal_report["cases"][0]["ar"]) + 0.50
    fake_report = tmp_path / "mixed_report.json"
    fake_report.write_text(json.dumps(cal_report), encoding="utf-8")

    with pytest.raises(ValueError, match="Mixed-geometry drift"):
        refit_from_openfoam_report(fake_report, write_config=True)
