"""Regression tests for Ticket T-16 (PRA-05 / SHA-07c): factual consistency of PAPER_VERIFICATION_AND_LIMITATIONS.md."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DOC_PATH = REPO_ROOT / "docs" / "PAPER_VERIFICATION_AND_LIMITATIONS.md"
VV_JSON_PATH = REPO_ROOT / "docs" / "data" / "cfd_vv_report.json"
PHASE_B_JSON_PATH = REPO_ROOT / "docs" / "data" / "cfd_vv_phase_b_report.json"


def _section(doc: str, start_marker: str, end_marker: str | None = None) -> str:
    start = doc.index(start_marker)
    if end_marker is None:
        return doc[start:]
    end = doc.index(end_marker, start + len(start_marker))
    return doc[start:end]


def test_t16_phase_b_section_cites_actual_vv_cell_counts_and_geometry_difference() -> None:
    doc = DOC_PATH.read_text(encoding="utf-8")
    vv = json.loads(VV_JSON_PATH.read_text(encoding="utf-8"))["cases"]
    sec511 = _section(doc, "#### 5.1.1", "### 5.2")

    # Phantom cell counts from an earlier unrecorded run must not appear
    assert "1,528,654" not in sec511
    assert "320,268" not in sec511

    # Actual cell counts from cfd_vv_report.json must be cited accurately
    assert f"{vv['grid_yplus_refined']['cells']:,}" in sec511
    assert f"{vv['grid_fine_asme']['cells']:,}" in sec511
    assert f"{vv['a12_pimple_unsteady']['cells']:,}" in sec511

    # Geometry / CG non-identity vs §5.1 a12_steady_vv must be disclosed
    assert "a12_steady_vv" in sec511
    assert "ジオメトリ" in sec511


def test_t16_section_52_and_53_disclose_legacy_geometry_mix() -> None:
    doc = DOC_PATH.read_text(encoding="utf-8")
    sec52 = _section(doc, "### 5.2", "### 5.3")
    sec53 = _section(doc, "### 5.3", "### 5.4")

    # §5.2 must disclose that thickness sweep uses legacy grid_medium rather than current grid_medium_asme
    assert "grid_medium" in sec52
    assert "grid_medium_asme" in sec52
    assert "旧" in sec52

    # §5.3 must disclose that the legacy 15 cases mix pre-uncut/legacy geometry with the 6 new 0g uncut cases
    assert "混在" in sec53 or "旧仕様" in sec53 or "旧ジオメトリ" in sec53


def test_t16_section_51_avoids_steady_rans_overclaim() -> None:
    doc = DOC_PATH.read_text(encoding="utf-8")
    sec51 = _section(doc, "### 5.1", "#### 5.1.1")

    assert "定常 RANS 近似の妥当性が確認された" not in sec51
    assert "短時間" in sec51
    assert "長時間" in sec51


def test_t16_section_1_describes_asymmetric_delta_cm0_perturbation_accurately() -> None:
    doc = DOC_PATH.read_text(encoding="utf-8")
    sec1 = _section(doc, "## 1.", "## 2.")

    # Must not misstate the perturbation as symmetric ±0.005
    assert r"対称 $\Delta C_{m0}=\pm 0.005$" not in sec1
    assert "対称 ΔCm0" not in sec1

    # Must reflect the actual 3 worst-case perturbations in benchmark.py (-0.005 low-speed, +0.005 mid-speed + symmetric roll/yaw)
    assert "-0.005" in sec1
    assert "+0.005" in sec1
    assert "3 ワーストケース" in sec1 or "3ワーストケース" in sec1
