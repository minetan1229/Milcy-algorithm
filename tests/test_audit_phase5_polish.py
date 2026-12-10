"""Phase 5 blind-review polish regression tests."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from milcy.aero.vlm import VLMSolver, extract_vlm_panels_from_faces
from milcy.interfaces import ParametricWingSpec
from tools._crease_style import resolve_step_crease_style
from tools.analyze_sim_to_real import CSV_FIELDNAMES, analyze_trials


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_phase5_sim_to_real_markdown_rho_no_cr(tmp_path: Path) -> None:
    """Stratified Spearman Markdown must emit literal \\rho with no raw carriage-return bytes."""
    csv_path = tmp_path / "trials.csv"
    md_path = tmp_path / "report.md"
    rows = [
        {"design_id": "d1", "trial_idx": 1, "launch_speed_class": "low_6ms", "sim_distance_m": 5.0, "measured_distance_m": 4.5, "launch_height_m": 1.5},
        {"design_id": "d2", "trial_idx": 1, "launch_speed_class": "low_6ms", "sim_distance_m": 7.0, "measured_distance_m": 6.5, "launch_height_m": 1.5},
        {"design_id": "d3", "trial_idx": 1, "launch_speed_class": "low_6ms", "sim_distance_m": 9.0, "measured_distance_m": 8.4, "launch_height_m": 1.5},
        {"design_id": "d1", "trial_idx": 1, "launch_speed_class": "mid_10ms", "sim_distance_m": 10.0, "measured_distance_m": 9.2, "launch_height_m": 1.5},
        {"design_id": "d2", "trial_idx": 1, "launch_speed_class": "mid_10ms", "sim_distance_m": 13.0, "measured_distance_m": 12.1, "launch_height_m": 1.5},
        {"design_id": "d3", "trial_idx": 1, "launch_speed_class": "mid_10ms", "sim_distance_m": 16.0, "measured_distance_m": 15.0, "launch_height_m": 1.5},
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        for r in rows:
            full = {k: "" for k in CSV_FIELDNAMES}
            full.update(r)
            writer.writerow(full)

    analyze_trials(csv_path, output_md=md_path, bootstrap=100, seed=42)
    md_text = md_path.read_text(encoding="utf-8")
    assert "\r" not in md_text
    assert r"$\rho=" in md_text
    assert r"(mean $\rho =" in md_text


def test_phase5_vlm_solve_alpha_rejects_non_positive_or_nan_refs() -> None:
    """solve_alpha must enforce the same finite & positive reference-dimension guard as solve_alphas_batch."""
    solver = VLMSolver()
    face = SimpleNamespace(
        poly3d=[(0.0, 0.0, -0.1), (0.0, 0.0, 0.1), (-0.2, 0.0, 0.1), (-0.2, 0.0, -0.1)],
        group="wing",
    )
    panels = extract_vlm_panels_from_faces([face], n_span=4, n_chord=2)
    assert len(panels) > 0

    for s_ref, c_ref, b_ref in [
        (0.0, 0.2, 0.2),
        (-0.04, 0.2, 0.2),
        (float("nan"), 0.2, 0.2),
        (0.04, 0.0, 0.2),
        (0.04, 0.2, -0.2),
    ]:
        with pytest.raises(ValueError, match="finite and positive"):
            solver.solve_alpha(panels, None, 6.0, 8.0, (0.0, 0.0, 0.0), s_ref, c_ref, b_ref)


def test_phase5_crease_style_gusset_badge_precedes_elevon() -> None:
    """When badge_map provides a dedicated 'gusset' badge, elevon_gusset_l must select it before 'elevon'."""
    wing = ParametricWingSpec(elevon_left_deg=-6.0, elevon_right_deg=-6.0)
    _, badge_dedicated, _ = resolve_step_crease_style(
        "elevon_gusset_l", True, wing, badge_map={"elevon": "⑧", "gusset": "⑨"}
    )
    assert badge_dedicated == "⑨"

    _, badge_fallback, _ = resolve_step_crease_style(
        "elevon_gusset_l", True, wing, badge_map={"elevon": "⑧"}
    )
    assert badge_fallback == "⑧"


def test_phase5_cfd_vv_json_divergent_cd_and_yplus_caveat() -> None:
    """Divergent cd GCI must set p_used=None and yplus_sensitivity_vs_grid_fine must disclose cross-snapshot caveat."""
    vv = json.loads((REPO_ROOT / "docs" / "data" / "cfd_vv_report.json").read_text(encoding="utf-8"))
    cd = vv["gci_asme_summary"]["cd"]
    assert cd["convergence_type"] == "divergent"
    assert cd["p_used"] is None
    assert cd["extrapolated_fine"] is None
    assert cd["gci_fine_pct"] is None

    caveat = vv["yplus_sensitivity_vs_grid_fine"].get("comparison_caveat", "")
    assert "Cross-snapshot" in caveat and "grid_medium_asme" in caveat


def test_phase5_paper_limitations_discloses_10x5_and_winglet_deadzone() -> None:
    """PAPER_VERIFICATION_AND_LIMITATIONS.md §5.6 must clarify 10x5 default and 33.37 deg winglet deadzone."""
    doc = (REPO_ROOT / "docs" / "PAPER_VERIFICATION_AND_LIMITATIONS.md").read_text(encoding="utf-8")
    assert "10x5" in doc
    assert "33.37" in doc
