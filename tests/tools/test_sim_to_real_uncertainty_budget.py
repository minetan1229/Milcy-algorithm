"""Regression tests for Sim-to-Real integrated uncertainty budget & pass/fail criteria (ID 9-1)."""

from __future__ import annotations

import json
import math

from tools.eval_sim_to_real_uncertainty_budget import (
    DEFAULT_OUT_JSON,
    DEFAULT_OUT_MD,
    compute_uncertainty_budget,
    render_markdown_summary,
)


def test_archived_uncertainty_budget_json_and_md_exist() -> None:
    assert DEFAULT_OUT_JSON.is_file()
    assert DEFAULT_OUT_MD.is_file()

    data = json.loads(DEFAULT_OUT_JSON.read_text(encoding="utf-8"))
    comps = data["components"]
    comp_ids = {c["id"] for c in comps}
    for required in (
        "u_num_cfd",
        "vlm_loao_cl_cd",
        "vlm_loao_cm0",
        "added_mass_omission",
        "aeroelastic_wing_flex",
        "ground_effect_wieselsberger",
        "hand_fold_springback",
        "launch_speed_jitter",
        "launch_pitch_jitter",
    ):
        assert required in comp_ids, f"Missing uncertainty component: {required}"

    d_nom = data["reference_airframe"]["nominal_distance_m"]
    assert d_nom > 1.0
    assert data["reference_airframe"]["strict_v2_ok"] is True

    rss_expected = math.sqrt(sum(c["delta_distance_m"] ** 2 for c in comps))
    lin_expected = sum(c["delta_distance_m"] for c in comps)
    assert math.isclose(data["totals"]["rss_combined_m"], rss_expected, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(data["totals"]["linear_conservative_m"], lin_expected, rel_tol=1e-9, abs_tol=1e-9)
    assert data["totals"]["rss_combined_m"] <= data["totals"]["linear_conservative_m"] + 1e-12

    criteria = data["preregistered_pass_fail_criteria"]["criteria"]
    assert len(criteria) >= 4
    md = DEFAULT_OUT_MD.read_text(encoding="utf-8")
    assert "SR-1" in md and "SR-4" in md and "aeroelastic_wing_flex" in md


def test_compute_uncertainty_budget_live() -> None:
    report = compute_uncertainty_budget(duration_s=4.0)
    assert report["reference_airframe"]["nominal_distance_m"] > 1.0
    assert report["totals"]["rss_combined_m"] > 0.0
    md = render_markdown_summary(report)
    assert "Root-Sum-Square Combined" in md
