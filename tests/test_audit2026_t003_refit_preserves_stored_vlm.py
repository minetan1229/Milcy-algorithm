"""Regression tests for T003: refit_from_openfoam_report preserves stored matched-geometry VLM values."""
from __future__ import annotations

import json
from pathlib import Path

from tools.calibrate_from_openfoam import refit_from_openfoam_report


def test_t003_refit_preserves_stored_matched_geometry_vlm_values(tmp_path: Path) -> None:
    report_path = Path("docs/data/openfoam_calibration_report.json")
    out_path = tmp_path / "refit_report.json"
    res = refit_from_openfoam_report(report_path, output_report_path=out_path, write_config=False)

    assert res["after_cfd_fitted"]["cl_rmse"] == res["after_cfd_fitted"]["cl_rmse"]
    assert abs(res["after_cfd_fitted"]["cl_rmse"] - 0.01251) < 1.0e-3
    assert abs(res["after_cfd_fitted"]["cm_rmse"] - 0.00421) < 1.0e-3
    assert res["fitted_profile"]["x_ac_shift_c"] > 0.0
    assert abs(res["fitted_profile"]["x_ac_shift_c"] - 0.00605) < 1.0e-3

    # Verify stored VLM fields were preserved case-by-case
    orig = json.loads(report_path.read_text(encoding="utf-8"))
    orig_map = {
        (c["candidate_id"], float(c["speed_mps"]), float(c["alpha_deg"])): c for c in orig["cases"]
    }
    for c in res["cases"]:
        ref = orig_map[(c["candidate_id"], float(c["speed_mps"]), float(c["alpha_deg"]))]
        assert abs(float(c["vlm_cl"]) - float(ref["vlm_cl"])) < 1.0e-5
        assert abs(float(c["vlm_cm"]) - float(ref["vlm_cm"])) < 1.0e-5
        assert abs(float(c["vlm_x_ac_rel"]) - float(ref["vlm_x_ac_rel"])) < 1.0e-5


def test_t003_refit_falls_back_cleanly_when_stored_vlm_fields_omitted(tmp_path: Path) -> None:
    src = json.loads(Path("docs/data/openfoam_calibration_report.json").read_text(encoding="utf-8"))
    stripped_cases = []
    for c in src["cases"]:
        stripped = {
            k: v
            for k, v in c.items()
            if k not in ("vlm_cl", "vlm_cd", "vlm_cm", "vlm_x_ac_rel", "ar", "aspect_ratio", "ref_chord_m")
        }
        stripped_cases.append(stripped)
    synthetic = dict(src)
    synthetic["cases"] = stripped_cases
    syn_path = tmp_path / "synthetic_report.json"
    syn_path.write_text(json.dumps(synthetic, indent=2), encoding="utf-8")

    out_path = tmp_path / "synthetic_refit.json"
    res = refit_from_openfoam_report(syn_path, output_report_path=out_path, write_config=False)
    assert len(res["cases"]) == len(stripped_cases)
    assert res["after_cfd_fitted"]["cl_rmse"] > 0.0
    assert out_path.exists()
