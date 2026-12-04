#!/usr/bin/env python3
"""End-to-end automated OpenFOAM 3D viscous CFD calibration runner for Milcy-algorithm.

Exports a diverse suite of folded origami airframes to watertight STLs, runs OpenFOAM
(`blockMesh` -> `snappyHexMesh` -> `simpleFoam`), compares real viscous CFD `forceCoeffs`
against uncalibrated VLM predictions, fits `config/cfd_calibration.json` via Huber
least-squares, and reports before/after RMSE and Spearman rank correlation.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess

import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from milcy.aero.vlm import VLMSolver
from milcy.cfd.calibration import (
    DEFAULT_CALIBRATION_PATH,
    CFDCalibrationPoint,
    CFDCalibrationProfile,
    evaluate_calibration_holdout,
    fit_parsimonious_cfd_calibration,
    save_calibration_profile,
)
from milcy.cfd.openfoam_case import generate_openfoam_case, parse_openfoam_force_coeffs
from milcy.cfd.stl_export import export_candidate_to_stl
from milcy.origami.compiler import folded_nose_thickness_m
from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter


def _openfoam_env() -> Dict[str, str]:
    env = dict(os.environ)
    if not env.get("WM_PROJECT_DIR") and Path("/usr/share/openfoam/etc").is_dir():
        env["WM_PROJECT_DIR"] = "/usr/share/openfoam"
        env["FOAM_ETC"] = "/usr/share/openfoam/etc"
    return env


def _default_calibration_suite() -> List[Tuple[str, ParametricOrigamiConfig, List[Tuple[float, float]]]]:
    """Return diverse (candidate_id, config, [(speed_mps, alpha_deg), ...]) CFD suite."""
    return [
        (
            "cal_balanced_ballast12",
            ParametricOrigamiConfig(
                nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.65, nose_length_ratio=0.28, nose_ballast_g=1.2),
                keel=ParametricKeelSpec(keel_depth_ratio=0.08),
                wing=ParametricWingSpec(wingspan_ratio=0.75, dihedral_deg=3.5, elevon_left_deg=2.0, elevon_right_deg=2.0),
            ),
            [(6.0, 2.0), (8.0, 6.0), (10.0, 10.0)],
        ),
        (
            "cal_wide_wing_ballast15",
            ParametricOrigamiConfig(
                nose=ParametricNoseSpec(fold_count=5, taper_ratio=0.70, nose_length_ratio=0.32, nose_ballast_g=1.5),
                keel=ParametricKeelSpec(keel_depth_ratio=0.09),
                wing=ParametricWingSpec(wingspan_ratio=0.86, dihedral_deg=4.5, elevon_left_deg=4.0, elevon_right_deg=4.0),
            ),
            [(6.0, 4.0), (8.0, 8.0), (10.0, 2.0)],
        ),
        (
            "cal_dart_narrow_no_winglet",
            ParametricOrigamiConfig(
                nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.55, nose_length_ratio=0.26, nose_ballast_g=1.0),
                keel=ParametricKeelSpec(keel_depth_ratio=0.07),
                wing=ParametricWingSpec(wingspan_ratio=0.62, dihedral_deg=2.0, elevon_left_deg=0.0, elevon_right_deg=0.0, has_winglet=False),
            ),
            [(8.0, 2.0), (8.0, 6.0), (10.0, 8.0)],
        ),
    ]


def run_openfoam_calibration(
    work_dir: Path,
    end_time: int = 400,
    thickness_m: float = 0.002,
    write_config: bool = True,
    turbulence_model: str = "kOmegaSSTLM",
) -> Dict[str, Any]:
    """Run live OpenFOAM cases, fit CFDCalibrationProfile, and return verification report."""
    adapter = OrigamiAdapter()
    # Raw (uncalibrated) VLM solver for pairing raw_vlm vs real OpenFOAM CFD
    raw_cal = CFDCalibrationProfile(
        version="0.0-raw-uncalibrated",
        source="raw_vlm",
        low_ar_cl_alpha_blend=0.0,
        polhamus_kv=0.0,
        cd0_form_offset=0.0,
        cd0_layer_drag=0.0,
        oswald_efficiency_cap=0.95,
        cm0_bias=0.0,
        x_ac_shift_c=0.0,
    )
    raw_vlm = VLMSolver(device="cpu", calibration=raw_cal)
    env = _openfoam_env()

    points: List[CFDCalibrationPoint] = []
    case_logs: List[Dict[str, Any]] = []

    for cid, cfg, sweeps in _default_calibration_suite():
        cand = adapter.compile_candidate(cfg, candidate_id=cid)
        geom = cand.geometry
        if geom is None:
            continue
        s_ref = float(geom.planform_area_m2 or geom.wing_area_m2)
        c_ref = float(geom.chord_m)
        b_ref = float(geom.wingspan_m)
        ar = (b_ref * b_ref) / max(s_ref, 1.0e-4)

        cand_dir = work_dir / cid
        stl_path, _ = export_candidate_to_stl(cand, cand_dir, thickness_m=thickness_m)

        raw_cache: Any = getattr(cand, "_folded_cache", None)
        folded: Any = raw_cache[1] if (isinstance(raw_cache, tuple) and len(raw_cache) == 2) else raw_cache
        from milcy.aero.vlm import extract_vlm_panels_from_faces

        panels = extract_vlm_panels_from_faces(folded.faces, elevon_deg=0.0, n_span=12, n_chord=6)
        aic = raw_vlm._build_aic(panels)
        wake_mat = raw_vlm._build_wake_matrix(panels)

        # Match VLMSolver.evaluate_mesh 4-point linear regression for uncalibrated aerodynamic center
        import numpy as np

        alphas_ref = [-2.0, 2.0, 6.0, 10.0]
        cls_ref: List[float] = []
        cms_ref: List[float] = []
        for a_ref in alphas_ref:
            cl_r, _, cm_r, _, _ = raw_vlm.solve_alpha(
                panels, aic, a_ref, 8.0, geom.cg_m, s_ref, c_ref, ref_span_m=b_ref, wake_mat=wake_mat
            )
            cls_ref.append(cl_r)
            cms_ref.append(cm_r)
        cl_sl_raw, _ = np.polyfit(np.radians(alphas_ref), cls_ref, 1)
        cm_sl_raw, _ = np.polyfit(np.radians(alphas_ref), cms_ref, 1)
        vlm_x_ac_rel = float(cm_sl_raw / max(float(cl_sl_raw), 0.2))

        for speed_mps, alpha_deg in sweeps:
            case_dir = cand_dir / f"u{speed_mps:.0f}_a{alpha_deg:+.0f}"
            generate_openfoam_case(
                stl_path=stl_path,
                case_dir=case_dir,
                speed_mps=speed_mps,
                alpha_deg=alpha_deg,
                cg_m=geom.cg_m,
                ref_area_m2=s_ref,
                ref_chord_m=c_ref,
                solver="simpleFoam",
                end_time=end_time,
                turbulence_model=turbulence_model,
                n_surface_layers=12 if turbulence_model == "kOmegaSSTLM" else None,
            )
            subprocess.run(["blockMesh"], cwd=case_dir, env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(["surfaceFeatureExtract"], cwd=case_dir, env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(["snappyHexMesh", "-overwrite"], cwd=case_dir, env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(["simpleFoam"], cwd=case_dir, env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            coeff_path = case_dir / "postProcessing" / "forceCoeffs" / "0" / "coefficient.dat"
            cfd = parse_openfoam_force_coeffs(coeff_path, tail_fraction=0.25)

            v_cl, v_cdi, v_cm, _, _ = raw_vlm.solve_alpha(
                panels, aic, alpha_deg, speed_mps, geom.cg_m, s_ref, c_ref, ref_span_m=b_ref, wake_mat=wake_mat
            )
            re_val = speed_mps * c_ref / raw_vlm.nu
            cf_lam = 1.328 / (re_val ** 0.5)
            vert_wetted = raw_vlm._vertical_wetted_area(folded.faces) if hasattr(raw_vlm, "_vertical_wetted_area") else 0.0
            wet_ratio = min(max((sum(p.area for p in panels) + vert_wetted) / s_ref, 1.0), 4.5)
            v_cd0_raw = 2.0 * cf_lam * wet_ratio
            v_cd_raw = v_cd0_raw + v_cdi

            pt = CFDCalibrationPoint(
                candidate_id=cid,
                ar=ar,
                speed_mps=speed_mps,
                alpha_deg=alpha_deg,
                vlm_cl=v_cl,
                vlm_cd=v_cd_raw,
                vlm_cm=v_cm,
                cfd_cl=cfd["cl"],
                cfd_cd=cfd["cd"],
                cfd_cm=cfd["cm_pitch"],
                reynolds=re_val,
                layer_count=int(getattr(geom, "keel_layers", 4) or 4),
                nose_thickness_m=folded_nose_thickness_m(
                    paper_gsm=float(cfg.paper_gsm),
                    fold_count=int(cfg.nose.fold_count),
                    min_thickness_m=thickness_m,
                ),
                ref_chord_m=c_ref,
                vlm_cd0=v_cd0_raw,
                vlm_cdi=v_cdi,
                vlm_x_ac_rel=vlm_x_ac_rel,
            )
            is_conv = float(cfd.get("converged", 0.0)) >= 0.5
            if is_conv:
                points.append(pt)
            case_logs.append(
                {
                    "candidate_id": cid,
                    "ar": round(ar, 3),
                    "speed_mps": speed_mps,
                    "alpha_deg": alpha_deg,
                    "vlm_cl": round(v_cl, 4),
                    "cfd_cl": round(cfd["cl"], 4),
                    "vlm_cd": round(v_cd_raw, 4),
                    "cfd_cd": round(cfd["cd"], 4),
                    "vlm_cm": round(v_cm, 4),
                    "cfd_cm": round(cfd["cm_pitch"], 4),
                    "vlm_x_ac_rel": round(vlm_x_ac_rel, 4),
                    "converged": is_conv,
                    "cd_tail_std": round(float(cfd.get("cd_tail_std", 0.0)), 6),
                    "cl_tail_std": round(float(cfd.get("cl_tail_std", 0.0)), 6),
                }
            )

    before_metrics = evaluate_calibration_holdout(points, raw_cal)
    fitted_profile, after_metrics = fit_parsimonious_cfd_calibration(points)

    # Leave-one-airframe-out holdout check on the 3rd airframe
    train_pts = [p for p in points if p.candidate_id != "cal_dart_narrow_no_winglet"]
    test_pts = [p for p in points if p.candidate_id == "cal_dart_narrow_no_winglet"]
    holdout_prof, _ = fit_parsimonious_cfd_calibration(train_pts)
    holdout_metrics = evaluate_calibration_holdout(test_pts, holdout_prof)

    if write_config:
        save_calibration_profile(fitted_profile, DEFAULT_CALIBRATION_PATH)

    report = {
        "total_cfd_cases": len(points),
        "cases": case_logs,
        "before_raw_vlm": before_metrics,
        "after_cfd_fitted": after_metrics,
        "leave_one_airframe_out_holdout": holdout_metrics,
        "fitted_profile": fitted_profile.to_dict(),
    }
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "openfoam_calibration_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run live OpenFOAM 3D viscous CFD calibration suite")
    parser.add_argument("--work-dir", type=str, default="/tmp/milcy_openfoam_cal")
    parser.add_argument("--end-time", type=int, default=400)
    parser.add_argument("--no-write-config", action="store_true")
    args = parser.parse_args()
    rep = run_openfoam_calibration(
        work_dir=Path(args.work_dir),
        end_time=args.end_time,
        write_config=not args.no_write_config,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
