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
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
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
    end_time: int = 240,
    thickness_m: float = 0.002,
    write_config: bool = True,
    turbulence_model: str = "kOmegaSSTLM",
    max_workers: int = 2,
) -> Dict[str, Any]:
    """Run live OpenFOAM cases, fit CFDCalibrationProfile, and return verification report."""
    adapter = OrigamiAdapter()
    # Raw (uncalibrated) VLM solver for pairing raw_vlm vs real OpenFOAM CFD
    raw_cal = CFDCalibrationProfile(
        version="0.0-raw-uncalibrated",
        source="raw_vlm",
        low_ar_cl_alpha_blend=0.0,
        polhamus_kv=0.0,
        cd0_form_offset=0.012,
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

        # Build polyMesh ONCE per airframe and reuse across (speed, alpha) sweeps
        mesh_template_dir = cand_dir / "_mesh_template"
        generate_openfoam_case(
            stl_path=stl_path,
            case_dir=mesh_template_dir,
            speed_mps=sweeps[0][0],
            alpha_deg=sweeps[0][1],
            cg_m=geom.cg_m,
            ref_area_m2=s_ref,
            ref_chord_m=c_ref,
            solver="simpleFoam",
            end_time=end_time,
            turbulence_model=turbulence_model,
        )
        subprocess.run(["blockMesh"], cwd=mesh_template_dir, env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["snappyHexMesh", "-overwrite"], cwd=mesh_template_dir, env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        template_polymesh = mesh_template_dir / "constant" / "polyMesh"

        sweep_dirs: List[Tuple[float, float, Path]] = []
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
            )
            dst_polymesh = case_dir / "constant" / "polyMesh"
            if dst_polymesh.exists():
                shutil.rmtree(dst_polymesh)
            shutil.copytree(template_polymesh, dst_polymesh)
            sweep_dirs.append((speed_mps, alpha_deg, case_dir))

        def _solve_one(item: Tuple[float, float, Path]) -> None:
            _, _, cdir = item
            subprocess.run(["simpleFoam"], cwd=cdir, env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as ex:
            list(ex.map(_solve_one, sweep_dirs))

        for speed_mps, alpha_deg, case_dir in sweep_dirs:

            coeff_path = case_dir / "postProcessing" / "forceCoeffs" / "0" / "coefficient.dat"
            cfd = parse_openfoam_force_coeffs(coeff_path, tail_fraction=0.25)

            v_cl, v_cdi, v_cm, _, _ = raw_vlm.solve_alpha(
                panels, aic, alpha_deg, speed_mps, geom.cg_m, s_ref, c_ref, ref_span_m=b_ref, wake_mat=wake_mat
            )
            re_val = speed_mps * c_ref / raw_vlm.nu
            cf_lam = 1.328 / (re_val ** 0.5)
            import numpy as _np
            from milcy.cfd.stl_export import folded_nose_thickness_m
            vert_area = 0.0
            for _f in folded.faces:
                _poly = getattr(_f, "poly3d", None)
                if not _poly or len(_poly) < 3:
                    continue
                _arr = _np.asarray(_poly, dtype=float)
                _v0 = _arr[0]
                for _k in range(1, len(_arr) - 1):
                    _n = _np.cross(_arr[_k] - _v0, _arr[_k + 1] - _v0)
                    _mag = float(_np.linalg.norm(_n))
                    if _mag > 1.0e-10 and abs(_n[1] / _mag) < 0.25:
                        vert_area += 0.5 * _mag
            wet_ratio = min(max((sum(p.area for p in panels) + vert_area) / s_ref, 1.0), 4.5)
            v_cd_raw = 2.0 * cf_lam * wet_ratio + v_cdi
            nose_t_m = folded_nose_thickness_m(
                paper_gsm=float(cfg.paper_gsm),
                fold_count=int(getattr(cfg.nose, "fold_count", 4)),
            )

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
                nose_thickness_m=nose_t_m,
                ref_chord_m=c_ref,
            )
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
                    "cd_tail_drift": round(cfd["cd_tail_drift"], 4),
                    "cl_tail_drift": round(cfd["cl_tail_drift"], 4),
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
    parser.add_argument("--end-time", type=int, default=300)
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
