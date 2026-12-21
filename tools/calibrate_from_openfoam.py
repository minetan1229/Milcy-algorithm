#!/usr/bin/env python3
"""End-to-end automated OpenFOAM 3D viscous CFD calibration runner for Milcy-algorithm.

Exports a diverse suite of folded origami airframes to watertight thin-shell STLs, runs
OpenFOAM (`blockMesh` -> `snappyHexMesh` -> `simpleFoam`), filters unconverged runs,
pairs real viscous CFD `forceCoeffs` against uncalibrated VLM predictions (including
`vlm_x_ac_rel` for exact Polhamus vortex pitch-moment SSOT parity with 6DoF), fits
`config/cfd_calibration.json` via MAP-regularized Huber least-squares, and reports
before/after RMSE, leave-one-airframe-out CV, and active-bound diagnostics.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import shutil
import subprocess
import time
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from milcy.aero.vlm import VLMPanel, VLMSolver, extract_vlm_panels_from_faces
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
from milcy.origami.compiler import folded_nose_thickness_m


def _openfoam_env() -> Dict[str, str]:
    env = dict(os.environ)
    if not env.get("WM_PROJECT_DIR") and Path("/usr/share/openfoam/etc").is_dir():
        env["WM_PROJECT_DIR"] = "/usr/share/openfoam"
        env["FOAM_ETC"] = "/usr/share/openfoam/etc"
    return env


def _parse_checkmesh_log(log_text: str) -> Dict[str, Any]:
    cells: Optional[int] = None
    m = re.search(r"cells:\s+(\d+)", log_text)
    if m:
        cells = int(m.group(1))
    max_skew: Optional[float] = None
    m = re.search(r"Max skewness\s*=\s*([0-9.eE+-]+)", log_text)
    if m:
        max_skew = float(m.group(1))
    non_ortho_max: Optional[float] = None
    m = re.search(r"Mesh non-orthogonality Max:\s+([0-9.eE+-]+)", log_text)
    if m:
        non_ortho_max = float(m.group(1))
    return {
        "cell_count": cells,
        "mesh_ok": "Mesh OK." in log_text,
        "max_skewness": round(max_skew, 4) if max_skew is not None else None,
        "non_orthogonality_max": round(non_ortho_max, 4) if non_ortho_max is not None else None,
    }


def _compute_case_yplus(case_dir: Path, env: Dict[str, str]) -> Dict[str, Optional[float]]:
    log_path = case_dir / "log.yPlus"
    if not log_path.exists():
        with log_path.open("w", encoding="utf-8") as lf:
            subprocess.run(
                ["simpleFoam", "-postProcess", "-func", "yPlus", "-latestTime"],
                cwd=case_dir,
                env=env,
                check=False,
                stdout=lf,
                stderr=subprocess.STDOUT,
            )
    txt_log = log_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(
        r"patch\s+airframe\s+y\+\s*:\s*min\s*=\s*([0-9.eE+-]+),\s*max\s*=\s*([0-9.eE+-]+),\s*average\s*=\s*([0-9.eE+-]+)",
        txt_log,
    )
    if not m:
        return {"yplus_min": None, "yplus_avg": None, "yplus_max": None}
    return {
        "yplus_min": round(float(m.group(1)), 4),
        "yplus_max": round(float(m.group(2)), 4),
        "yplus_avg": round(float(m.group(3)), 4),
    }


CALIBRATION_AR_DOMAIN_META: Dict[str, Any] = {
    "portrait_a4_reachable_ar_range": [0.632, 1.210],
    "uncovered_low_ar_range": [0.632, 0.703],
    "next_recalibration_target_ar_range": [0.65, 1.21],
    "naming_note": (
        "cal_glider_high_ar (wingspan_ratio=0.88, winglet_angle_deg=55 deg) has measured "
        "AR ~ 0.995 < cal_dart_narrow_no_winglet (AR ~ 1.181) because 55 deg upward winglets "
        "reduce horizontal projected span; legacy ID is retained for offline report parity."
    ),
}


def build_ar_domain_meta(measured_ars: Sequence[float]) -> Dict[str, Any]:
    """Build ar_domain metadata with uncovered_low_ar_range derived dynamically from measured ARs."""
    reachable_lo = float(CALIBRATION_AR_DOMAIN_META["portrait_a4_reachable_ar_range"][0])
    if measured_ars:
        min_ar = round(min(float(a) for a in measured_ars), 3)
        max_ar = round(max(float(a) for a in measured_ars), 3)
        measured_range: List[float] = [min_ar, max_ar]
        uncovered_low: List[float] = [reachable_lo, min_ar] if min_ar > reachable_lo else []
    else:
        measured_range = []
        uncovered_low = list(CALIBRATION_AR_DOMAIN_META["portrait_a4_reachable_ar_range"])
    return {
        **CALIBRATION_AR_DOMAIN_META,
        "uncovered_low_ar_range": uncovered_low,
        "measured_suite_ar_range": measured_range,
    }


def _build_provenance(command: Optional[str] = None) -> Dict[str, str]:
    """Capture reproducibility provenance metadata (git commit, runtime versions, UTC timestamp, CLI)."""
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=_REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        git_commit = "unknown"
    return {
        "git_commit": git_commit,
        "python_version": platform.python_version(),
        "numpy_version": str(np.__version__),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": command if command is not None else " ".join(sys.argv),
    }


def _default_calibration_suite() -> List[Tuple[str, ParametricOrigamiConfig, List[Tuple[float, float]]]]:
    """Return 7-airframe x 3-point (21-case) CFD calibration suite (measured AR in [0.703, 1.181]).

    Covers both the 5 legacy baseline airframes and the 2 Tier-0-valid low-AR darts
    (cal_low_ar_dart_070, cal_low_ar_dart_080) under pure A4 80 g/m^2, 0 g ballast.
    """
    return [
        (
            "cal_balanced_ballast12",
            ParametricOrigamiConfig(
                nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.65, nose_length_ratio=0.28, nose_ballast_g=0.0),
                keel=ParametricKeelSpec(keel_depth_ratio=0.08),
                wing=ParametricWingSpec(wingspan_ratio=0.75, dihedral_deg=3.5, elevon_left_deg=2.0, elevon_right_deg=2.0),
            ),
            [(6.0, 2.0), (8.0, 6.0), (10.0, 10.0)],
        ),
        (
            "cal_wide_wing_ballast15",
            ParametricOrigamiConfig(
                nose=ParametricNoseSpec(fold_count=5, taper_ratio=0.70, nose_length_ratio=0.32, nose_ballast_g=0.0),
                keel=ParametricKeelSpec(keel_depth_ratio=0.09),
                wing=ParametricWingSpec(wingspan_ratio=0.86, dihedral_deg=4.5, elevon_left_deg=4.0, elevon_right_deg=4.0),
            ),
            [(6.0, 4.0), (8.0, 8.0), (10.0, 2.0)],
        ),
        (
            "cal_dart_narrow_no_winglet",
            ParametricOrigamiConfig(
                nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.55, nose_length_ratio=0.26, nose_ballast_g=0.0),
                keel=ParametricKeelSpec(keel_depth_ratio=0.07),
                wing=ParametricWingSpec(wingspan_ratio=0.62, dihedral_deg=2.0, elevon_left_deg=0.0, elevon_right_deg=0.0, has_winglet=False),
            ),
            [(8.0, 2.0), (8.0, 6.0), (10.0, 8.0)],
        ),
        (
            # Legacy ID: 55 deg winglets shrink projected span so measured AR (~0.995) < narrow no-winglet (~1.181)
            "cal_glider_high_ar",
            ParametricOrigamiConfig(
                nose=ParametricNoseSpec(fold_count=3, taper_ratio=0.75, nose_length_ratio=0.30, nose_ballast_g=0.0),
                keel=ParametricKeelSpec(keel_depth_ratio=0.08),
                wing=ParametricWingSpec(wingspan_ratio=0.88, dihedral_deg=5.0, elevon_left_deg=3.0, elevon_right_deg=3.0, winglet_angle_deg=55.0),
            ),
            [(6.0, 2.0), (8.0, 6.0), (10.0, 8.0)],
        ),
        (
            "cal_heavy_nose_6fold",
            ParametricOrigamiConfig(
                nose=ParametricNoseSpec(fold_count=6, taper_ratio=0.60, nose_length_ratio=0.34, nose_ballast_g=0.0),
                keel=ParametricKeelSpec(keel_depth_ratio=0.10),
                wing=ParametricWingSpec(wingspan_ratio=0.70, dihedral_deg=3.0, elevon_left_deg=1.5, elevon_right_deg=1.5),
            ),
            [(6.0, 4.0), (8.0, 8.0), (10.0, 4.0)],
        ),
        (
            # Low-AR dart 1: measured AR ~ 0.703 (in [0.65, 0.75])
            "cal_low_ar_dart_070",
            ParametricOrigamiConfig(
                nose=ParametricNoseSpec(fold_count=5, taper_ratio=0.52, nose_length_ratio=0.28, nose_ballast_g=0.0),
                keel=ParametricKeelSpec(keel_depth_ratio=0.10),
                wing=ParametricWingSpec(
                    wingspan_ratio=0.45,
                    dihedral_deg=2.5,
                    elevon_left_deg=1.5,
                    elevon_right_deg=1.5,
                    has_winglet=True,
                    winglet_angle_deg=75.0,
                ),
                paper_gsm=80.0,
            ),
            [(6.0, 4.0), (8.0, 8.0), (10.0, 4.0)],
        ),
        (
            # Low-AR dart 2: measured AR ~ 0.796 (in [0.76, 0.88])
            "cal_low_ar_dart_080",
            ParametricOrigamiConfig(
                nose=ParametricNoseSpec(fold_count=3, taper_ratio=0.52, nose_length_ratio=0.28, nose_ballast_g=0.0),
                keel=ParametricKeelSpec(keel_depth_ratio=0.10),
                wing=ParametricWingSpec(
                    wingspan_ratio=0.45,
                    dihedral_deg=2.5,
                    elevon_left_deg=1.5,
                    elevon_right_deg=1.5,
                    has_winglet=True,
                    winglet_angle_deg=75.0,
                ),
                paper_gsm=80.0,
            ),
            [(6.0, 4.0), (8.0, 8.0), (10.0, 4.0)],
        ),
    ]


def compute_raw_vlm_x_ac_rel(
    raw_vlm: VLMSolver,
    panels: List[VLMPanel],
    aic: Any,
    wake_mat: Any,
    speed_mps: float,
    cg_m: Tuple[float, float, float],
    s_ref: float,
    c_ref: float,
    b_ref: float,
) -> float:
    """Compute raw VLM aerodynamic-center lever arm (x_ac - x_cg)/c = dCm/dCL for SSOT calibration."""
    cl_lo, _, cm_lo, _, _ = raw_vlm.solve_alpha(
        panels, aic, 2.0, speed_mps, cg_m, s_ref, c_ref, ref_span_m=b_ref, wake_mat=wake_mat
    )
    cl_hi, _, cm_hi, _, _ = raw_vlm.solve_alpha(
        panels, aic, 6.0, speed_mps, cg_m, s_ref, c_ref, ref_span_m=b_ref, wake_mat=wake_mat
    )
    d_alpha = math.radians(4.0)
    cl_slope = (cl_hi - cl_lo) / d_alpha
    cm_slope = (cm_hi - cm_lo) / d_alpha
    return float(cm_slope / max(abs(cl_slope), 0.2))


def build_calibration_point_from_vlm_cfd(
    *,
    candidate_id: str,
    ar: float,
    speed_mps: float,
    alpha_deg: float,
    v_cl: float,
    v_cd0_raw: float,
    v_cdi: float,
    v_cm: float,
    vlm_x_ac_rel: float,
    cfd: Dict[str, float],
    reynolds: float,
    layer_count: int,
    nose_thickness_m: float,
    ref_chord_m: float,
    require_converged: bool = True,
) -> Optional[CFDCalibrationPoint]:
    """Create a CFDCalibrationPoint with vlm_x_ac_rel, rejecting unconverged CFD runs when required."""
    if require_converged and float(cfd.get("converged", 1.0)) < 0.5:
        return None
    return CFDCalibrationPoint(
        candidate_id=candidate_id,
        ar=ar,
        speed_mps=speed_mps,
        alpha_deg=alpha_deg,
        vlm_cl=v_cl,
        vlm_cd=v_cd0_raw + v_cdi,
        vlm_cm=v_cm,
        cfd_cl=float(cfd["cl"]),
        cfd_cd=float(cfd["cd"]),
        cfd_cm=float(cfd["cm_pitch"]),
        reynolds=reynolds,
        layer_count=layer_count,
        nose_thickness_m=nose_thickness_m,
        ref_chord_m=ref_chord_m,
        vlm_cd0=v_cd0_raw,
        vlm_cdi=v_cdi,
        vlm_x_ac_rel=float(vlm_x_ac_rel),
    )


def run_openfoam_calibration(
    work_dir: Path,
    end_time: int = 400,
    thickness_m: float = 0.0008,
    write_config: bool = True,
    turbulence_model: str = "kOmegaSSTLM",
    require_converged: bool = True,
    workers: int = 1,
    csg_union: bool = True,
    output_report_path: Optional[Path] = None,
    surface_refinement_level: int = 6,
) -> Dict[str, Any]:
    """Run live OpenFOAM cases, fit CFDCalibrationProfile, and return verification report."""
    adapter = OrigamiAdapter()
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
    skipped_unconverged: List[Dict[str, Any]] = []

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
        stl_path, _ = export_candidate_to_stl(
            cand,
            cand_dir,
            thickness_m=thickness_m,
            csg_union=csg_union,
            strict_csg=csg_union,
        )

        raw_cache: Any = getattr(cand, "_folded_cache", None)
        folded: Any = raw_cache[1] if (isinstance(raw_cache, tuple) and len(raw_cache) == 2) else raw_cache

        panels = extract_vlm_panels_from_faces(folded.faces, elevon_deg=0.0, n_span=12, n_chord=6)
        aic = raw_vlm._build_aic(panels)
        wake_mat = raw_vlm._build_wake_matrix(panels)
        vlm_x_ac_rel = compute_raw_vlm_x_ac_rel(
            raw_vlm, panels, aic, wake_mat, 8.0, geom.cg_m, s_ref, c_ref, b_ref
        )

        # Build polyMesh once per airframe (geometry is invariant across speed/alpha sweeps)
        mesh_template_dir = cand_dir / f"_mesh_template_L{surface_refinement_level}"
        checkmesh_log = mesh_template_dir / "log.checkMesh"
        if not (mesh_template_dir / "constant" / "polyMesh").is_dir():
            t_mesh = time.time()
            print(f"[mesh] building {cid} (AR={ar:.3f}, csg_union={csg_union})...", file=sys.stderr, flush=True)
            generate_openfoam_case(
                stl_path=stl_path,
                case_dir=mesh_template_dir,
                speed_mps=8.0,
                alpha_deg=4.0,
                cg_m=geom.cg_m,
                ref_area_m2=s_ref,
                ref_chord_m=c_ref,
                solver="simpleFoam",
                end_time=end_time,
                turbulence_model=turbulence_model,
                n_surface_layers=8 if turbulence_model == "kOmegaSSTLM" else None,
                surface_refinement_level=surface_refinement_level,
            )
            subprocess.run(["blockMesh"], cwd=mesh_template_dir, env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(["surfaceFeatureExtract"], cwd=mesh_template_dir, env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(["snappyHexMesh", "-overwrite"], cwd=mesh_template_dir, env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            with checkmesh_log.open("w", encoding="utf-8") as lf:
                subprocess.run(["checkMesh", "-allGeometry", "-allTopology"], cwd=mesh_template_dir, env=env, check=False, stdout=lf, stderr=subprocess.STDOUT)
            mesh_stats = _parse_checkmesh_log(checkmesh_log.read_text(encoding="utf-8", errors="replace"))
            print(f"[mesh] {cid} done in {time.time() - t_mesh:.1f}s: {mesh_stats}", file=sys.stderr, flush=True)
        else:
            if not checkmesh_log.exists():
                with checkmesh_log.open("w", encoding="utf-8") as lf:
                    subprocess.run(["checkMesh", "-allGeometry", "-allTopology"], cwd=mesh_template_dir, env=env, check=False, stdout=lf, stderr=subprocess.STDOUT)
            mesh_stats = _parse_checkmesh_log(checkmesh_log.read_text(encoding="utf-8", errors="replace"))

        def _run_sweep(item: Tuple[float, float]) -> Tuple[float, float, Path]:
            spd, alp = item
            c_dir = cand_dir / f"u{spd:.0f}_a{alp:+.0f}_L{surface_refinement_level}"
            coeff_f = c_dir / "postProcessing" / "forceCoeffs" / "0" / "coefficient.dat"
            if not coeff_f.exists():
                t_sw = time.time()
                print(f"[solve] start {cid} U={spd:.0f} alpha={alp:+.0f}", file=sys.stderr, flush=True)
                generate_openfoam_case(
                    stl_path=stl_path,
                    case_dir=c_dir,
                    speed_mps=spd,
                    alpha_deg=alp,
                    cg_m=geom.cg_m,
                    ref_area_m2=s_ref,
                    ref_chord_m=c_ref,
                    solver="simpleFoam",
                    end_time=end_time,
                    turbulence_model=turbulence_model,
                    n_surface_layers=8 if turbulence_model == "kOmegaSSTLM" else None,
                    surface_refinement_level=surface_refinement_level,
                )
                dst_poly = c_dir / "constant" / "polyMesh"
                if dst_poly.exists():
                    shutil.rmtree(dst_poly)
                shutil.copytree(mesh_template_dir / "constant" / "polyMesh", dst_poly)
                subprocess.run(["simpleFoam"], cwd=c_dir, env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                _compute_case_yplus(c_dir, env)
                print(f"[solve] done  {cid} U={spd:.0f} alpha={alp:+.0f} in {time.time() - t_sw:.1f}s", file=sys.stderr, flush=True)
            else:
                _compute_case_yplus(c_dir, env)
            return spd, alp, c_dir

        max_w = max(1, int(workers))
        if max_w > 1 and len(sweeps) > 1:
            with ThreadPoolExecutor(max_workers=min(max_w, len(sweeps))) as pool:
                completed_sweeps = list(pool.map(_run_sweep, sweeps))
        else:
            completed_sweeps = [_run_sweep(sw) for sw in sweeps]

        for speed_mps, alpha_deg, case_dir in completed_sweeps:

            coeff_path = case_dir / "postProcessing" / "forceCoeffs" / "0" / "coefficient.dat"
            cfd = parse_openfoam_force_coeffs(coeff_path, tail_fraction=0.25, ref_chord_m=c_ref, ref_span_m=b_ref)

            v_cl, v_cdi, v_cm, _, _ = raw_vlm.solve_alpha(
                panels, aic, alpha_deg, speed_mps, geom.cg_m, s_ref, c_ref, ref_span_m=b_ref, wake_mat=wake_mat
            )
            re_val = speed_mps * c_ref / raw_vlm.nu
            cf_lam = 1.328 / (re_val ** 0.5)
            vert_wetted = raw_vlm._vertical_wetted_area(folded.faces) if hasattr(raw_vlm, "_vertical_wetted_area") else 0.0
            wet_ratio = min(max((sum(p.area for p in panels) + vert_wetted) / s_ref, 1.0), 4.5)
            v_cd0_raw = 2.0 * cf_lam * wet_ratio

            pt = build_calibration_point_from_vlm_cfd(
                candidate_id=cid,
                ar=ar,
                speed_mps=speed_mps,
                alpha_deg=alpha_deg,
                v_cl=v_cl,
                v_cd0_raw=v_cd0_raw,
                v_cdi=v_cdi,
                v_cm=v_cm,
                vlm_x_ac_rel=vlm_x_ac_rel,
                cfd=cfd,
                reynolds=re_val,
                layer_count=int(getattr(geom, "keel_layers", 4) or 4),
                nose_thickness_m=folded_nose_thickness_m(
                    paper_gsm=float(cfg.paper_gsm),
                    fold_count=int(cfg.nose.fold_count),
                    min_thickness_m=thickness_m,
                ),
                ref_chord_m=c_ref,
                require_converged=require_converged,
            )
            yp = _compute_case_yplus(case_dir, env)
            log_entry = {
                "candidate_id": cid,
                "ar": round(ar, 3),
                "speed_mps": speed_mps,
                "alpha_deg": alpha_deg,
                "vlm_x_ac_rel": round(vlm_x_ac_rel, 4),
                "vlm_cl": round(v_cl, 4),
                "cfd_cl": round(cfd["cl"], 4),
                "vlm_cd": round(v_cd0_raw + v_cdi, 4),
                "cfd_cd": round(cfd["cd"], 4),
                "vlm_cm": round(v_cm, 4),
                "cfd_cm": round(cfd["cm_pitch"], 4),
                "converged": bool(cfd.get("converged", 0.0) >= 0.5),
                "cd_tail_std": round(float(cfd.get("cd_tail_std", 0.0)), 6),
                "cl_tail_std": round(float(cfd.get("cl_tail_std", 0.0)), 6),
                "cm_tail_std": round(float(cfd.get("cm_tail_std", 0.0)), 6),
                "drift_slope": {
                    "cd": round(float(cfd.get("cd_drift_slope", 0.0)), 8),
                    "cl": round(float(cfd.get("cl_drift_slope", 0.0)), 8),
                    "cm": round(float(cfd.get("cm_drift_slope", 0.0)), 8),
                },
                "yplus_min": yp["yplus_min"],
                "yplus_avg": yp["yplus_avg"],
                "yplus_max": yp["yplus_max"],
                "mesh_ok": bool(mesh_stats["mesh_ok"]),
                "cell_count": mesh_stats["cell_count"],
                "max_skewness": mesh_stats["max_skewness"],
                "csg_union": bool(csg_union),
            }
            if pt is None:
                skipped_unconverged.append(log_entry)
                continue
            points.append(pt)
            case_logs.append(log_entry)

    # 3D VLM already resolves finite-span low-AR downwash; avoid double-attenuating CL_alpha
    # (low_ar_cl_alpha_blend=0.0 eliminates polhamus_kv / oswald_efficiency_cap active bounds).
    fit_base = CFDCalibrationProfile(
        low_ar_cl_alpha_blend=0.0,
        polhamus_kv=1.10,
        cd0_form_offset=0.014,
        cd0_layer_drag=0.0,
        oswald_efficiency_cap=0.65,
        cl0_bias=0.0,
        cm0_bias=0.0,
        x_ac_shift_c=0.0,
    )
    before_metrics = evaluate_calibration_holdout(points, raw_cal)
    fitted_profile, after_metrics = fit_parsimonious_cfd_calibration(points, base=fit_base, reg_weight=0.10)

    train_pts = [p for p in points if p.candidate_id != "cal_dart_narrow_no_winglet"]
    test_pts = [p for p in points if p.candidate_id == "cal_dart_narrow_no_winglet"]
    holdout_prof, _ = fit_parsimonious_cfd_calibration(train_pts, base=fit_base, reg_weight=0.10)
    holdout_metrics = evaluate_calibration_holdout(test_pts, holdout_prof)

    if write_config and points:
        save_calibration_profile(fitted_profile, DEFAULT_CALIBRATION_PATH)

    measured_ars = [float(c["ar"]) for c in case_logs]
    ar_domain_meta = build_ar_domain_meta(measured_ars)
    report = {
        "provenance": _build_provenance(),
        "ar_domain": ar_domain_meta,
        "total_cfd_cases": len(points),
        "skipped_unconverged_count": len(skipped_unconverged),
        "skipped_unconverged": skipped_unconverged,
        "thickness_m": float(thickness_m),
        "end_time": int(end_time),
        "turbulence_model": turbulence_model,
        "csg_union": bool(csg_union),
        "surface_refinement_level": int(surface_refinement_level),
        "cases": case_logs,
        "before_raw_vlm": before_metrics,
        "after_cfd_fitted": after_metrics,
        "leave_one_airframe_out_holdout": holdout_metrics,
        "fitted_profile": fitted_profile.to_dict(),
    }
    work_dir.mkdir(parents=True, exist_ok=True)
    report_json = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    (work_dir / "openfoam_calibration_report.json").write_text(report_json, encoding="utf-8")
    if output_report_path is not None:
        output_report_path.parent.mkdir(parents=True, exist_ok=True)
        output_report_path.write_text(report_json, encoding="utf-8")
    return report


def refit_from_openfoam_report(
    report_path: Path,
    output_report_path: Optional[Path] = None,
    write_config: bool = True,
    *,
    preserve_recorded_vlm: bool = True,
    allow_mixed_geometry_overwrite: bool = False,
) -> Dict[str, Any]:
    """Deterministically refit CFDCalibrationProfile against stored OpenFOAM CFD truths.

    By default (`preserve_recorded_vlm=True`), preserves each recorded case's historical VLM
    predictions so legacy geometries are never paired with mismatched current-HEAD 0g VLM, and
    blocks overwriting `config/cfd_calibration.json` when mixed-geometry drift is detected unless
    `allow_mixed_geometry_overwrite=True`.
    """
    existing = json.loads(report_path.read_text(encoding="utf-8"))
    thickness_m = float(existing.get("thickness_m", 0.0008))
    end_time = int(existing.get("end_time", 250))
    turbulence_model = str(existing.get("turbulence_model", "kOmegaSSTLM"))
    case_lookup = {
        (str(c["candidate_id"]), float(c["speed_mps"]), float(c["alpha_deg"])): c
        for c in existing.get("cases", [])
    }

    adapter = OrigamiAdapter()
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
        raw_cache: Any = getattr(cand, "_folded_cache", None)
        folded: Any = raw_cache[1] if (isinstance(raw_cache, tuple) and len(raw_cache) == 2) else raw_cache
        panels = extract_vlm_panels_from_faces(folded.faces, elevon_deg=0.0, n_span=12, n_chord=6)
        aic = raw_vlm._build_aic(panels)
        wake_mat = raw_vlm._build_wake_matrix(panels)
        vlm_x_ac_rel = compute_raw_vlm_x_ac_rel(
            raw_vlm, panels, aic, wake_mat, 8.0, geom.cg_m, s_ref, c_ref, b_ref
        )
        vert_wetted = raw_vlm._vertical_wetted_area(folded.faces) if hasattr(raw_vlm, "_vertical_wetted_area") else 0.0
        wet_ratio = min(max((sum(pn.area for pn in panels) + vert_wetted) / s_ref, 1.0), 4.5)

        for speed_mps, alpha_deg in sweeps:
            rec = case_lookup.get((cid, float(speed_mps), float(alpha_deg)))
            if rec is None:
                raise KeyError(f"Missing OpenFOAM case ({cid}, {speed_mps}, {alpha_deg}) in {report_path}")
            rec_ar = float(rec.get("ar", ar))
            if abs(rec_ar - ar) > 0.02 and write_config and not allow_mixed_geometry_overwrite:
                raise ValueError(
                    f"Mixed-geometry drift detected for {cid} (recorded AR={rec_ar:.3f} vs current AR={ar:.3f}); "
                    "refusing to overwrite production config/cfd_calibration.json without allow_mixed_geometry_overwrite=True."
                )
            re_val = speed_mps * c_ref / raw_vlm.nu
            if preserve_recorded_vlm and all(k in rec for k in ("vlm_cl", "vlm_cd", "vlm_cm")):
                v_cl = float(rec["vlm_cl"])
                v_cm = float(rec["vlm_cm"])
                v_cd_rec = float(rec["vlm_cd"])
                v_cdi = (v_cl * v_cl) / max(math.pi * max(rec_ar, 0.2) * 0.95, 1.0e-6)
                v_cd0_raw = max(v_cd_rec - v_cdi, 0.0)
                case_x_ac_rel = float(rec.get("vlm_x_ac_rel", vlm_x_ac_rel))
                case_ar = rec_ar
            else:
                v_cl, v_cdi, v_cm, _, _ = raw_vlm.solve_alpha(
                    panels, aic, alpha_deg, speed_mps, geom.cg_m, s_ref, c_ref, ref_span_m=b_ref, wake_mat=wake_mat
                )
                v_cd0_raw = 2.0 * (1.328 / (re_val ** 0.5)) * wet_ratio
                case_x_ac_rel = vlm_x_ac_rel
                case_ar = ar
            cfd = {
                "cl": float(rec["cfd_cl"]),
                "cd": float(rec["cfd_cd"]),
                "cm_pitch": float(rec["cfd_cm"]),
                "converged": 1.0 if bool(rec.get("converged", True)) else 0.0,
            }
            pt = build_calibration_point_from_vlm_cfd(
                candidate_id=cid,
                ar=case_ar,
                speed_mps=speed_mps,
                alpha_deg=alpha_deg,
                v_cl=v_cl,
                v_cd0_raw=v_cd0_raw,
                v_cdi=v_cdi,
                v_cm=v_cm,
                vlm_x_ac_rel=case_x_ac_rel,
                cfd=cfd,
                reynolds=re_val,
                layer_count=int(getattr(geom, "keel_layers", 4) or 4),
                nose_thickness_m=folded_nose_thickness_m(
                    paper_gsm=float(cfg.paper_gsm),
                    fold_count=int(cfg.nose.fold_count),
                    min_thickness_m=thickness_m,
                ),
                ref_chord_m=c_ref,
                require_converged=True,
            )
            if pt is None:
                continue
            points.append(pt)
            case_logs.append(
                {
                    "candidate_id": cid,
                    "ar": round(case_ar, 3),
                    "speed_mps": speed_mps,
                    "alpha_deg": alpha_deg,
                    "vlm_x_ac_rel": round(case_x_ac_rel, 6),
                    "vlm_cl": round(v_cl, 6),
                    "cfd_cl": float(rec["cfd_cl"]),
                    "vlm_cd": round(v_cd0_raw + v_cdi, 6),
                    "cfd_cd": float(rec["cfd_cd"]),
                    "vlm_cm": round(v_cm, 6),
                    "cfd_cm": float(rec["cfd_cm"]),
                    "converged": bool(rec.get("converged", True)),
                    "cd_tail_std": float(rec.get("cd_tail_std", 0.0)),
                    "cl_tail_std": float(rec.get("cl_tail_std", 0.0)),
                    **{
                        k: rec[k]
                        for k in (
                            "cm_tail_std",
                            "drift_slope",
                            "yplus_min",
                            "yplus_avg",
                            "yplus_max",
                            "mesh_ok",
                            "cell_count",
                            "max_skewness",
                            "csg_union",
                        )
                        if k in rec
                    },
                }
            )

    fit_base = CFDCalibrationProfile(
        low_ar_cl_alpha_blend=0.0,
        polhamus_kv=1.10,
        cd0_form_offset=0.014,
        cd0_layer_drag=0.0,
        oswald_efficiency_cap=0.65,
        cl0_bias=0.0,
        cm0_bias=0.0,
        x_ac_shift_c=0.0,
    )
    before_metrics = evaluate_calibration_holdout(points, raw_cal)
    fitted_profile, after_metrics = fit_parsimonious_cfd_calibration(points, base=fit_base, reg_weight=0.10)

    train_pts = [pt for pt in points if pt.candidate_id != "cal_dart_narrow_no_winglet"]
    test_pts = [pt for pt in points if pt.candidate_id == "cal_dart_narrow_no_winglet"]
    holdout_prof, _ = fit_parsimonious_cfd_calibration(train_pts, base=fit_base, reg_weight=0.10)
    holdout_metrics = evaluate_calibration_holdout(test_pts, holdout_prof)

    if write_config and points:
        save_calibration_profile(fitted_profile, DEFAULT_CALIBRATION_PATH)

    measured_ars = [float(c["ar"]) for c in case_logs]
    ar_domain_meta = build_ar_domain_meta(measured_ars)
    report = {
        "provenance": _build_provenance(),
        "ar_domain": ar_domain_meta,
        "total_cfd_cases": len(points),
        "skipped_unconverged_count": 0,
        "skipped_unconverged": [],
        "thickness_m": thickness_m,
        "end_time": end_time,
        "turbulence_model": turbulence_model,
        "refit_mode": "offline_refit_from_openfoam_truths",
        "cases": case_logs,
        "before_raw_vlm": before_metrics,
        "after_cfd_fitted": after_metrics,
        "leave_one_airframe_out_holdout": holdout_metrics,
        "fitted_profile": fitted_profile.to_dict(),
    }
    dst = output_report_path or report_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run live OpenFOAM 3D viscous CFD calibration suite")
    parser.add_argument("--work-dir", type=str, default="/tmp/milcy_openfoam_cal")
    parser.add_argument("--end-time", type=int, default=400)
    parser.add_argument("--thickness-m", type=float, default=0.0008)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--turbulence-model", type=str, default="kOmegaSSTLM")
    parser.add_argument("--surface-refinement-level", type=int, default=6, help="snappyHexMesh max surface level (6=VM Mesh OK, 7=HPC y+<1)")
    parser.add_argument("--no-csg-union", action="store_true")
    parser.add_argument("--allow-unconverged", action="store_true")
    parser.add_argument("--no-write-config", action="store_true")
    parser.add_argument("--refit-from-report", type=str, default=None, help="Offline refit using stored OpenFOAM CFD truths in report JSON")
    parser.add_argument("--output-report", type=str, default=None, help="Optional output path for refitted calibration report JSON")
    args = parser.parse_args()
    if args.refit_from_report:
        rep = refit_from_openfoam_report(
            report_path=Path(args.refit_from_report),
            output_report_path=Path(args.output_report) if args.output_report else None,
            write_config=not args.no_write_config,
        )
    else:
        rep = run_openfoam_calibration(
            work_dir=Path(args.work_dir),
            end_time=args.end_time,
            thickness_m=args.thickness_m,
            write_config=not args.no_write_config,
            turbulence_model=args.turbulence_model,
            require_converged=not args.allow_unconverged,
            workers=args.workers,
            csg_union=not args.no_csg_union,
            output_report_path=Path(args.output_report) if args.output_report else None,
            surface_refinement_level=args.surface_refinement_level,
        )
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
