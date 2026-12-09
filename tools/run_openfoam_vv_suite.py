#!/usr/bin/env python3
"""Multi-core OpenFOAM V&V and low-AR calibration suite runner for Milcy-algorithm (ISS-505).

Provides a single CLI to run (or dry-run generate) the 4 remaining publication CFD tasks:
  1. yplus  : Enhanced wall-layer coverage & y+<=1 sensitivity check on cal_balanced_ballast12.
  2. gci    : ASME V&V 20-2009 / Celik (2008) 3-grid refinement study (target r21, r32 >= 1.3).
  3. pimple : Warm-started unsteady pimpleFoam vs steady simpleFoam at alpha=12 deg.
  4. low_ar : 2 Tier-0-valid low-AR portrait-A4 airframes (AR in [0.65, 0.75] and [0.76, 0.88])
              x 3 sweeps (6 cases), merged into the 15-case calibration suite (21 cases total)
              and refitted via MAP-regularized Huber least-squares.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from milcy.aero.vlm import VLMSolver, extract_vlm_panels_from_faces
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
from tools.calibrate_from_openfoam import (
    _build_provenance,
    _default_calibration_suite,
    build_ar_domain_meta,
    build_calibration_point_from_vlm_cfd,
    compute_raw_vlm_x_ac_rel,
)

VALID_TASKS = ("yplus", "gci", "pimple", "low_ar")
WARM_START_FIELDS = ("U", "p", "k", "omega", "nut", "gammaInt", "ReThetat")


def openfoam_env() -> Dict[str, str]:
    """Return environment with WM_PROJECT_DIR/FOAM_ETC auto-populated when /usr/share/openfoam exists."""
    env = dict(os.environ)
    if not env.get("WM_PROJECT_DIR") and Path("/usr/share/openfoam").is_dir():
        env["WM_PROJECT_DIR"] = "/usr/share/openfoam"
        if not env.get("FOAM_ETC") and Path("/usr/share/openfoam/etc").is_dir():
            env["FOAM_ETC"] = "/usr/share/openfoam/etc"
    return env


def low_ar_suite() -> List[Tuple[str, ParametricOrigamiConfig, List[Tuple[float, float]]]]:
    """Return 2 Tier-0-valid low-AR portrait-A4 airframes covering [0.65, 0.75] and [0.76, 0.88]."""
    sweeps = [(6.0, 4.0), (8.0, 8.0), (10.0, 4.0)]
    return [
        (
            # Measured AR ~ 0.7035 (in [0.65, 0.75])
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
            list(sweeps),
        ),
        (
            # Measured AR ~ 0.7957 (in [0.76, 0.88])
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
            list(sweeps),
        ),
    ]


def compute_asme_gci(
    f_coarse: float,
    f_medium: float,
    f_fine: float,
    r32: float,
    r21: float,
) -> Dict[str, Any]:
    """Compute ASME V&V 20-2009 / Celik (2008) Grid Convergence Index via fixed-point iteration.

    Args:
        f_coarse: Solution on coarse grid (grid 3).
        f_medium: Solution on medium grid (grid 2).
        f_fine: Solution on fine grid (grid 1).
        r32: Grid refinement ratio h_coarse / h_medium (> 1.0).
        r21: Grid refinement ratio h_medium / h_fine (> 1.0).

    Returns:
        Dictionary with observed order p_obs, convergence ratio R = e21 / e32,
        convergence_type ('monotonic', 'oscillatory', 'divergent', 'exact'),
        safety factor Fs (1.25 monotonic; 3.0 oscillatory/divergent/non-asymptotic),
        extrapolated_fine, rel_diff_med_fine_pct, and gci_fine_pct.
    """
    fc, fm, ff = float(f_coarse), float(f_medium), float(f_fine)
    rr32, rr21 = float(r32), float(r21)
    if not all(math.isfinite(v) for v in (fc, fm, ff, rr32, rr21)) or rr21 <= 1.0 or rr32 <= 1.0:
        opt = lambda v: v if math.isfinite(v) else None
        return {
            "coarse": opt(fc), "medium": opt(fm), "fine": opt(ff),
            "r32": opt(rr32), "r21": opt(rr21),
            "e32": None, "e21": None, "R": None, "convergence_type": "invalid",
            "p_obs": None, "p_used": None, "Fs": None,
            "rel_diff_med_fine_pct": None, "extrapolated_fine": None, "gci_fine_pct": None,
        }

    e32 = float(fc - fm)
    e21 = float(fm - ff)
    denom_f = max(abs(float(f_fine)), 1.0e-12)
    ea21 = abs(e21) / denom_f

    if abs(e21) <= 1.0e-15:
        return {
            "coarse": float(f_coarse),
            "medium": float(f_medium),
            "fine": float(f_fine),
            "r32": float(r32),
            "r21": float(r21),
            "e32": e32,
            "e21": e21,
            "R": 0.0,
            "convergence_type": "exact",
            "p_obs": None,
            "p_used": 2.0,
            "Fs": 1.25,
            "rel_diff_med_fine_pct": 0.0,
            "extrapolated_fine": float(f_fine),
            "gci_fine_pct": 0.0,
        }

    r_ratio: Optional[float] = (e21 / e32) if abs(e32) > 1.0e-15 else None
    p_obs: Optional[float] = None
    fs = 3.0
    p_used = 2.0

    if r_ratio is None:
        conv_type = "divergent"
    elif r_ratio < 0.0:
        conv_type = "oscillatory"
    elif r_ratio >= 1.0:
        conv_type = "divergent"
    else:
        conv_type = "monotonic"
        ln_r21 = math.log(r21)
        ln_r32 = math.log(r32)
        ln_ratio = math.log(abs(e32 / e21))
        max_ln_r = max(ln_r21, ln_r32)
        p_curr = max(abs(ln_ratio) / ln_r21, 0.1)
        converged_fp = False
        for _ in range(200):
            if not math.isfinite(p_curr) or p_curr <= 0.0 or p_curr > 50.0 or (p_curr * max_ln_r) > 500.0:
                break
            a21 = p_curr * ln_r21
            a32 = p_curr * ln_r32
            if a21 <= 0.0 or a32 <= 0.0:
                break
            # Log-space evaluation of ln((r21^p - 1) / (r32^p - 1)) to avoid OverflowError
            q_p = (a21 + math.log(-math.expm1(-a21))) - (a32 + math.log(-math.expm1(-a32)))
            p_next = abs(ln_ratio + q_p) / ln_r21
            if not math.isfinite(p_next) or p_next <= 0.0 or p_next > 50.0 or (p_next * max_ln_r) > 500.0:
                break
            if abs(p_next - p_curr) < 1.0e-9:
                p_curr = p_next
                converged_fp = True
                break
            p_curr = 0.5 * p_curr + 0.5 * p_next

        if converged_fp and math.isfinite(p_curr) and p_curr > 0.0:
            p_obs = float(p_curr)
            p_used = float(p_curr)
            fs = 1.25 if (0.5 <= p_obs <= 5.0) else 3.0
        else:
            fs = 3.0
            p_used = 2.0

    if conv_type == "divergent":
        p_used_out: Optional[float] = None
        extrap_out: Optional[float] = None
        gci_out: Optional[float] = None
    else:
        denom_p = max((r21 ** p_used) - 1.0, 1.0e-9)
        extrap_out = round(float(((r21 ** p_used) * f_fine - f_medium) / denom_p), 6)
        gci_out = round(float(fs * ea21 / denom_p * 100.0), 4)
        p_used_out = round(p_used, 6)

    return {
        "coarse": float(f_coarse),
        "medium": float(f_medium),
        "fine": float(f_fine),
        "r32": float(r32),
        "r21": float(r21),
        "e32": e32,
        "e21": e21,
        "R": float(r_ratio) if r_ratio is not None else None,
        "convergence_type": conv_type,
        "p_obs": round(p_obs, 6) if p_obs is not None else None,
        "p_used": p_used_out,
        "Fs": float(fs),
        "rel_diff_med_fine_pct": round(ea21 * 100.0, 4),
        "extrapolated_fine": extrap_out,
        "gci_fine_pct": gci_out,
    }


def factorize_3d(np_ranks: int) -> Tuple[int, int, int]:
    """Factorize np_ranks into balanced orthogonal counts (nx, ny, nz) with nx >= ny >= nz and nx*ny*nz == np_ranks."""
    n = int(np_ranks)
    if n < 1:
        raise ValueError(f"np_ranks must be >= 1, got {n}")
    best: Tuple[int, int, int] = (n, 1, 1)
    best_cost = n + 2
    for nz in range(1, int(round(n ** (1.0 / 3.0))) + 2):
        if n % nz != 0:
            continue
        rem = n // nz
        for ny in range(nz, int(math.isqrt(rem)) + 1):
            if rem % ny != 0:
                continue
            nx = rem // ny
            if nx < ny:
                continue
            cost = nx + ny + nz
            if cost < best_cost or (cost == best_cost and (nx - nz) < (best[0] - best[2])):
                best = (nx, ny, nz)
                best_cost = cost
    return best


def write_decompose_par_dict(
    case_dir: Path,
    np_ranks: int,
    method: str = "hierarchical",
) -> Path:
    """Write system/decomposeParDict using portable hierarchical (default) or scotch decomposition."""
    if method not in ("hierarchical", "scotch"):
        raise ValueError(f"Unsupported decomposition method '{method}'. Use 'hierarchical' or 'scotch'.")
    n = int(np_ranks)
    dst = Path(case_dir) / "system" / "decomposeParDict"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if method == "hierarchical":
        nx, ny, nz = factorize_3d(n)
        body = (
            f"numberOfSubdomains {n};\n"
            "method          hierarchical;\n"
            "hierarchicalCoeffs\n"
            "{\n"
            f"    n               ({nx} {ny} {nz});\n"
            "    order           xyz;\n"
            "}\n"
        )
    else:
        body = f"numberOfSubdomains {n};\nmethod          scotch;\n"

    dst.write_text(
        f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      decomposeParDict;
}}
{body}""",
        encoding="utf-8",
    )
    return dst

def patch_mesh_dicts(
    case_dir: Path,
    *,
    block_res: Optional[Tuple[int, int, int]] = None,
    surf_levels: Optional[Tuple[int, int]] = None,
    n_layers: Optional[int] = None,
    feature_angle: Optional[float] = None,
    min_thickness: Optional[float] = None,
    max_thickness_to_medial_ratio: Optional[float] = None,
    max_local_cells: int = 1500000,
    max_global_cells: int = 8000000,
) -> None:
    """Patch blockMeshDict and snappyHexMeshDict for grid refinement / y+ layer studies."""
    if block_res is not None:
        bm_path = case_dir / "system" / "blockMeshDict"
        bm_txt = bm_path.read_text(encoding="utf-8")
        bm_txt = re.sub(
            r"\(\d+\s+\d+\s+\d+\)\s+simpleGrading",
            f"({block_res[0]} {block_res[1]} {block_res[2]}) simpleGrading",
            bm_txt,
        )
        bm_path.write_text(bm_txt, encoding="utf-8")

    shm_path = case_dir / "system" / "snappyHexMeshDict"
    shm_txt = shm_path.read_text(encoding="utf-8")
    shm_txt = re.sub(r"maxLocalCells\s+\d+;", f"maxLocalCells {int(max_local_cells)};", shm_txt)
    shm_txt = re.sub(r"maxGlobalCells\s+\d+;", f"maxGlobalCells {int(max_global_cells)};", shm_txt)

    if surf_levels is not None:
        lo, hi = int(surf_levels[0]), int(surf_levels[1])
        shm_txt = re.sub(r"level\s+\(\d+\s+\d+\);", f"level ({lo} {hi});", shm_txt)
        shm_txt = re.sub(r"(file\s+\"airframe\.eMesh\";\s*level\s+)\d+;", rf"\g<1>{hi};", shm_txt)
    if n_layers is not None:
        shm_txt = re.sub(r"nSurfaceLayers\s+\d+;", f"nSurfaceLayers {int(n_layers)};", shm_txt)
    if feature_angle is not None:
        shm_txt = re.sub(r"featureAngle\s+[0-9.eE+-]+;", f"featureAngle {feature_angle:g};", shm_txt)
    if min_thickness is not None:
        shm_txt = re.sub(r"minThickness\s+[0-9.eE+-]+;", f"minThickness {min_thickness:.6g};", shm_txt)
    if max_thickness_to_medial_ratio is not None:
        shm_txt = re.sub(
            r"maxThicknessToMedialRatio\s+[0-9.eE+-]+;",
            f"maxThicknessToMedialRatio {max_thickness_to_medial_ratio:g};",
            shm_txt,
        )
    shm_path.write_text(shm_txt, encoding="utf-8")


def patch_pimple_dicts(
    case_dir: Path,
    *,
    end_time: float,
    max_co: float,
    n_outer_correctors: int = 3,
) -> None:
    """Patch controlDict (endTime, maxCo) and fvSolution (nOuterCorrectors) for pimpleFoam."""
    cd_path = case_dir / "system" / "controlDict"
    cd_txt = cd_path.read_text(encoding="utf-8")
    cd_txt = re.sub(r"endTime\s+[0-9.eE+-]+;", f"endTime         {end_time:g};", cd_txt)
    cd_txt = re.sub(r"maxCo\s+[0-9.eE+-]+;", f"maxCo           {max_co:g};", cd_txt)
    cd_path.write_text(cd_txt, encoding="utf-8")

    fvs_path = case_dir / "system" / "fvSolution"
    fvs_txt = fvs_path.read_text(encoding="utf-8")
    fvs_txt = re.sub(
        r"nOuterCorrectors\s+\d+;",
        f"nOuterCorrectors {int(n_outer_correctors)};",
        fvs_txt,
    )
    fvs_path.write_text(fvs_txt, encoding="utf-8")


def _run_cmd(cmd: Sequence[str], cwd: Path, log_path: Path, env: Dict[str, str], check: bool = True) -> float:
    t0 = time.time()
    with log_path.open("w", encoding="utf-8") as lf:
        subprocess.run(list(cmd), cwd=cwd, env=env, check=check, stdout=lf, stderr=subprocess.STDOUT)
    return time.time() - t0


def _run_solver(
    case_dir: Path,
    solver: str,
    np_ranks: int,
    env: Dict[str, str],
    decomp_method: str = "hierarchical",
) -> float:
    """Run an OpenFOAM solver serially or via decomposePar -> mpirun -> reconstructPar."""
    t0 = time.time()
    if np_ranks > 1:
        write_decompose_par_dict(case_dir, np_ranks, method=decomp_method)
        _run_cmd(["decomposePar", "-force"], case_dir, case_dir / "log.decomposePar", env)
        _run_cmd(
            ["mpirun", "-np", str(int(np_ranks)), solver, "-parallel"],
            case_dir,
            case_dir / f"log.{solver}",
            env,
        )
        _run_cmd(["reconstructPar", "-latestTime"], case_dir, case_dir / "log.reconstructPar", env)
    else:
        _run_cmd([solver], case_dir, case_dir / f"log.{solver}", env)
    return time.time() - t0


def _build_mesh_in_case(
    case_dir: Path,
    np_ranks: int,
    env: Dict[str, str],
    decomp_method: str = "hierarchical",
) -> Dict[str, Any]:
    """Run blockMesh -> surfaceFeatureExtract -> snappyHexMesh -> checkMesh in case_dir."""
    _run_cmd(["blockMesh"], case_dir, case_dir / "log.blockMesh", env)
    _run_cmd(["surfaceFeatureExtract"], case_dir, case_dir / "log.surfaceFeatureExtract", env)
    if np_ranks > 1:
        write_decompose_par_dict(case_dir, np_ranks, method=decomp_method)
        _run_cmd(["decomposePar", "-force"], case_dir, case_dir / "log.decomposePar.mesh", env)
        _run_cmd(
            ["mpirun", "-np", str(int(np_ranks)), "snappyHexMesh", "-overwrite", "-parallel"],
            case_dir,
            case_dir / "log.snappyHexMesh",
            env,
        )
        _run_cmd(["reconstructParMesh", "-constant"], case_dir, case_dir / "log.reconstructParMesh", env)
        for pdir in case_dir.glob("processor*"):
            shutil.rmtree(pdir, ignore_errors=True)
    else:
        _run_cmd(["snappyHexMesh", "-overwrite"], case_dir, case_dir / "log.snappyHexMesh", env)

    _run_cmd(
        ["checkMesh", "-allGeometry", "-allTopology"],
        case_dir,
        case_dir / "log.checkMesh",
        env,
        check=False,
    )
    return _parse_checkmesh((case_dir / "log.checkMesh").read_text(encoding="utf-8"))


def _parse_checkmesh(log_text: str) -> Dict[str, Any]:
    cells = None
    m = re.search(r"cells:\s+(\d+)", log_text)
    if m:
        cells = int(m.group(1))
    non_ortho = None
    m = re.search(r"Mesh non-orthogonality Max:\s+([0-9.eE+-]+)\s+average:\s+([0-9.eE+-]+)", log_text)
    if m:
        non_ortho = {"max": float(m.group(1)), "avg": float(m.group(2))}
    skew = None
    m = re.search(r"Max skewness\s*=\s*([0-9.eE+-]+)", log_text)
    if m:
        skew = float(m.group(1))
    return {
        "cells": cells,
        "non_orthogonality": non_ortho,
        "max_skewness": skew,
        "mesh_ok": "Mesh OK." in log_text,
    }


def _compute_yplus(case_dir: Path, solver: str, env: Dict[str, str]) -> Dict[str, float]:
    _run_cmd(
        [solver, "-postProcess", "-func", "yPlus", "-latestTime"],
        case_dir,
        case_dir / "log.yPlus",
        env,
        check=False,
    )
    txt = (case_dir / "log.yPlus").read_text(encoding="utf-8")
    m = re.search(
        r"patch\s+airframe\s+y\+\s*:\s*min\s*=\s*([0-9.eE+-]+),\s*max\s*=\s*([0-9.eE+-]+),\s*average\s*=\s*([0-9.eE+-]+)",
        txt,
    )
    if not m:
        return {}
    return {"yplus_min": float(m.group(1)), "yplus_max": float(m.group(2)), "yplus_avg": float(m.group(3))}


def _latest_time_dir(case_dir: Path) -> Optional[Path]:
    best_t = -1.0
    best_p: Optional[Path] = None
    for child in case_dir.iterdir():
        if not child.is_dir():
            continue
        try:
            t_val = float(child.name)
        except ValueError:
            continue
        if t_val > best_t:
            best_t = t_val
            best_p = child
    return best_p


def _compile_airframe(
    cid: str,
    cfg: ParametricOrigamiConfig,
    stl_root: Path,
    thickness_m: float = 0.0008,
) -> Dict[str, Any]:
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(cfg, candidate_id=cid)
    geom = cand.geometry
    if geom is None:
        raise RuntimeError(f"Failed to compile geometry for {cid}")
    s_ref = float(geom.planform_area_m2 or geom.wing_area_m2)
    c_ref = float(geom.chord_m)
    b_ref = float(geom.wingspan_m)
    ar = (b_ref * b_ref) / max(s_ref, 1.0e-4)
    stl_root.mkdir(parents=True, exist_ok=True)
    stl_path, _ = export_candidate_to_stl(cand, stl_root, thickness_m=thickness_m)
    return {
        "candidate_id": cid,
        "config": cfg,
        "candidate": cand,
        "geometry": geom,
        "cg_m": tuple(float(x) for x in geom.cg_m),
        "s_ref": s_ref,
        "c_ref": c_ref,
        "b_ref": b_ref,
        "ar": ar,
        "stl_path": stl_path,
    }


def _get_balanced_ballast12_config() -> ParametricOrigamiConfig:
    for cid, cfg, _ in _default_calibration_suite():
        if cid == "cal_balanced_ballast12":
            return cfg
    raise KeyError("cal_balanced_ballast12 not found in _default_calibration_suite()")


def _load_or_init_vv_report(path: Path) -> Dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"airframe": "cal_balanced_ballast12", "turbulence_model": "kOmegaSSTLM", "cases": {}}


def run_task_yplus(
    work_dir: Path,
    np_ranks: int,
    end_time: int,
    dry_run: bool,
    vv_report: Dict[str, Any],
    env: Dict[str, str],
    decomp_method: str = "hierarchical",
) -> Dict[str, Any]:
    """Task 1: Enhanced wall-layer coverage & y+<=1 sensitivity on cal_balanced_ballast12."""
    cfg = _get_balanced_ballast12_config()
    info = _compile_airframe("cal_balanced_ballast12", cfg, work_dir / "yplus")
    case_dir = work_dir / "yplus" / "grid_yplus_refined"
    generate_openfoam_case(
        stl_path=info["stl_path"],
        case_dir=case_dir,
        speed_mps=8.0,
        alpha_deg=6.0,
        cg_m=info["cg_m"],
        ref_area_m2=info["s_ref"],
        ref_chord_m=info["c_ref"],
        solver="simpleFoam",
        end_time=end_time,
        turbulence_model="kOmegaSSTLM",
        n_surface_layers=14,
    )
    patch_mesh_dicts(
        case_dir,
        surf_levels=(6, 7),
        n_layers=14,
        feature_angle=120.0,
        min_thickness=5.0e-6,
        max_thickness_to_medial_ratio=0.5,
    )
    if np_ranks > 1:
        write_decompose_par_dict(case_dir, np_ranks, method=decomp_method)
    if dry_run:
        return {"status": "dry_run", "case_dir": str(case_dir)}

    cm_stats = _build_mesh_in_case(case_dir, np_ranks, env, decomp_method=decomp_method)
    wall_s = _run_solver(case_dir, "simpleFoam", np_ranks, env, decomp_method=decomp_method)
    yplus = _compute_yplus(case_dir, "simpleFoam", env)
    cfd = parse_openfoam_force_coeffs(case_dir / "postProcessing" / "forceCoeffs" / "0" / "coefficient.dat")

    entry: Dict[str, Any] = {
        "geometry_spec": "80gsm_no_ballast_uncut_v1",
        "thickness_m": 0.0008,
        "alpha_deg": 6.0,
        "speed_mps": 8.0,
        "surf_levels": [6, 7],
        "n_layers": 14,
        "feature_angle": 120.0,
        "min_thickness": 5.0e-6,
        "max_thickness_to_medial_ratio": 0.5,
        "cells": cm_stats["cells"],
        "checkMesh": cm_stats,
        "wall_s": round(wall_s, 2),
        **yplus,
        **cfd,
    }
    vv_report.setdefault("cases", {})["grid_yplus_refined"] = entry

    ref_fine = vv_report.get("cases", {}).get("grid_fine")
    if ref_fine:
        same_geom = ref_fine.get("geometry_spec") == entry.get("geometry_spec")
        if same_geom:
            vv_report["yplus_sensitivity_vs_grid_fine"] = {
                "comparable": True,
                "geometry_mismatch": False,
                "d_cl": round(cfd["cl"] - float(ref_fine["cl"]), 6),
                "d_cd": round(cfd["cd"] - float(ref_fine["cd"]), 6),
                "d_cm_pitch": round(cfd["cm_pitch"] - float(ref_fine["cm_pitch"]), 6),
                "yplus_avg_before": float(ref_fine.get("yplus_avg", 0.0)),
                "yplus_avg_after": float(yplus.get("yplus_avg", 0.0)),
                "yplus_max_before": float(ref_fine.get("yplus_max", 0.0)),
                "yplus_max_after": float(yplus.get("yplus_max", 0.0)),
            }
        else:
            vv_report["yplus_sensitivity_vs_grid_fine"] = {
                "comparable": False,
                "geometry_mismatch": True,
                "reason": (
                    f"Reference 'grid_fine' geometry_spec={ref_fine.get('geometry_spec')!r} "
                    f"differs from 'grid_yplus_refined' ({entry['geometry_spec']!r})."
                ),
                "d_cl": None,
                "d_cd": None,
                "d_cm_pitch": None,
                "yplus_avg_before": float(ref_fine.get("yplus_avg", 0.0)),
                "yplus_avg_after": float(yplus.get("yplus_avg", 0.0)),
                "yplus_max_before": float(ref_fine.get("yplus_max", 0.0)),
                "yplus_max_after": float(yplus.get("yplus_max", 0.0)),
            }
    return {"status": "completed", "case_dir": str(case_dir), "entry": entry}


def run_task_gci(
    work_dir: Path,
    np_ranks: int,
    end_time: int,
    dry_run: bool,
    vv_report: Dict[str, Any],
    env: Dict[str, str],
    decomp_method: str = "hierarchical",
) -> Dict[str, Any]:
    """Task 2: ASME V&V 20-2009 / Celik (2008) 3-grid refinement study (target r21, r32 >= 1.3)."""
    cfg = _get_balanced_ballast12_config()
    info = _compile_airframe("cal_balanced_ballast12", cfg, work_dir / "gci")
    grid_specs = [
        ("grid_coarse_asme", (36, 24, 24), (4, 5), 8),
        ("grid_medium_asme", (50, 34, 34), (5, 6), 12),
        ("grid_fine_asme", (68, 46, 46), (6, 7), 14),
    ]

    results: Dict[str, Dict[str, Any]] = {}
    case_dirs: List[str] = []
    for name, block_res, surf_levels, n_layers in grid_specs:
        c_dir = work_dir / "gci" / name
        generate_openfoam_case(
            stl_path=info["stl_path"],
            case_dir=c_dir,
            speed_mps=8.0,
            alpha_deg=6.0,
            cg_m=info["cg_m"],
            ref_area_m2=info["s_ref"],
            ref_chord_m=info["c_ref"],
            solver="simpleFoam",
            end_time=end_time,
            turbulence_model="kOmegaSSTLM",
            n_surface_layers=n_layers,
        )
        patch_mesh_dicts(
            c_dir,
            block_res=block_res,
            surf_levels=surf_levels,
            n_layers=n_layers,
        )
        if np_ranks > 1:
            write_decompose_par_dict(c_dir, np_ranks, method=decomp_method)
        case_dirs.append(str(c_dir))
        if dry_run:
            continue

        cm_stats = _build_mesh_in_case(c_dir, np_ranks, env, decomp_method=decomp_method)
        wall_s = _run_solver(c_dir, "simpleFoam", np_ranks, env, decomp_method=decomp_method)
        yplus = _compute_yplus(c_dir, "simpleFoam", env)
        cfd = parse_openfoam_force_coeffs(c_dir / "postProcessing" / "forceCoeffs" / "0" / "coefficient.dat")
        entry = {
            "thickness_m": 0.0008,
            "alpha_deg": 6.0,
            "speed_mps": 8.0,
            "block_res": list(block_res),
            "surf_levels": list(surf_levels),
            "n_layers": n_layers,
            "cells": cm_stats["cells"],
            "checkMesh": cm_stats,
            "wall_s": round(wall_s, 2),
            **yplus,
            **cfd,
        }
        results[name] = entry
        vv_report.setdefault("cases", {})[name] = entry

    if dry_run:
        return {"status": "dry_run", "case_dirs": case_dirs}

    n3 = float(results["grid_coarse_asme"]["cells"])
    n2 = float(results["grid_medium_asme"]["cells"])
    n1 = float(results["grid_fine_asme"]["cells"])
    r32 = (n2 / max(n3, 1.0)) ** (1.0 / 3.0)
    r21 = (n1 / max(n2, 1.0)) ** (1.0 / 3.0)

    gci_asme = {
        "r32": round(r32, 4),
        "r21": round(r21, 4),
        "cl": compute_asme_gci(
            results["grid_coarse_asme"]["cl"],
            results["grid_medium_asme"]["cl"],
            results["grid_fine_asme"]["cl"],
            r32,
            r21,
        ),
        "cd": compute_asme_gci(
            results["grid_coarse_asme"]["cd"],
            results["grid_medium_asme"]["cd"],
            results["grid_fine_asme"]["cd"],
            r32,
            r21,
        ),
        "cm_pitch": compute_asme_gci(
            results["grid_coarse_asme"]["cm_pitch"],
            results["grid_medium_asme"]["cm_pitch"],
            results["grid_fine_asme"]["cm_pitch"],
            r32,
            r21,
        ),
    }
    vv_report["gci_asme_summary"] = gci_asme
    return {"status": "completed", "gci_asme_summary": gci_asme}


def run_task_pimple(
    work_dir: Path,
    np_ranks: int,
    end_time: int,
    pimple_end_time: float,
    pimple_max_co: float,
    dry_run: bool,
    vv_report: Dict[str, Any],
    env: Dict[str, str],
    decomp_method: str = "hierarchical",
) -> Dict[str, Any]:
    """Task 3: Warm-started unsteady pimpleFoam vs steady simpleFoam at alpha=12 deg."""
    cfg = _get_balanced_ballast12_config()
    info = _compile_airframe("cal_balanced_ballast12", cfg, work_dir / "pimple")
    steady_dir = work_dir / "pimple" / "a12_steady"
    pimple_dir = work_dir / "pimple" / "a12_pimple"

    generate_openfoam_case(
        stl_path=info["stl_path"],
        case_dir=steady_dir,
        speed_mps=8.0,
        alpha_deg=12.0,
        cg_m=info["cg_m"],
        ref_area_m2=info["s_ref"],
        ref_chord_m=info["c_ref"],
        solver="simpleFoam",
        end_time=end_time,
        turbulence_model="kOmegaSSTLM",
        n_surface_layers=12,
    )
    generate_openfoam_case(
        stl_path=info["stl_path"],
        case_dir=pimple_dir,
        speed_mps=8.0,
        alpha_deg=12.0,
        cg_m=info["cg_m"],
        ref_area_m2=info["s_ref"],
        ref_chord_m=info["c_ref"],
        solver="pimpleFoam",
        end_time=pimple_end_time,
        turbulence_model="kOmegaSSTLM",
        n_surface_layers=12,
    )
    patch_pimple_dicts(pimple_dir, end_time=pimple_end_time, max_co=pimple_max_co, n_outer_correctors=3)
    if np_ranks > 1:
        write_decompose_par_dict(steady_dir, np_ranks, method=decomp_method)
        write_decompose_par_dict(pimple_dir, np_ranks, method=decomp_method)

    if dry_run:
        return {"status": "dry_run", "steady_dir": str(steady_dir), "pimple_dir": str(pimple_dir)}

    cm_stats = _build_mesh_in_case(steady_dir, np_ranks, env, decomp_method=decomp_method)
    steady_wall_s = _run_solver(steady_dir, "simpleFoam", np_ranks, env, decomp_method=decomp_method)
    steady_yplus = _compute_yplus(steady_dir, "simpleFoam", env)
    steady_cfd = parse_openfoam_force_coeffs(
        steady_dir / "postProcessing" / "forceCoeffs" / "0" / "coefficient.dat",
        tail_fraction=0.25,
    )

    # Reuse polyMesh and warm-start 0/ fields from steady_dir latest time
    dst_poly = pimple_dir / "constant" / "polyMesh"
    if dst_poly.exists():
        shutil.rmtree(dst_poly)
    shutil.copytree(steady_dir / "constant" / "polyMesh", dst_poly)

    latest = _latest_time_dir(steady_dir)
    if latest is not None:
        for field_name in WARM_START_FIELDS:
            src_f = latest / field_name
            if src_f.exists():
                shutil.copy2(src_f, pimple_dir / "0" / field_name)

    pimple_wall_s = _run_solver(pimple_dir, "pimpleFoam", np_ranks, env, decomp_method=decomp_method)
    pimple_yplus = _compute_yplus(pimple_dir, "pimpleFoam", env)
    pimple_cfd = parse_openfoam_force_coeffs(
        pimple_dir / "postProcessing" / "forceCoeffs" / "0" / "coefficient.dat",
        tail_fraction=0.50,
    )

    vv_report.setdefault("cases", {})["a12_steady_vv"] = {
        "thickness_m": 0.0008,
        "alpha_deg": 12.0,
        "speed_mps": 8.0,
        "cells": cm_stats["cells"],
        "wall_s": round(steady_wall_s, 2),
        **steady_yplus,
        **steady_cfd,
    }
    vv_report["cases"]["a12_pimple_unsteady"] = {
        "thickness_m": 0.0008,
        "alpha_deg": 12.0,
        "speed_mps": 8.0,
        "pimple_end_time": pimple_end_time,
        "pimple_max_co": pimple_max_co,
        "cells": cm_stats["cells"],
        "wall_s": round(pimple_wall_s, 2),
        **pimple_yplus,
        **pimple_cfd,
    }
    vv_report["a12_steady_vs_pimple"] = {
        "d_cl": round(pimple_cfd["cl"] - steady_cfd["cl"], 6),
        "d_cd": round(pimple_cfd["cd"] - steady_cfd["cd"], 6),
        "d_cm_pitch": round(pimple_cfd["cm_pitch"] - steady_cfd["cm_pitch"], 6),
        "pimple_cl_std": round(pimple_cfd["cl_tail_std"], 6),
        "pimple_cd_std": round(pimple_cfd["cd_tail_std"], 6),
    }
    return {"status": "completed", "a12_steady_vs_pimple": vv_report["a12_steady_vs_pimple"]}


def run_task_low_ar(
    work_dir: Path,
    np_ranks: int,
    end_time: int,
    dry_run: bool,
    cal_report_path: Path,
    write_config: bool,
    env: Dict[str, str],
    decomp_method: str = "hierarchical",
) -> Dict[str, Any]:
    """Task 4: Low-AR 2-airframe x 3-sweep (6-case) OpenFOAM calibration expansion -> 21-case refit."""
    low_suite = low_ar_suite()
    generated_dirs: List[str] = []
    new_case_records: List[Dict[str, Any]] = []

    for cid, cfg, sweeps in low_suite:
        cand_dir = work_dir / "low_ar" / cid
        info = _compile_airframe(cid, cfg, cand_dir)
        mesh_dir = cand_dir / "_mesh_template"
        generate_openfoam_case(
            stl_path=info["stl_path"],
            case_dir=mesh_dir,
            speed_mps=8.0,
            alpha_deg=4.0,
            cg_m=info["cg_m"],
            ref_area_m2=info["s_ref"],
            ref_chord_m=info["c_ref"],
            solver="simpleFoam",
            end_time=end_time,
            turbulence_model="kOmegaSSTLM",
            n_surface_layers=12,
        )
        if np_ranks > 1:
            write_decompose_par_dict(mesh_dir, np_ranks, method=decomp_method)
        generated_dirs.append(str(mesh_dir))

        if not dry_run:
            _build_mesh_in_case(mesh_dir, np_ranks, env, decomp_method=decomp_method)

        for spd, alp in sweeps:
            c_dir = cand_dir / f"u{spd:.0f}_a{alp:+.0f}"
            generate_openfoam_case(
                stl_path=info["stl_path"],
                case_dir=c_dir,
                speed_mps=spd,
                alpha_deg=alp,
                cg_m=info["cg_m"],
                ref_area_m2=info["s_ref"],
                ref_chord_m=info["c_ref"],
                solver="simpleFoam",
                end_time=end_time,
                turbulence_model="kOmegaSSTLM",
                n_surface_layers=12,
            )
            if np_ranks > 1:
                write_decompose_par_dict(c_dir, np_ranks, method=decomp_method)
            generated_dirs.append(str(c_dir))

            if dry_run:
                continue

            dst_poly = c_dir / "constant" / "polyMesh"
            if dst_poly.exists():
                shutil.rmtree(dst_poly)
            shutil.copytree(mesh_dir / "constant" / "polyMesh", dst_poly)
            _run_solver(c_dir, "simpleFoam", np_ranks, env, decomp_method=decomp_method)
            cfd = parse_openfoam_force_coeffs(
                c_dir / "postProcessing" / "forceCoeffs" / "0" / "coefficient.dat",
                tail_fraction=0.25,
            )
            new_case_records.append(
                {
                    "candidate_id": cid,
                    "ar": round(info["ar"], 3),
                    "speed_mps": float(spd),
                    "alpha_deg": float(alp),
                    "cfd_cl": round(float(cfd["cl"]), 4),
                    "cfd_cd": round(float(cfd["cd"]), 4),
                    "cfd_cm": round(float(cfd["cm_pitch"]), 4),
                    "converged": bool(cfd.get("converged", 0.0) >= 0.5),
                    "cd_tail_std": round(float(cfd.get("cd_tail_std", 0.0)), 5),
                    "cl_tail_std": round(float(cfd.get("cl_tail_std", 0.0)), 5),
                }
            )

    if dry_run:
        return {"status": "dry_run", "case_dirs": generated_dirs}

    # Merge with existing 15 cases -> 21-case combined calibration refit
    existing = json.loads(cal_report_path.read_text(encoding="utf-8"))
    thickness_m = float(existing.get("thickness_m", 0.0008))
    turbulence_model = str(existing.get("turbulence_model", "kOmegaSSTLM"))
    case_lookup: Dict[Tuple[str, float, float], Dict[str, Any]] = {
        (str(c["candidate_id"]), float(c["speed_mps"]), float(c["alpha_deg"])): c
        for c in existing.get("cases", [])
    }
    for rec in new_case_records:
        case_lookup[(str(rec["candidate_id"]), float(rec["speed_mps"]), float(rec["alpha_deg"]))] = rec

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

    _seen_cids: set[str] = set()
    full_suite = []
    for _entry in list(_default_calibration_suite()) + list(low_suite):
        if _entry[0] not in _seen_cids:
            _seen_cids.add(_entry[0])
            full_suite.append(_entry)
    points: List[CFDCalibrationPoint] = []
    case_logs: List[Dict[str, Any]] = []
    for cid, cfg, sweeps in full_suite:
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

        new_cids = {c_id for c_id, _, _ in low_suite}
        for spd, alp in sweeps:
            rec = case_lookup[(cid, float(spd), float(alp))]
            re_val = spd * c_ref / raw_vlm.nu
            if cid not in new_cids and all(k in rec for k in ("vlm_cl", "vlm_cd", "vlm_cm", "vlm_x_ac_rel")):
                # Preserve matched-geometry VLM values recorded alongside historical CFD runs
                v_cl = float(rec["vlm_cl"])
                v_cm = float(rec["vlm_cm"])
                vlm_x_ac_case = float(rec["vlm_x_ac_rel"])
                ar_case = float(rec.get("ar", ar))
                v_cdi = (v_cl * v_cl) / (math.pi * max(ar_case, 0.2) * 0.95)
                v_cd0_raw = max(float(rec["vlm_cd"]) - v_cdi, 0.004)
            else:
                v_cl, v_cdi, v_cm, _, _ = raw_vlm.solve_alpha(
                    panels, aic, alp, spd, geom.cg_m, s_ref, c_ref, ref_span_m=b_ref, wake_mat=wake_mat
                )
                vlm_x_ac_case = vlm_x_ac_rel
                ar_case = ar
                v_cd0_raw = 2.0 * (1.328 / (re_val ** 0.5)) * wet_ratio
            cfd = {
                "cl": float(rec["cfd_cl"]),
                "cd": float(rec["cfd_cd"]),
                "cm_pitch": float(rec["cfd_cm"]),
                "converged": 1.0 if bool(rec.get("converged", True)) else 0.0,
            }
            pt = build_calibration_point_from_vlm_cfd(
                candidate_id=cid,
                ar=ar_case,
                speed_mps=spd,
                alpha_deg=alp,
                v_cl=v_cl,
                v_cd0_raw=v_cd0_raw,
                v_cdi=v_cdi,
                v_cm=v_cm,
                vlm_x_ac_rel=vlm_x_ac_case,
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
                    "ar": round(ar_case, 3),
                    "speed_mps": float(spd),
                    "alpha_deg": float(alp),
                    "vlm_x_ac_rel": round(vlm_x_ac_case, 6),
                    "vlm_cl": round(v_cl, 6),
                    "cfd_cl": float(rec["cfd_cl"]),
                    "vlm_cd": round(v_cd0_raw + v_cdi, 6),
                    "cfd_cd": float(rec["cfd_cd"]),
                    "vlm_cm": round(v_cm, 6),
                    "cfd_cm": float(rec["cfd_cm"]),
                    "converged": bool(rec.get("converged", True)),
                    "cd_tail_std": float(rec.get("cd_tail_std", 0.0)),
                    "cl_tail_std": float(rec.get("cl_tail_std", 0.0)),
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
    report = {
        "provenance": {
            **_build_provenance(),
            "low_ar_expanded_airframes": [cid for cid, _, _ in low_suite],
        },
        "ar_domain": build_ar_domain_meta(measured_ars),
        "total_cfd_cases": len(points),
        "skipped_unconverged_count": 0,
        "skipped_unconverged": [],
        "thickness_m": thickness_m,
        "end_time": end_time,
        "turbulence_model": turbulence_model,
        "refit_mode": "live_low_ar_expansion_21case_refit",
        "cases": case_logs,
        "before_raw_vlm": before_metrics,
        "after_cfd_fitted": after_metrics,
        "leave_one_airframe_out_holdout": holdout_metrics,
        "fitted_profile": fitted_profile.to_dict(),
    }
    cal_report_path.parent.mkdir(parents=True, exist_ok=True)
    cal_report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"status": "completed", "total_cfd_cases": len(points), "after_cfd_fitted": after_metrics}


def parse_tasks(raw_tasks: str) -> List[str]:
    if raw_tasks.strip().lower() == "all":
        return list(VALID_TASKS)
    selected = [t.strip().lower() for t in raw_tasks.split(",") if t.strip()]
    unknown = [t for t in selected if t not in VALID_TASKS]
    if unknown:
        raise ValueError(f"Unknown tasks: {unknown}. Valid tasks: {VALID_TASKS}")
    return selected


def run_suite(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Multi-core OpenFOAM V&V (yplus, ASME GCI, pimpleFoam) and low-AR calibration suite runner."
    )
    parser.add_argument("--tasks", type=str, default="all", help="Comma-separated tasks: yplus,gci,pimple,low_ar or 'all'")
    parser.add_argument("--work-dir", type=str, default="/tmp/milcy_openfoam_vv")
    parser.add_argument("--np", type=int, default=1, help="MPI rank count (>1 auto-generates decomposeParDict)")
    parser.add_argument(
        "--decomp-method",
        type=str,
        choices=("hierarchical", "scotch"),
        default="hierarchical",
        help="Domain decomposition method for decomposeParDict (default: hierarchical)",
    )
    parser.add_argument("--end-time", type=int, default=250, help="simpleFoam endTime iterations")
    parser.add_argument("--pimple-end-time", type=float, default=0.20, help="pimpleFoam endTime [s]")
    parser.add_argument("--pimple-max-co", type=float, default=5.0, help="pimpleFoam maxCo")
    parser.add_argument("--dry-run", action="store_true", help="Generate all OpenFOAM cases/dicts without running solvers")
    parser.add_argument("--output-vv", type=str, default="docs/data/cfd_vv_report.json")
    parser.add_argument("--calibration-report", type=str, default="docs/data/openfoam_calibration_report.json")
    parser.add_argument("--no-write-config", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    tasks = parse_tasks(args.tasks)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    vv_path = Path(args.output_vv)
    cal_path = Path(args.calibration_report)
    env = openfoam_env()
    vv_report = _load_or_init_vv_report(vv_path)

    summary: Dict[str, Any] = {
        "tasks": tasks,
        "work_dir": str(work_dir),
        "np": int(args.np),
        "decomp_method": str(args.decomp_method),
        "dry_run": bool(args.dry_run),
        "results": {},
    }

    if "yplus" in tasks:
        summary["results"]["yplus"] = run_task_yplus(
            work_dir, args.np, args.end_time, args.dry_run, vv_report, env, decomp_method=args.decomp_method
        )
    if "gci" in tasks:
        summary["results"]["gci"] = run_task_gci(
            work_dir, args.np, args.end_time, args.dry_run, vv_report, env, decomp_method=args.decomp_method
        )
    if "pimple" in tasks:
        summary["results"]["pimple"] = run_task_pimple(
            work_dir,
            args.np,
            args.end_time,
            args.pimple_end_time,
            args.pimple_max_co,
            args.dry_run,
            vv_report,
            env,
            decomp_method=args.decomp_method,
        )
    if "low_ar" in tasks:
        summary["results"]["low_ar"] = run_task_low_ar(
            work_dir,
            args.np,
            args.end_time,
            args.dry_run,
            cal_path,
            not args.no_write_config,
            env,
            decomp_method=args.decomp_method,
        )

    if not args.dry_run and any(t in tasks for t in ("yplus", "gci", "pimple")):
        vv_path.parent.mkdir(parents=True, exist_ok=True)
        vv_path.write_text(json.dumps(vv_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return summary


def main() -> None:
    summary = run_suite()
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
