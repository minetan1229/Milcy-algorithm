"""Issue #176 / #87 Phase 3 OpenFOAM CFD pipeline: STL thickness sensitivity + 15 uncut 80gsm cases + checkMesh/y+ audit.

Generates runnable OpenFOAM cases (ESI or Foundation v12) with strict_checkmesh=True,
yPlus functionObject, and wall-model presets ('all_yplus_sst' or 'low_re_lm'), then audits
completed logs to gate recalibration of config/cfd_calibration.json.
"""

from __future__ import annotations

import argparse
import json
import hashlib
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


_REPO_ROOT_GUARD = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT_GUARD) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT_GUARD))

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.vlm import VLMSolver, extract_vlm_panels_from_faces
from milcy.cfd.calibration import (
    DEFAULT_CALIBRATION_PATH,
    CFDCalibrationPoint,
    CFDCalibrationProfile,
    evaluate_calibration_holdout,
    fit_parsimonious_cfd_calibration,
    load_calibration_profile,
    save_calibration_profile,
)
from milcy.cfd.openfoam_case import (
    estimate_surface_cell_size_m,
    generate_openfoam_case,
    parse_openfoam_checkmesh_log,
    parse_openfoam_force_coeffs,
    parse_openfoam_yplus,
)
from milcy.cfd.stl_export import export_candidate_to_stl, physical_paper_thickness_m
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from milcy.origami.compiler import folded_nose_thickness_m
from tools.calibrate_from_openfoam import (
    _build_provenance,
    build_ar_domain_meta,
    build_calibration_point_from_vlm_cfd,
    compute_raw_vlm_x_ac_rel,
)
from tools.run_paper_benchmarks import reference_hand_designs

# 3 canonical pure-A4 80gsm 0g-ballast uncut geometries x 5 (alpha_deg, speed_mps) = 15 cases
PHASE3_FLIGHT_POINTS: Tuple[Tuple[float, float], ...] = (
    (4.0, 6.0),
    (8.0, 8.0),
    (12.0, 8.0),
    (4.0, 10.0),
    (14.0, 10.0),
)

WALL_MODEL_PRESETS: Dict[str, Dict[str, Any]] = {
    "all_yplus_sst": {
        "turbulence_model": "kOmegaSST",
        "target_yplus": None,
        "surface_refinement_level": 6,
        "yplus_max_gate": 60.0,
    },
    "low_re_lm": {
        "turbulence_model": "kOmegaSSTLM",
        "target_yplus": 1.0,
        "surface_refinement_level": 7,
        "yplus_max_gate": 1.5,
    },
}



def _resolve_mesh_sizing_for_thickness(ref_chord_m: float, thickness_m: float, base_level: int) -> Tuple[int, float]:
    """Choose (surface_refinement_level, block_mesh_scale) so dx_surf <= 0.45 * thickness_m without bloating blockMesh."""
    target_dx = 0.45 * float(thickness_m)
    min_lvl = max(int(base_level), 7)
    dx_lvl = 0.0
    for lvl in range(min_lvl, 12):
        dx_lvl = estimate_surface_cell_size_m(ref_chord_m, 1.0, 1.0, lvl)["dx_surf_m"]
        if dx_lvl <= target_dx:
            return lvl, 1.0
    scale = max(1.0, (dx_lvl / target_dx) * 1.05)
    return 11, round(float(scale), 2)


def generate_phase3_suite(
    output_dir: Path,
    *,
    wall_model: str = "all_yplus_sst",
    openfoam_flavor: str = "esi",
    thickness_m: float = 0.0002,
    include_thickness_sensitivity: bool = True,
    end_time: float = 500.0,
    use_csg_union: bool = True,
    surface_refinement_level: Optional[int] = 7,
    n_cells_between_levels: int = 2,
    mpi_ranks: int = 1,
    enforce_thickness_guard: bool = False,
) -> Dict[str, Any]:
    """Generate Phase 3 STL thickness sensitivity and 15 uncut 80gsm OpenFOAM cases."""
    if wall_model not in WALL_MODEL_PRESETS:
        raise ValueError(f"Unsupported wall_model={wall_model!r}; expected one of {sorted(WALL_MODEL_PRESETS)}")
    preset = WALL_MODEL_PRESETS[wall_model]
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    stl_dir = out_root / "stl"
    stl_dir.mkdir(parents=True, exist_ok=True)

    adapter = OrigamiAdapter(strict_v2=True, allow_4valent_gusset=True)
    refs = reference_hand_designs()
    manifest_cases: List[Dict[str, Any]] = []

    # Suite A: STL thickness sensitivity (0.8mm legacy vs thin target vs physical 80gsm)
    if include_thickness_sensitivity:
        bal_cand = adapter.compile_candidate(refs["ref_balanced_glider"], candidate_id="ref_balanced_glider")
        ok, reasons = validate_tier0(bal_cand, strict_v2=True, allow_4valent_gusset=True)
        if not ok:
            raise RuntimeError(f"ref_balanced_glider failed strict_v2 Tier-0: {reasons}")
        phys_t = physical_paper_thickness_m(80.0)
        sens_thicknesses = [
            ("t0p80mm", 0.0008),
            ("t0p20mm", 0.0002),
            ("t_phys80gsm", phys_t),
        ]
        for tag, t_val in sens_thicknesses:
            case_name = f"sens_balanced_{tag}_a8_u8"
            stl_path, _ = export_candidate_to_stl(
                bal_cand,
                stl_dir / case_name,
                thickness_m=t_val,
                csg_union=use_csg_union,
            )
            case_dir = out_root / "cases" / case_name
            geom = bal_cand.geometry
            if surface_refinement_level is None:
                surf_lvl, bm_scale = _resolve_mesh_sizing_for_thickness(geom.chord_m, t_val, preset["surface_refinement_level"])
            else:
                surf_lvl, bm_scale = int(surface_refinement_level), 1.0
            fp_a = _case_config_fingerprint(
                design="ref_balanced_glider",
                thickness_m=t_val,
                alpha_deg=8.0,
                speed_mps=8.0,
                surface_refinement_level=surf_lvl,
                block_mesh_scale=bm_scale,
                openfoam_flavor=openfoam_flavor,
                turbulence_model=preset["turbulence_model"],
                target_yplus=preset["target_yplus"],
                n_cells_between_levels=n_cells_between_levels,
                mpi_ranks=mpi_ranks,
                end_time=end_time,
                use_csg_union=use_csg_union,
            )
            _invalidate_stale_case_outputs(case_dir, fp_a)
            generate_openfoam_case(
                stl_path=stl_path,
                case_dir=case_dir,
                speed_mps=8.0,
                alpha_deg=8.0,
                cg_m=geom.cg_m,
                ref_area_m2=geom.planform_area_m2,
                ref_chord_m=geom.chord_m,
                turbulence_model=preset["turbulence_model"],
                surface_refinement_level=surf_lvl,
                edge_refinement_level=min(12, surf_lvl + 1),
                block_mesh_scale=bm_scale,
                end_time=end_time,
                openfoam_flavor=openfoam_flavor,
                target_yplus=preset["target_yplus"],
                enable_yplus_function_object=True,
                strict_checkmesh=True,
                expected_stl_thickness_m=(t_val if enforce_thickness_guard else None),
                n_cells_between_levels=n_cells_between_levels,
                mpi_ranks=mpi_ranks,
            )
            manifest_cases.append(
                {
                    "suite": "thickness_sensitivity",
                    "case_name": case_name,
                    "design": "ref_balanced_glider",
                    "thickness_m": float(t_val),
                    "alpha_deg": 8.0,
                    "speed_mps": 8.0,
                    "ref_area_m2": float(geom.planform_area_m2 or geom.wing_area_m2),
                    "ref_chord_m": float(geom.chord_m),
                    "ref_span_m": float(geom.wingspan_m),
                    "surface_refinement_level": int(surf_lvl),
                    "block_mesh_scale": float(bm_scale),
                    "case_dir": case_dir.as_posix(),
                    "stl_path": stl_path.as_posix(),
                    "config_fingerprint": fp_a,
                }
            )

    # Suite B: 15 uncut 4-valent 80gsm 0g-ballast calibration cases
    for name, cfg in refs.items():
        cand = adapter.compile_candidate(cfg, candidate_id=name)
        ok, reasons = validate_tier0(cand, strict_v2=True, allow_4valent_gusset=True)
        if not ok:
            raise RuntimeError(f"{name} failed strict_v2 Tier-0: {reasons}")
        stl_path, _ = export_candidate_to_stl(
            cand,
            stl_dir / f"{name}_t{int(round(thickness_m * 1e6))}um",
            thickness_m=thickness_m,
            csg_union=use_csg_union,
        )
        geom = cand.geometry
        if surface_refinement_level is None:
            surf_lvl, bm_scale = _resolve_mesh_sizing_for_thickness(geom.chord_m, thickness_m, preset["surface_refinement_level"])
        else:
            surf_lvl, bm_scale = int(surface_refinement_level), 1.0
        for alpha_deg, speed_mps in PHASE3_FLIGHT_POINTS:
            case_name = f"cal15_{name}_a{int(alpha_deg)}_u{int(speed_mps)}"
            case_dir = out_root / "cases" / case_name
            fp_val = _case_config_fingerprint(
                design=name,
                thickness_m=thickness_m,
                alpha_deg=alpha_deg,
                speed_mps=speed_mps,
                surface_refinement_level=surf_lvl,
                block_mesh_scale=bm_scale,
                openfoam_flavor=openfoam_flavor,
                turbulence_model=preset["turbulence_model"],
                target_yplus=preset["target_yplus"],
                n_cells_between_levels=n_cells_between_levels,
                mpi_ranks=mpi_ranks,
                end_time=end_time,
                use_csg_union=use_csg_union,
            )
            _invalidate_stale_case_outputs(case_dir, fp_val)
            generate_openfoam_case(
                stl_path=stl_path,
                case_dir=case_dir,
                speed_mps=speed_mps,
                alpha_deg=alpha_deg,
                cg_m=geom.cg_m,
                ref_area_m2=geom.planform_area_m2,
                ref_chord_m=geom.chord_m,
                turbulence_model=preset["turbulence_model"],
                surface_refinement_level=surf_lvl,
                edge_refinement_level=min(12, surf_lvl + 1),
                block_mesh_scale=bm_scale,
                end_time=end_time,
                openfoam_flavor=openfoam_flavor,
                target_yplus=preset["target_yplus"],
                enable_yplus_function_object=True,
                strict_checkmesh=True,
                expected_stl_thickness_m=(thickness_m if enforce_thickness_guard else None),
                n_cells_between_levels=n_cells_between_levels,
                mpi_ranks=mpi_ranks,
            )
            manifest_cases.append(
                {
                    "suite": "calibration_15",
                    "case_name": case_name,
                    "design": name,
                    "thickness_m": float(thickness_m),
                    "alpha_deg": float(alpha_deg),
                    "speed_mps": float(speed_mps),
                    "ref_area_m2": float(geom.planform_area_m2 or geom.wing_area_m2),
                    "ref_chord_m": float(geom.chord_m),
                    "ref_span_m": float(geom.wingspan_m),
                    "surface_refinement_level": int(surf_lvl),
                    "block_mesh_scale": float(bm_scale),
                    "case_dir": case_dir.as_posix(),
                    "stl_path": stl_path.as_posix(),
                    "config_fingerprint": fp_val,
                }
            )

    manifest = {
        "wall_model": wall_model,
        "preset": preset,
        "openfoam_flavor": openfoam_flavor,
        "thickness_m": float(thickness_m),
        "use_csg_union": bool(use_csg_union),
        "surface_refinement_level": None if surface_refinement_level is None else int(surface_refinement_level),
        "n_cells_between_levels": int(n_cells_between_levels),
        "mpi_ranks": int(mpi_ranks),
        "n_cases": len(manifest_cases),
        "n_calibration_cases": sum(1 for c in manifest_cases if c["suite"] == "calibration_15"),
        "cases": manifest_cases,
    }
    (out_root / "phase3_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def audit_phase3_results(manifest_path: Path) -> Dict[str, Any]:
    """Audit checkMesh, yPlus, and forceCoeffs across all cases in phase3_manifest.json."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    yplus_gate = float(manifest["preset"]["yplus_max_gate"])
    records: List[Dict[str, Any]] = []
    passed_mesh = 0
    passed_yplus = 0
    parsed_forces = 0

    for entry in manifest["cases"]:
        cdir = Path(entry["case_dir"])
        cm_log = cdir / "log.checkMesh"
        mesh_info = parse_openfoam_checkmesh_log(cm_log) if cm_log.is_file() else {"valid": False, "mesh_ok": False, "missing": True}
        yp_files = sorted(cdir.glob("postProcessing/yPlus/*/yPlus.dat"))
        yplus_info: Dict[str, Any] = {"max_yplus": None, "missing": True}
        if yp_files:
            try:
                yplus_info = parse_openfoam_yplus(yp_files[-1], target_max_yplus=yplus_gate)
            except ValueError as exc:
                yplus_info = {"max_yplus": None, "error": str(exc)}
        fc_files = sorted(cdir.glob("postProcessing/forceCoeffs/*/coefficient.dat")) + sorted(cdir.glob("postProcessing/forceCoeffs/*/forceCoeffs.dat"))
        forces_info: Optional[Dict[str, float]] = None
        if fc_files:
            try:
                forces_info = parse_openfoam_force_coeffs(
                    fc_files[-1],
                    ref_chord_m=entry.get("ref_chord_m"),
                    ref_span_m=entry.get("ref_span_m"),
                )
            except ValueError:
                forces_info = None

        mesh_ok = bool(mesh_info.get("valid", mesh_info.get("mesh_ok", False)))
        raw_yp_max = yplus_info.get("max_yplus", yplus_info.get("yplus_max")) if isinstance(yplus_info, dict) else None
        yplus_max = float(raw_yp_max) if raw_yp_max is not None else None
        raw_yp_avg = yplus_info.get("avg_yplus", yplus_info.get("yplus_avg")) if isinstance(yplus_info, dict) else None
        yplus_avg = float(raw_yp_avg) if raw_yp_avg is not None else None
        yplus_ok = (yplus_max is not None) and (yplus_max <= yplus_gate)
        converged = isinstance(forces_info, dict) and (float(forces_info.get("converged", 1.0)) >= 0.5)
        force_ok = (
            isinstance(forces_info, dict)
            and ("cl" in forces_info)
            and ("cd" in forces_info)
            and (("cm_pitch" in forces_info) or ("cm" in forces_info))
            and converged
        )

        if mesh_ok:
            passed_mesh += 1
        if yplus_ok:
            passed_yplus += 1
        if force_ok:
            parsed_forces += 1

        records.append(
            {
                "case_name": entry["case_name"],
                "suite": entry["suite"],
                "mesh_ok": mesh_ok,
                "yplus_ok": yplus_ok,
                "yplus_max": yplus_max,
                "yplus_avg": yplus_avg,
                "force_ok": force_ok,
                "converged": converged,
                "forces": forces_info if force_ok else None,
            }
        )

    total = len(records)
    ready_for_recalibration = (total > 0) and (passed_mesh == total) and (passed_yplus == total) and (parsed_forces == total)
    return {
        "total_cases": total,
        "passed_mesh": passed_mesh,
        "passed_yplus": passed_yplus,
        "parsed_forces": parsed_forces,
        "yplus_max_gate": yplus_gate,
        "ready_for_recalibration": ready_for_recalibration,
        "records": records,
    }



def _case_config_fingerprint(
    *,
    design: str,
    thickness_m: float,
    alpha_deg: float,
    speed_mps: float,
    surface_refinement_level: int,
    block_mesh_scale: float,
    openfoam_flavor: str,
    turbulence_model: str,
    target_yplus: Optional[float],
    n_cells_between_levels: int,
    mpi_ranks: int,
    end_time: float,
    use_csg_union: bool,
) -> str:
    payload = {
        "design": str(design),
        "thickness_m": round(float(thickness_m), 9),
        "alpha_deg": float(alpha_deg),
        "speed_mps": float(speed_mps),
        "surface_refinement_level": int(surface_refinement_level),
        "block_mesh_scale": float(block_mesh_scale),
        "openfoam_flavor": str(openfoam_flavor),
        "turbulence_model": str(turbulence_model),
        "target_yplus": None if target_yplus is None else float(target_yplus),
        "n_cells_between_levels": int(n_cells_between_levels),
        "mpi_ranks": int(mpi_ranks),
        "end_time": float(end_time),
        "use_csg_union": bool(use_csg_union),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _invalidate_stale_case_outputs(case_dir: Path, expected_fp: str) -> None:
    fp_file = case_dir / ".milcy_case_fingerprint"
    current_fp = fp_file.read_text(encoding="utf-8").strip() if fp_file.is_file() else None
    if current_fp == expected_fp:
        return
    for dname in ("postProcessing",):
        dp = case_dir / dname
        if dp.exists():
            shutil.rmtree(dp)
    poly_dir = case_dir / "constant" / "polyMesh"
    if poly_dir.exists():
        shutil.rmtree(poly_dir)
    for fname in ("log.checkMesh", "log.Allrun", ".milcy_run_complete"):
        fp = case_dir / fname
        if fp.exists():
            fp.unlink()
    case_dir.mkdir(parents=True, exist_ok=True)
    fp_file.write_text(expected_fp + "\n", encoding="utf-8")


def run_phase3_cases(manifest_path: Path, *, workers: int = 1) -> Dict[str, Any]:
    """Execute generated OpenFOAM Allrun scripts for pending cases in phase3_manifest.json."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    flavor = str(manifest.get("openfoam_flavor", "esi"))
    solver_bin = "foamRun" if flavor == "foundation12" else "simpleFoam"
    required_bins = ("blockMesh", "snappyHexMesh", "checkMesh", solver_bin)
    env = dict(os.environ)
    if not env.get("WM_PROJECT_DIR") and Path("/usr/share/openfoam/etc").is_dir():
        env["WM_PROJECT_DIR"] = "/usr/share/openfoam"
        env["FOAM_ETC"] = "/usr/share/openfoam/etc"
    missing = [b for b in required_bins if shutil.which(b, path=env.get("PATH")) is None]
    if missing:
        raise RuntimeError(
            f"OpenFOAM binaries not found on PATH ({missing}); cannot execute Phase 3 CFD cases."
        )

    turb_model = str(manifest.get("preset", {}).get("turbulence_model", "kOmegaSST"))

    def _is_done(entry: Dict[str, Any]) -> bool:
        cdir = Path(entry["case_dir"])
        expected_fp = entry.get("config_fingerprint")
        if expected_fp is not None:
            fp_file = cdir / ".milcy_case_fingerprint"
            if not fp_file.is_file() or fp_file.read_text(encoding="utf-8").strip() != str(expected_fp):
                return False
        if not (cdir / ".milcy_run_complete").is_file() or not (cdir / "log.checkMesh").is_file():
            return False
        force_files = [
            p for p in (
                list(cdir.glob("postProcessing/forceCoeffs/*/coefficient.dat"))
                + list(cdir.glob("postProcessing/forceCoeffs/*/forceCoeffs.dat"))
            )
            if p.is_file() and p.stat().st_size > 0
        ]
        if not force_files:
            return False
        if turb_model != "laminar":
            yplus_files = [
                p for p in cdir.glob("postProcessing/yPlus/*/yPlus.dat")
                if p.is_file() and p.stat().st_size > 0
            ]
            if not yplus_files:
                return False
        return True

    def _run_one(entry: Dict[str, Any]) -> str:
        cdir = Path(entry["case_dir"])
        if _is_done(entry):
            print(f"[phase3] cached {entry['case_name']}", file=sys.stderr, flush=True)
            return "cached"
        print(f"[phase3] start {entry['case_name']}", file=sys.stderr, flush=True)
        log_path = cdir / "log.Allrun"
        with log_path.open("w", encoding="utf-8") as lf:
            subprocess.run(["bash", "Allrun"], cwd=cdir, env=env, stdout=lf, stderr=subprocess.STDOUT, check=True)
        print(f"[phase3] done {entry['case_name']}", file=sys.stderr, flush=True)
        return "ran"

    cases = list(manifest["cases"])
    statuses: Dict[str, str] = {}
    groups: Dict[Tuple[str, float], List[Dict[str, Any]]] = {}
    for c in cases:
        key = (str(c["design"]), round(float(c["thickness_m"]), 8))
        groups.setdefault(key, []).append(c)

    # First run one mesh-owner per (design, thickness_m) group and share constant/polyMesh with siblings
    owners: List[Dict[str, Any]] = []
    followers: List[Dict[str, Any]] = []
    for key, grp in groups.items():
        ready = next((c for c in grp if (Path(c["case_dir"]) / "constant" / "polyMesh" / ".milcy_mesh_complete").is_file()), None)
        owner = ready if ready is not None else grp[0]
        owners.append(owner)
        followers.extend(c for c in grp if c["case_name"] != owner["case_name"])

    max_w = max(1, int(workers))
    if max_w > 1 and len(owners) > 1:
        with ThreadPoolExecutor(max_workers=min(max_w, len(owners))) as pool:
            owner_st = list(pool.map(_run_one, owners))
    else:
        owner_st = [_run_one(c) for c in owners]
    for c, st in zip(owners, owner_st):
        statuses[c["case_name"]] = st
        key = (str(c["design"]), round(float(c["thickness_m"]), 8))
        src_poly = Path(c["case_dir"]) / "constant" / "polyMesh"
        if (src_poly / ".milcy_mesh_complete").is_file():
            for sib in groups[key]:
                if sib["case_name"] == c["case_name"]:
                    continue
                dst_poly = Path(sib["case_dir"]) / "constant" / "polyMesh"
                if not (dst_poly / ".milcy_mesh_complete").is_file():
                    if dst_poly.exists():
                        shutil.rmtree(dst_poly)
                    shutil.copytree(src_poly, dst_poly)

    if max_w > 1 and len(followers) > 1:
        with ThreadPoolExecutor(max_workers=min(max_w, len(followers))) as pool:
            fol_st = list(pool.map(_run_one, followers))
    else:
        fol_st = [_run_one(c) for c in followers]
    for c, st in zip(followers, fol_st):
        statuses[c["case_name"]] = st

    audit = audit_phase3_results(manifest_path)
    return {"statuses": {c["case_name"]: statuses[c["case_name"]] for c in cases}, "audit": audit}


def calibrate_from_phase3_manifest(
    manifest_path: Path,
    *,
    write_config: bool = False,
    output_report_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Audit Phase 3 OpenFOAM cases and refit CFDCalibrationProfile on calibration_15 truths."""
    audit = audit_phase3_results(manifest_path)
    if not audit["ready_for_recalibration"]:
        raise RuntimeError(
            f"Phase 3 audit failed closed (ready_for_recalibration=False): "
            f"mesh={audit['passed_mesh']}/{audit['total_cases']}, "
            f"yplus={audit['passed_yplus']}/{audit['total_cases']}, "
            f"forces={audit['parsed_forces']}/{audit['total_cases']}."
        )

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    rec_by_name = {r["case_name"]: r for r in audit["records"]}
    adapter = OrigamiAdapter(strict_v2=True, allow_4valent_gusset=True)
    refs = reference_hand_designs()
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

    compiled: Dict[str, Any] = {}
    points: List[CFDCalibrationPoint] = []
    case_logs: List[Dict[str, Any]] = []
    for entry in manifest["cases"]:
        if entry.get("suite") != "calibration_15":
            continue
        design = str(entry["design"])
        if design not in compiled:
            cand = adapter.compile_candidate(refs[design], candidate_id=design)
            geom = cand.geometry
            assert geom is not None
            raw_cache = getattr(cand, "_folded_cache", None)
            folded = raw_cache[1] if (isinstance(raw_cache, tuple) and len(raw_cache) == 2) else raw_cache
            panels = extract_vlm_panels_from_faces(folded.faces, elevon_deg=0.0, n_span=12, n_chord=6)
            aic = raw_vlm._build_aic(panels)
            wake_mat = raw_vlm._build_wake_matrix(panels)
            s_ref = float(geom.planform_area_m2 or geom.wing_area_m2)
            c_ref = float(geom.chord_m)
            b_ref = float(geom.wingspan_m)
            ar = (b_ref * b_ref) / max(s_ref, 1.0e-4)
            x_ac_rel = compute_raw_vlm_x_ac_rel(raw_vlm, panels, aic, wake_mat, 8.0, geom.cg_m, s_ref, c_ref, b_ref)
            vert_wetted = raw_vlm._vertical_wetted_area(folded.faces) if hasattr(raw_vlm, "_vertical_wetted_area") else 0.0
            wet_ratio = min(max((sum(p.area for p in panels) + vert_wetted) / s_ref, 1.0), 4.5)
            compiled[design] = (cand, geom, panels, aic, wake_mat, s_ref, c_ref, b_ref, ar, x_ac_rel, wet_ratio)

        cand, geom, panels, aic, wake_mat, s_ref, c_ref, b_ref, ar, x_ac_rel, wet_ratio = compiled[design]
        speed_mps = float(entry["speed_mps"])
        alpha_deg = float(entry["alpha_deg"])
        rec = rec_by_name[entry["case_name"]]
        forces = dict(rec["forces"])
        if "cm_pitch" not in forces and "cm" in forces:
            forces["cm_pitch"] = float(forces["cm"])
        v_cl, v_cdi, v_cm, _, _ = raw_vlm.solve_alpha(
            panels, aic, alpha_deg, speed_mps, geom.cg_m, s_ref, c_ref, ref_span_m=b_ref, wake_mat=wake_mat
        )
        re_val = speed_mps * c_ref / raw_vlm.nu
        v_cd0_raw = 2.0 * (1.328 / (re_val ** 0.5)) * wet_ratio
        pt = build_calibration_point_from_vlm_cfd(
            candidate_id=design,
            ar=ar,
            speed_mps=speed_mps,
            alpha_deg=alpha_deg,
            v_cl=v_cl,
            v_cd0_raw=v_cd0_raw,
            v_cdi=v_cdi,
            v_cm=v_cm,
            vlm_x_ac_rel=x_ac_rel,
            cfd=forces,
            reynolds=re_val,
            layer_count=int(getattr(geom, "keel_layers", 4) or 4),
            nose_thickness_m=folded_nose_thickness_m(
                paper_gsm=float(refs[design].paper_gsm),
                fold_count=int(refs[design].nose.fold_count),
                min_thickness_m=float(entry["thickness_m"]),
            ),
            ref_chord_m=c_ref,
            require_converged=True,
        )
        if pt is None:
            raise RuntimeError(f"Calibration case {entry['case_name']} failed convergence gate")
        points.append(pt)
        case_logs.append(
            {
                "case_name": entry["case_name"],
                "candidate_id": design,
                "ar": round(ar, 4),
                "speed_mps": speed_mps,
                "alpha_deg": alpha_deg,
                "vlm_cl": round(v_cl, 6),
                "cfd_cl": round(float(forces["cl"]), 6),
                "vlm_cd": round(v_cd0_raw + v_cdi, 6),
                "cfd_cd": round(float(forces["cd"]), 6),
                "vlm_cm": round(v_cm, 6),
                "cfd_cm": round(float(forces["cm_pitch"]), 6),
                "yplus_max": rec["yplus_max"],
                "yplus_avg": rec["yplus_avg"],
                "mesh_ok": rec["mesh_ok"],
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
    if write_config and points:
        save_calibration_profile(fitted_profile, DEFAULT_CALIBRATION_PATH)

    report: Dict[str, Any] = {
        "provenance": _build_provenance(),
        "wall_model": manifest["wall_model"],
        "turbulence_model": manifest["preset"]["turbulence_model"],
        "thickness_m": float(manifest["thickness_m"]),
        "ar_domain": build_ar_domain_meta([float(c["ar"]) for c in case_logs]),
        "total_cfd_cases": len(points),
        "audit": audit,
        "cases": case_logs,
        "before_raw_vlm": before_metrics,
        "after_cfd_fitted": after_metrics,
        "fitted_profile": fitted_profile.to_dict(),
    }
    if output_report_path is not None:
        output_report_path.parent.mkdir(parents=True, exist_ok=True)
        output_report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def evaluate_x_ac_sensitivity(delta_x_ac: float = 0.01) -> Dict[str, Any]:
    """Quantify ref_balanced_glider composite_score sensitivity to +/-delta_x_ac shift."""
    base_cal = load_calibration_profile()
    ad = OrigamiAdapter(strict_v2=True, allow_4valent_gusset=True)
    cand = ad.compile_candidate(reference_hand_designs()["ref_balanced_glider"], candidate_id="sens_x_ac")
    out: Dict[str, float] = {}
    for label, shift in (("minus", -delta_x_ac), ("nominal", 0.0), ("plus", delta_x_ac)):
        cal_dict = base_cal.to_dict() if hasattr(base_cal, "to_dict") else dict(base_cal.__dict__)
        cal_dict["x_ac_shift_c"] = float(base_cal.x_ac_shift_c) + shift
        cal_mod = type(base_cal)(**cal_dict)
        from milcy.aero.vlm import VLMSolver

        bench = DeterministicFlightBenchmark(device="cpu", vlm_solver=VLMSolver(device="cpu", calibration=cal_mod))
        res = bench.evaluate_candidate(cand)
        out[label] = float(res.composite_score)
    nom = max(out["nominal"], 1.0e-9)
    return {
        "delta_x_ac": float(delta_x_ac),
        "scores": out,
        "rel_change_minus": (out["minus"] - out["nominal"]) / nom,
        "rel_change_plus": (out["plus"] - out["nominal"]) / nom,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Issue #176 / #87 Phase 3 OpenFOAM CFD pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate", help="Generate STL thickness sensitivity + 15 uncut 80gsm OpenFOAM cases")
    p_gen.add_argument("--output-dir", type=Path, required=True)
    p_gen.add_argument("--wall-model", choices=sorted(WALL_MODEL_PRESETS), default="all_yplus_sst")
    p_gen.add_argument("--openfoam-flavor", choices=("esi", "foundation12"), default="esi")
    p_gen.add_argument("--thickness-m", type=float, default=0.0002)
    p_gen.add_argument("--end-time", type=float, default=500.0)
    p_gen.add_argument("--surface-refinement-level", type=int, default=7, help="Surface level (<=0 enables auto thickness resolver)")
    p_gen.add_argument("--n-cells-between-levels", type=int, default=2)
    p_gen.add_argument("--mpi-ranks", type=int, default=1)
    p_gen.add_argument("--no-csg-union", action="store_false", dest="csg_union")
    p_gen.set_defaults(csg_union=True)
    p_gen.add_argument("--no-thickness-sensitivity", action="store_true")

    p_aud = sub.add_parser("audit", help="Audit completed checkMesh, yPlus, and forceCoeffs logs")
    p_aud.add_argument("--manifest", type=Path, required=True)

    p_run = sub.add_parser("run", help="Execute OpenFOAM Allrun for generated Phase 3 cases")
    p_run.add_argument("--manifest", type=Path, required=True)
    p_run.add_argument("--workers", type=int, default=1)

    p_cal = sub.add_parser("calibrate", help="Audit and refit CFDCalibrationProfile from Phase 3 OpenFOAM outputs")
    p_cal.add_argument("--manifest", type=Path, required=True)
    p_cal.add_argument("--write-config", action="store_true")
    p_cal.add_argument("--output-report", type=Path, default=None)

    p_sens = sub.add_parser("check-sensitivity", help="Evaluate x_ac_shift_c sensitivity on ref_balanced_glider")
    p_sens.add_argument("--delta", type=float, default=0.01)

    args = parser.parse_args(argv)
    if args.cmd == "generate":
        surf_lvl = None if int(args.surface_refinement_level) <= 0 else int(args.surface_refinement_level)
        m = generate_phase3_suite(
            args.output_dir,
            wall_model=args.wall_model,
            openfoam_flavor=args.openfoam_flavor,
            thickness_m=args.thickness_m,
            include_thickness_sensitivity=not args.no_thickness_sensitivity,
            end_time=args.end_time,
            use_csg_union=bool(args.csg_union),
            surface_refinement_level=surf_lvl,
            n_cells_between_levels=int(args.n_cells_between_levels),
            mpi_ranks=int(args.mpi_ranks),
        )
        print(json.dumps({"n_cases": m["n_cases"], "manifest": str(args.output_dir / "phase3_manifest.json")}, indent=2))
        return 0
    if args.cmd == "audit":
        rep = audit_phase3_results(args.manifest)
        print(json.dumps(rep, indent=2))
        return 0 if rep["ready_for_recalibration"] else 2
    if args.cmd == "run":
        rep = run_phase3_cases(args.manifest, workers=args.workers)
        print(json.dumps(rep, indent=2))
        return 0 if rep["audit"]["ready_for_recalibration"] else 2
    if args.cmd == "calibrate":
        rep = calibrate_from_phase3_manifest(
            args.manifest,
            write_config=bool(args.write_config),
            output_report_path=args.output_report,
        )
        print(json.dumps(rep, indent=2))
        return 0
    if args.cmd == "check-sensitivity":
        print(json.dumps(evaluate_x_ac_sensitivity(delta_x_ac=args.delta), indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
