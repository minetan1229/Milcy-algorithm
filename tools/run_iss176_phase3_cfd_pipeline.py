"""Issue #176 / #87 Phase 3 OpenFOAM CFD pipeline: STL thickness sensitivity + 15 uncut 80gsm cases + checkMesh/y+ audit.

Generates runnable OpenFOAM cases (ESI or Foundation v12) with strict_checkmesh=True,
yPlus functionObject, and wall-model presets ('all_yplus_sst' or 'low_re_lm'), then audits
completed logs to gate recalibration of config/cfd_calibration.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


_REPO_ROOT_GUARD = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT_GUARD) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT_GUARD))

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.cfd.calibration import load_calibration_profile
from milcy.cfd.openfoam_case import (
    estimate_surface_cell_size_m,
    generate_openfoam_case,
    parse_openfoam_checkmesh_log,
    parse_openfoam_force_coeffs,
    parse_openfoam_yplus,
)
from milcy.cfd.stl_export import export_candidate_to_stl, physical_paper_thickness_m
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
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
    """Choose (surface_refinement_level, block_mesh_scale) so dx_surf <= 0.45 * thickness_m."""
    lvl = max(int(base_level), 7)
    base_dx = estimate_surface_cell_size_m(ref_chord_m, 1.0, 1.0, lvl)["dx_surf_m"]
    target_dx = 0.45 * float(thickness_m)
    if base_dx <= target_dx:
        return lvl, 1.0
    lvl = 8
    dx8 = estimate_surface_cell_size_m(ref_chord_m, 1.0, 1.0, lvl)["dx_surf_m"]
    if dx8 <= target_dx:
        return lvl, 1.0
    scale = max(1.0, (dx8 / target_dx) * 1.05)
    return lvl, round(float(scale), 2)


def generate_phase3_suite(
    output_dir: Path,
    *,
    wall_model: str = "all_yplus_sst",
    openfoam_flavor: str = "esi",
    thickness_m: float = 0.0002,
    include_thickness_sensitivity: bool = True,
    end_time: float = 500.0,
    use_csg_union: bool = False,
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
            generate_openfoam_case(
                stl_path=stl_path,
                case_dir=case_dir,
                speed_mps=8.0,
                alpha_deg=8.0,
                cg_m=geom.cg_m,
                ref_area_m2=geom.planform_area_m2,
                ref_chord_m=geom.chord_m,
                turbulence_model=preset["turbulence_model"],
                surface_refinement_level=_resolve_mesh_sizing_for_thickness(geom.chord_m, t_val, preset["surface_refinement_level"])[0],
                block_mesh_scale=_resolve_mesh_sizing_for_thickness(geom.chord_m, t_val, preset["surface_refinement_level"])[1],
                end_time=end_time,
                openfoam_flavor=openfoam_flavor,
                target_yplus=preset["target_yplus"],
                enable_yplus_function_object=True,
                strict_checkmesh=True,
                expected_stl_thickness_m=t_val,
            )
            manifest_cases.append(
                {
                    "suite": "thickness_sensitivity",
                    "case_name": case_name,
                    "design": "ref_balanced_glider",
                    "thickness_m": float(t_val),
                    "alpha_deg": 8.0,
                    "speed_mps": 8.0,
                    "case_dir": str(case_dir),
                    "stl_path": str(stl_path),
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
        for alpha_deg, speed_mps in PHASE3_FLIGHT_POINTS:
            case_name = f"cal15_{name}_a{int(alpha_deg)}_u{int(speed_mps)}"
            case_dir = out_root / "cases" / case_name
            generate_openfoam_case(
                stl_path=stl_path,
                case_dir=case_dir,
                speed_mps=speed_mps,
                alpha_deg=alpha_deg,
                cg_m=geom.cg_m,
                ref_area_m2=geom.planform_area_m2,
                ref_chord_m=geom.chord_m,
                turbulence_model=preset["turbulence_model"],
                surface_refinement_level=_resolve_mesh_sizing_for_thickness(geom.chord_m, thickness_m, preset["surface_refinement_level"])[0],
                block_mesh_scale=_resolve_mesh_sizing_for_thickness(geom.chord_m, thickness_m, preset["surface_refinement_level"])[1],
                end_time=end_time,
                openfoam_flavor=openfoam_flavor,
                target_yplus=preset["target_yplus"],
                enable_yplus_function_object=True,
                strict_checkmesh=True,
                expected_stl_thickness_m=thickness_m,
            )
            manifest_cases.append(
                {
                    "suite": "calibration_15",
                    "case_name": case_name,
                    "design": name,
                    "thickness_m": float(thickness_m),
                    "alpha_deg": float(alpha_deg),
                    "speed_mps": float(speed_mps),
                    "case_dir": str(case_dir),
                    "stl_path": str(stl_path),
                }
            )

    manifest = {
        "wall_model": wall_model,
        "preset": preset,
        "openfoam_flavor": openfoam_flavor,
        "thickness_m": float(thickness_m),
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
        mesh_info = parse_openfoam_checkmesh_log(cm_log) if cm_log.is_file() else {"mesh_ok": False, "missing": True}
        yp_files = sorted(cdir.glob("postProcessing/yPlus/*/yPlus.dat"))
        yplus_info = parse_openfoam_yplus(yp_files[-1]) if yp_files else {"yplus_max": None, "missing": True}
        fc_files = sorted(cdir.glob("postProcessing/forceCoeffs/*/coefficient.dat")) + sorted(cdir.glob("postProcessing/forceCoeffs/*/forceCoeffs.dat"))
        forces_info = parse_openfoam_force_coeffs(fc_files[-1]) if fc_files else None

        mesh_ok = bool(mesh_info.get("mesh_ok", False))
        yplus_max = yplus_info.get("yplus_max") if isinstance(yplus_info, dict) else None
        yplus_ok = (yplus_max is not None) and (float(yplus_max) <= yplus_gate)
        force_ok = isinstance(forces_info, dict) and all(k in forces_info for k in ("cl", "cd", "cm"))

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
                "force_ok": force_ok,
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
    p_gen.add_argument("--no-thickness-sensitivity", action="store_true")

    p_aud = sub.add_parser("audit", help="Audit completed checkMesh, yPlus, and forceCoeffs logs")
    p_aud.add_argument("--manifest", type=Path, required=True)

    p_sens = sub.add_parser("check-sensitivity", help="Evaluate x_ac_shift_c sensitivity on ref_balanced_glider")
    p_sens.add_argument("--delta", type=float, default=0.01)

    args = parser.parse_args(argv)
    if args.cmd == "generate":
        m = generate_phase3_suite(
            args.output_dir,
            wall_model=args.wall_model,
            openfoam_flavor=args.openfoam_flavor,
            thickness_m=args.thickness_m,
            include_thickness_sensitivity=not args.no_thickness_sensitivity,
            end_time=args.end_time,
        )
        print(json.dumps({"n_cases": m["n_cases"], "manifest": str(args.output_dir / "phase3_manifest.json")}, indent=2))
        return 0
    if args.cmd == "audit":
        rep = audit_phase3_results(args.manifest)
        print(json.dumps(rep, indent=2))
        return 0 if rep["ready_for_recalibration"] else 2
    if args.cmd == "check-sensitivity":
        print(json.dumps(evaluate_x_ac_sensitivity(delta_x_ac=args.delta), indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
