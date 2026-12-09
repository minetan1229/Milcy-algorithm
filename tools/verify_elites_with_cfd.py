#!/usr/bin/env python3
"""Active CFD spot-audit CLI: export top-k elites to OpenFOAM cases and verify discrepancy."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from typing import Any, Dict, List, Optional

from milcy.aero.aero_model import evaluate_attached_aero_scalar
from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.cfd.openfoam_case import generate_openfoam_case, parse_openfoam_force_coeffs
from milcy.cfd.stl_export import export_candidate_to_stl
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter


def _build_cfg(cfg_d: Dict[str, Any]) -> ParametricOrigamiConfig:
    return ParametricOrigamiConfig.from_dict(cfg_d)


def _find_latest_coeff_file(case_dir: Path) -> Optional[Path]:
    """Find latest time-step coefficient.dat under postProcessing/forceCoeffs/."""
    fc_dir = case_dir / "postProcessing" / "forceCoeffs"
    if not fc_dir.is_dir():
        return None
    best_t = -1.0
    best_path: Optional[Path] = None
    for sub in fc_dir.iterdir():
        if not sub.is_dir():
            continue
        cand_file = sub / "coefficient.dat"
        if not cand_file.is_file():
            continue
        try:
            t_val = float(sub.name)
        except ValueError:
            continue
        if t_val >= best_t:
            best_t = t_val
            best_path = cand_file
    if best_path is not None:
        return best_path
    fallback = fc_dir / "0" / "coefficient.dat"
    return fallback if fallback.is_file() else None


def _predict_vlm_point(polar: Any, alpha_deg: float) -> Dict[str, float]:
    a_rad = math.radians(float(alpha_deg))
    cl_lin = float(polar.cl0) + float(polar.cl_alpha) * a_rad
    cm_lin = float(polar.cm0) + float(polar.cm_alpha) * a_rad
    x_ac_rel = -float(polar.cm_alpha) / max(float(polar.cl_alpha), 1.0e-6)
    cl, cd, cm, _ = evaluate_attached_aero_scalar(
        a_rad,
        cl_lin,
        cm_lin,
        float(polar.cd0),
        float(polar.induced_k),
        float(polar.polhamus_kv),
        x_ac_rel,
        polhamus_cm_coeff=float(getattr(polar, "polhamus_cm_coeff", 0.08)),
        cl_max=float(getattr(polar, "cl_max", 1.15)),
    )
    return {
        "cl": float(cl),
        "cd": float(cd),
        "cm_pitch": float(cm),
        "l_over_d": float(cl) / max(float(cd), 1.0e-6),
    }


def prepare_and_audit_elites(
    summary_json: Path,
    cfd_root: Path,
    top_k: int = 3,
    alphas_deg: List[float] | None = None,
    speeds_mps: List[float] | None = None,
    thickness_m: float = 0.0008,
) -> Dict[str, Any]:
    """Generate STL + OpenFOAM sweep cases for top-k elites and parse completed results with VLM vs CFD diffs."""
    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    elites = summary.get("top_results", [])[:top_k]
    alphas = alphas_deg or [0.0, 4.0, 8.0, 14.0]
    speeds = speeds_mps or [6.0, 10.0]

    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(device="cpu")
    report_items: List[Dict[str, Any]] = []
    all_sq_cl: List[float] = []
    all_sq_cd: List[float] = []
    all_sq_cm: List[float] = []
    all_cm_sign_ok: List[bool] = []
    n_completed = 0
    n_converged = 0

    for rank, entry in enumerate(elites, start=1):
        cid = str(entry["candidate_id"])
        cfg = _build_cfg(entry["config"])
        cand = adapter.compile_candidate(cfg, candidate_id=cid)
        if cand.geometry is None:
            continue
        elite_dir = cfd_root / f"rank{rank}_{cid}"
        stl_path, meta_path = export_candidate_to_stl(cand, elite_dir, thickness_m=thickness_m)

        cases: List[Dict[str, Any]] = []
        elite_sq_cl: List[float] = []
        elite_sq_cd: List[float] = []
        elite_sq_cm: List[float] = []
        elite_sign_ok: List[bool] = []

        for u in speeds:
            polar = bench.build_polar(cand, speed_mps=float(u))
            for a in alphas:
                solver = "pimpleFoam" if abs(a) >= 12.0 else "simpleFoam"
                cdir = elite_dir / f"u{u:.0f}_a{a:+.0f}_{solver}"

                coeff_file = _find_latest_coeff_file(cdir)
                if coeff_file is None:
                    generate_openfoam_case(
                        stl_path=stl_path,
                        case_dir=cdir,
                        speed_mps=u,
                        alpha_deg=a,
                        cg_m=cand.geometry.cg_m,
                        ref_area_m2=cand.geometry.planform_area_m2 or cand.geometry.wing_area_m2,
                        ref_chord_m=cand.geometry.chord_m,
                        solver=solver,
                        turbulence_model="kOmegaSSTLM",
                        n_surface_layers=12,
                    )
                    coeff_file = _find_latest_coeff_file(cdir)
                parsed = (
                    parse_openfoam_force_coeffs(
                        coeff_file,
                        ref_chord_m=cand.geometry.chord_m,
                        ref_span_m=cand.geometry.wingspan_m,
                    )
                    if coeff_file is not None
                    else None
                )
                vlm_pred = _predict_vlm_point(polar, float(a))
                diff: Optional[Dict[str, float]] = None
                converged: Optional[bool] = None
                if parsed is not None:
                    n_completed += 1
                    converged = bool(parsed.get("converged", 0.0) >= 0.5)
                    if converged:
                        n_converged += 1
                    cfd_ld = float(parsed["cl"]) / max(float(parsed["cd"]), 1.0e-6)
                    d_cl = float(vlm_pred["cl"]) - float(parsed["cl"])
                    d_cd = float(vlm_pred["cd"]) - float(parsed["cd"])
                    d_cm = float(vlm_pred["cm_pitch"]) - float(parsed["cm_pitch"])
                    d_ld = float(vlm_pred["l_over_d"]) - cfd_ld
                    diff = {
                        "d_cl": round(d_cl, 6),
                        "d_cd": round(d_cd, 6),
                        "d_cm_pitch": round(d_cm, 6),
                        "d_l_over_d": round(d_ld, 6),
                    }
                    sign_ok = (vlm_pred["cm_pitch"] >= 0.0) == (float(parsed["cm_pitch"]) >= 0.0)
                    elite_sq_cl.append(d_cl ** 2)
                    elite_sq_cd.append(d_cd ** 2)
                    elite_sq_cm.append(d_cm ** 2)
                    elite_sign_ok.append(sign_ok)
                    all_sq_cl.append(d_cl ** 2)
                    all_sq_cd.append(d_cd ** 2)
                    all_sq_cm.append(d_cm ** 2)
                    all_cm_sign_ok.append(sign_ok)

                cases.append(
                    {
                        "speed_mps": u,
                        "alpha_deg": a,
                        "solver": solver,
                        "case_dir": str(cdir),
                        "vlm_prediction": vlm_pred,
                        "cfd_result": parsed,
                        "converged": converged,
                        "diff_vlm_minus_cfd": diff,
                    }
                )

        elite_summary = {
            "n_completed": len(elite_sq_cl),
            "rmse_cl": round(math.sqrt(sum(elite_sq_cl) / len(elite_sq_cl)), 6) if elite_sq_cl else None,
            "rmse_cd": round(math.sqrt(sum(elite_sq_cd) / len(elite_sq_cd)), 6) if elite_sq_cd else None,
            "rmse_cm_pitch": round(math.sqrt(sum(elite_sq_cm) / len(elite_sq_cm)), 6) if elite_sq_cm else None,
            "cm_sign_agreement": round(sum(1 for x in elite_sign_ok if x) / len(elite_sign_ok), 4) if elite_sign_ok else None,
        }
        report_items.append(
            {
                "rank": rank,
                "candidate_id": cid,
                "stl_path": str(stl_path),
                "meta_path": str(meta_path),
                "vlm_polar": entry.get("vlm_polar", {}),
                "audit_summary": elite_summary,
                "cases": cases,
            }
        )

    overall_summary = {
        "n_completed": n_completed,
        "n_converged": n_converged,
        "rmse_cl": round(math.sqrt(sum(all_sq_cl) / len(all_sq_cl)), 6) if all_sq_cl else None,
        "rmse_cd": round(math.sqrt(sum(all_sq_cd) / len(all_sq_cd)), 6) if all_sq_cd else None,
        "rmse_cm_pitch": round(math.sqrt(sum(all_sq_cm) / len(all_sq_cm)), 6) if all_sq_cm else None,
        "cm_sign_agreement": round(sum(1 for x in all_cm_sign_ok if x) / len(all_cm_sign_ok), 4) if all_cm_sign_ok else None,
    }
    out_report = {
        "summary_source": str(summary_json),
        "overall_audit_summary": overall_summary,
        "elites": report_items,
    }
    cfd_root.mkdir(parents=True, exist_ok=True)
    (cfd_root / "cfd_audit_manifest.json").write_text(
        json.dumps(out_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return out_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and audit top Milcy elites with OpenFOAM CFD")
    parser.add_argument("--summary-json", type=str, required=True)
    parser.add_argument("--cfd-dir", type=str, default="output/cfd_audit")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--thickness-m", type=float, default=0.0008)
    args = parser.parse_args()
    rep = prepare_and_audit_elites(Path(args.summary_json), Path(args.cfd_dir), top_k=args.top_k, thickness_m=args.thickness_m)
    print(json.dumps({"prepared_elites": len(rep["elites"]), "manifest": str(Path(args.cfd_dir) / "cfd_audit_manifest.json")}, indent=2))


if __name__ == "__main__":
    main()
