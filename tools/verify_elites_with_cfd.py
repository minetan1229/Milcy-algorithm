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
from typing import Any, Dict, List

from milcy.aero.aero_model import evaluate_attached_aero
from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.cfd.openfoam_case import generate_openfoam_case, parse_openfoam_force_coeffs
from milcy.cfd.stl_export import export_candidate_to_stl
from milcy.interfaces import (
    ParametricOrigamiConfig,
)
from milcy.origami.adapter import OrigamiAdapter


def _build_cfg(cfg_d: Dict[str, Any]) -> ParametricOrigamiConfig:
    return ParametricOrigamiConfig.from_dict(cfg_d)


def prepare_and_audit_elites(
    summary_json: Path,
    cfd_root: Path,
    top_k: int = 3,
    alphas_deg: List[float] | None = None,
    speeds_mps: List[float] | None = None,
    thickness_m: float = 0.0008,
) -> Dict[str, Any]:
    """Generate STL + OpenFOAM sweep cases for top-k elites and parse completed results if present."""
    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    elites = summary.get("top_results", [])[:top_k]
    alphas = alphas_deg or [0.0, 4.0, 8.0, 14.0]
    speeds = speeds_mps or [6.0, 10.0]

    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(device="cpu")
    report_items: List[Dict[str, Any]] = []
    for rank, entry in enumerate(elites, start=1):
        cid = str(entry["candidate_id"])
        cfg = _build_cfg(entry["config"])
        cand = adapter.compile_candidate(cfg, candidate_id=cid)
        if cand.geometry is None:
            continue
        elite_dir = cfd_root / f"rank{rank}_{cid}"
        stl_path, meta_path = export_candidate_to_stl(cand, elite_dir, thickness_m=thickness_m)

        cases: List[Dict[str, Any]] = []
        polar_cache: Dict[float, Any] = {}
        for u in speeds:
            for a in alphas:
                solver = "pimpleFoam" if abs(a) >= 12.0 else "simpleFoam"
                cdir = elite_dir / f"u{u:.0f}_a{a:+.0f}_{solver}"

                coeff_file = cdir / "postProcessing" / "forceCoeffs" / "0" / "coefficient.dat"
                if not coeff_file.exists():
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
                tail_frac = 0.50 if solver == "pimpleFoam" else 0.25
                parsed = parse_openfoam_force_coeffs(coeff_file, tail_fraction=tail_frac) if coeff_file.exists() else None
                case_entry: Dict[str, Any] = {
                    "speed_mps": u,
                    "alpha_deg": a,
                    "solver": solver,
                    "case_dir": str(cdir),
                    "cfd_result": parsed,
                }
                if parsed is not None:
                    if u not in polar_cache:
                        polar_cache[u] = bench.build_polar(cand, speed_mps=u, n_span=12, n_chord=6)
                    pol = polar_cache[u]
                    a_rad = math.radians(float(a))
                    cl_lin = float(pol.cl0 + pol.cl_alpha * a_rad)
                    cm_lin = float(pol.cm0 + pol.cm_alpha * a_rad)
                    x_ac_rel = float(pol.cm_alpha / max(abs(pol.cl_alpha), 0.2))
                    v_cl, _, v_cd, v_cm = evaluate_attached_aero(
                        alpha=a_rad,
                        cl_lin=cl_lin,
                        cm_lin=cm_lin,
                        cd0=float(pol.cd0),
                        induced_k=float(pol.induced_k),
                        polhamus_kv=float(pol.polhamus_kv),
                        x_ac_rel=x_ac_rel,
                        polhamus_cm_coeff=float(pol.polhamus_cm_coeff),
                        cl_max=float(pol.cl_max),
                    )
                    case_entry["d_cl"] = round(float(v_cl) - float(parsed["cl"]), 6)
                    case_entry["d_cd"] = round(float(v_cd) - float(parsed["cd"]), 6)
                    case_entry["d_cm"] = round(float(v_cm) - float(parsed["cm_pitch"]), 6)
                cases.append(case_entry)
        report_items.append(
            {
                "rank": rank,
                "candidate_id": cid,
                "stl_path": str(stl_path),
                "meta_path": str(meta_path),
                "vlm_polar": entry.get("vlm_polar", {}),
                "cases": cases,
            }
        )

    out_report = {"summary_source": str(summary_json), "elites": report_items}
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
