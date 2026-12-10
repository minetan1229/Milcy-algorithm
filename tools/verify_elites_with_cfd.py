#!/usr/bin/env python3
"""Active CFD spot-audit CLI: export top-k elites to OpenFOAM cases and verify discrepancy."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from typing import Any, Dict, List

from milcy.cfd.openfoam_case import generate_openfoam_case, parse_openfoam_force_coeffs
from milcy.cfd.stl_export import export_candidate_to_stl
from milcy.interfaces import (
    ParametricOrigamiConfig,
)
from milcy.origami.adapter import OrigamiAdapter


def _build_cfg(cfg_d: Dict[str, Any]) -> ParametricOrigamiConfig:
    return ParametricOrigamiConfig.from_dict(cfg_d)


def _format_sweep_case_name(speed_mps: float, alpha_deg: float, suffix: str = "") -> str:
    spd_f = float(speed_mps)
    alp_f = float(alpha_deg)
    spd_str = f"{spd_f:.0f}" if abs(spd_f - round(spd_f)) < 1.0e-9 else f"{spd_f:g}"
    alp_str = f"{alp_f:+.0f}" if abs(alp_f - round(alp_f)) < 1.0e-9 else f"{alp_f:+g}"
    base = f"u{spd_str}_a{alp_str}"
    return f"{base}_{suffix}" if suffix else base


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
    report_items: List[Dict[str, Any]] = []
    for rank, entry in enumerate(elites, start=1):
        cid = str(entry["candidate_id"])
        cfg = _build_cfg(entry["config"])
        cand = adapter.compile_candidate(cfg, candidate_id=cid)
        if cand.geometry is None:
            continue
        elite_dir = cfd_root / f"rank{rank}_{cid}"
        stl_path, meta_path = export_candidate_to_stl(cand, elite_dir, thickness_m=thickness_m, csg_union=True)

        cases: List[Dict[str, Any]] = []
        for u in speeds:
            for a in alphas:
                solver = "pimpleFoam" if abs(a) >= 12.0 else "simpleFoam"
                cdir = elite_dir / _format_sweep_case_name(u, a, suffix=solver)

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
                    )
                parsed = (
                    parse_openfoam_force_coeffs(
                        coeff_file,
                        ref_chord_m=cand.geometry.chord_m,
                        ref_span_m=cand.geometry.wingspan_m,
                    )
                    if coeff_file.exists()
                    else None
                )
                cases.append(
                    {
                        "speed_mps": u,
                        "alpha_deg": a,
                        "solver": solver,
                        "case_dir": str(cdir),
                        "cfd_result": parsed,
                    }
                )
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
