#!/usr/bin/env python3
"""Export a Milcy elite JSON (or default config) to watertight thin-shell STL + OpenFOAM case."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from milcy.cfd.openfoam_case import generate_openfoam_case
from milcy.cfd.stl_export import export_candidate_to_stl
from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter


def _config_from_json(json_path: Path) -> tuple[str, ParametricOrigamiConfig]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    cfg_d = data.get("config", data)
    nose_d = cfg_d.get("nose", {})
    keel_d = cfg_d.get("keel", {})
    wing_d = cfg_d.get("wing", {})
    if "fold_angles_deg" in nose_d and isinstance(nose_d["fold_angles_deg"], list):
        nose_d = dict(nose_d)
        nose_d["fold_angles_deg"] = tuple(nose_d["fold_angles_deg"])
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(**nose_d),
        keel=ParametricKeelSpec(**keel_d),
        wing=ParametricWingSpec(**wing_d),
        paper_gsm=float(cfg_d.get("paper_gsm", 100.0)),
        grain_angle_deg=float(cfg_d.get("grain_angle_deg", 0.0)),
    )
    cid = str(data.get("candidate_id", json_path.stem))
    return cid, cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Milcy origami candidate to STL + OpenFOAM CFD case")
    parser.add_argument("--elite-json", type=str, default=None, help="Path to elite_rank*.json")
    parser.add_argument("--output-dir", type=str, default="output/cfd_case")
    parser.add_argument("--thickness-mm", type=float, default=0.8)
    parser.add_argument("--speed", type=float, default=8.0)
    parser.add_argument("--alpha", type=float, default=4.0)
    parser.add_argument("--beta", type=float, default=0.0)
    parser.add_argument("--solver", type=str, default="simpleFoam", choices=["simpleFoam", "pimpleFoam"])
    args = parser.parse_args()

    if args.elite_json:
        cid, cfg = _config_from_json(Path(args.elite_json))
    else:
        cid, cfg = "default-origami", ParametricOrigamiConfig()

    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(cfg, candidate_id=cid)
    if cand.geometry is None:
        raise ValueError(f"Failed to compile geometry for candidate: {cid}")
    out_dir = Path(args.output_dir)
    stl_path, meta_path = export_candidate_to_stl(cand, out_dir, thickness_m=args.thickness_mm * 1.0e-3)
    case_dir = generate_openfoam_case(
        stl_path=stl_path,
        case_dir=out_dir / f"of_{args.solver}_a{args.alpha:+.1f}_u{args.speed:.1f}",
        speed_mps=args.speed,
        alpha_deg=args.alpha,
        beta_deg=args.beta,
        cg_m=cand.geometry.cg_m,
        ref_area_m2=cand.geometry.planform_area_m2 or cand.geometry.wing_area_m2,
        ref_chord_m=cand.geometry.chord_m,
        solver=args.solver,
    )
    print(json.dumps({"stl": str(stl_path), "meta": str(meta_path), "openfoam_case": str(case_dir)}, indent=2))


if __name__ == "__main__":
    main()
