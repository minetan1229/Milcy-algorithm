#!/usr/bin/env python3
"""milcy Elite 3D Viewer & Origami Diagram Generator.

Reads elite JSON and OBJ files from output/milcy/ (or given dir)
and compiles a standalone interactive 3D HTML viewer with:
  1. Three.js interactive 3D model visualization (rotation, zoom, wireframe)
  2. 6DoF Flight trajectory 3D trace visualization
  3. Interactive Rank 1-10 aircraft selector
  4. Step-by-step human-readable folding instructions with crease SVG diagrams
  5. Aerodynamic and physical properties breakdown table
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from milcy.interfaces import (
    ParametricOrigamiConfig,
)
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.genome import step_meshes
from tools._crease_style import build_dynamic_badge_map, resolve_step_crease_style


def load_elites(marathon_dir: Path) -> List[Dict[str, Any]]:
    """Scan marathon directory and load all elite JSON/OBJ pairs with intermediate fold steps."""
    elites = []
    json_files = sorted(marathon_dir.glob("elite_rank*.json"))
    adapter = OrigamiAdapter()

    for jf in json_files:
        try:
            with open(jf, "r", encoding="utf-8") as f:
                data = json.load(f)
            # Find matching obj
            base_name = jf.stem
            obj_file = marathon_dir / f"{base_name}.obj"
            obj_content = ""
            if obj_file.exists():
                obj_content = obj_file.read_text(encoding="utf-8")

            # Extract rank from filename (e.g., elite_rank1_... -> 1)
            rank_str = base_name.split("_")[1].replace("rank", "")
            rank = int(rank_str) if rank_str.isdigit() else 99

            # Generate intermediate folding steps (Step 0: Flat sheet to Step 20: Final plane)
            folding_steps_3d = []
            crease_lines_data = []
            cfg_d = data.get("config")
            if cfg_d:
                try:
                    cfg = ParametricOrigamiConfig.from_dict(cfg_d)
                    cand = adapter.compile_candidate(cfg, candidate_id=data.get("candidate_id", base_name))
                    meshes = step_meshes(cand.raw_genome)
                    for m in meshes:
                        # Pack compact positions (rounded to 4 decimal places for size efficiency)
                        pos = [round(float(p), 4) for p in m.get("positions", [])]
                        idx = [int(i) for i in m.get("indices", [])]
                        folding_steps_3d.append({
                            "step": int(m.get("step_index", 0)),
                            "label": str(m.get("label", f"Step {m.get('step_index', 0)}")),
                            "positions": pos,
                            "indices": idx,
                        })

                    # Extract 2D crease lines with canonical mountain/valley types for vector drawing
                    badge_map = build_dynamic_badge_map(cand.raw_genome.steps)
                    for step in cand.raw_genome.steps:
                        p0, p1 = step.crease_line
                        is_mtn, badge_num, fold_name = resolve_step_crease_style(
                            step.label, step.mountain, cfg.wing, badge_map=badge_map
                        )
                        crease_lines_data.append({
                            "step": step.step_index,
                            "p0": [round(float(p0[0]), 4), round(float(p0[1]), 4)],
                            "p1": [round(float(p1[0]), 4), round(float(p1[1]), 4)],
                            "mountain": bool(is_mtn),
                            "angle_deg": round(float(step.fold_angle_deg), 1),
                            "label": str(step.label),
                            "badge": badge_num,
                        })
                except Exception as ex:
                    print(f"[!] Warning: failed to extract folding steps for {jf.name}: {ex}")
                    crease_lines_data = []

            elites.append({
                "rank": rank,
                "file_stem": base_name,
                "data": data,
                "obj_content": obj_content,
                "folding_steps_3d": folding_steps_3d,
                "crease_lines": crease_lines_data,
            })
        except Exception as e:
            print(f"[!] Warning: failed to parse {jf}: {e}")

    elites.sort(key=lambda x: x["rank"])
    return elites


VIEWER_TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "elite_viewer.html"


def build_viewer_html(elites: List[Dict[str, Any]]) -> str:
    """Build standalone HTML document embedding Three.js viewer and all elite models."""
    elites_json = json.dumps(elites, ensure_ascii=False).replace("</", r"<\/")
    template = VIEWER_TEMPLATE_PATH.read_text(encoding="utf-8")
    return template.replace("__ELITES_JSON__", elites_json, 1)


def main():
    parser = argparse.ArgumentParser(description="milcy Elite 3D Viewer & Origami Guide Generator")
    parser.add_argument(
        "--dir",
        type=str,
        default="output/milcy",
        help="Directory containing elite JSON and OBJ files",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="output/milcy/viewer.html",
        help="Path to save output standalone HTML viewer",
    )
    args = parser.parse_args()

    marathon_dir = Path(args.dir)
    out_file = Path(args.out)

    if not marathon_dir.exists():
        print(f"[!] Error: marathon dir {marathon_dir} not found.")
        return 1

    print(f"[*] Scanning {marathon_dir} for elite aircraft models...")
    elites = load_elites(marathon_dir)
    print(f"[*] Found {len(elites)} elite candidates.")

    if not elites:
        print("[!] No elite JSON files found.")
        return 1

    html_content = build_viewer_html(elites)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(html_content, encoding="utf-8")
    print(f"[+] Successfully generated standalone 3D viewer: {out_file.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
