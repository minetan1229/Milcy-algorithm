"""Generate publication-ready A4 crease pattern and folding-step figures.

Addresses peer-review item 10-2: produces one representative A4 crease pattern
figure (`docs/figures/fig11_representative_a4_crease_pattern.{png,svg}`) and
one step-by-step folding diagram (`docs/figures/fig12_representative_a4_folding_steps.{png,svg}`)
from a `strict_v2=True`-passing pure A4 (80 g/m^2, 0.0 g ballast, uncut) aircraft.

Usage:
    python tools/generate_a4_paper_figures.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence, Tuple

_REPO_ROOT_GUARD = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT_GUARD) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT_GUARD))

from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from tools._a4_geometry import prepare_a4_sheet
from tools.generate_printable_a4 import (
    render_a4_max_fullsize_sheet,
    render_a4_step_manual,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CREASE_STEM = REPO_ROOT / "docs" / "figures" / "fig11_representative_a4_crease_pattern"
DEFAULT_STEPS_STEM = REPO_ROOT / "docs" / "figures" / "fig12_representative_a4_folding_steps"


def representative_strict_v2_config() -> ParametricOrigamiConfig:
    """Return a clean, deterministic pure-A4 80gsm config passing strict_v2=True."""
    return ParametricOrigamiConfig(
        nose=ParametricNoseSpec(
            fold_count=4,
            taper_ratio=0.64,
            nose_length_ratio=0.28,
            nose_ballast_g=0.0,
            fold_angles_deg=(180.0, -180.0, 180.0, -180.0),
        ),
        keel=ParametricKeelSpec(
            keel_depth_ratio=0.08,
            has_lock_fold=True,
            lock_fold_angle_deg=180.0,
            keel_layers=4,
            crease_offset_u=0.5,
        ),
        wing=ParametricWingSpec(
            wingspan_ratio=0.58,
            dihedral_deg=4.2,
            elevon_left_deg=2.5,
            elevon_right_deg=2.5,
            winglet_angle_deg=0.0,
            has_winglet=False,
        ),
        paper_gsm=80.0,
        grain_angle_deg=0.0,
    )


def generate_a4_paper_figures(
    *,
    crease_stem: Path = DEFAULT_CREASE_STEM,
    steps_stem: Path = DEFAULT_STEPS_STEM,
    dpi: int = 200,
) -> Tuple[Path, Path, Path, Path]:
    """Compile the representative strict_v2 airframe and export PNG/SVG paper figures."""
    cfg = representative_strict_v2_config()
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(cfg, candidate_id="rep_strict_v2_a4_glider")
    ok_v2, reasons_v2 = validate_tier0(cand, strict_v2=True)
    if not ok_v2:
        raise RuntimeError(f"Representative config failed strict_v2: {reasons_v2}")

    sheet = prepare_a4_sheet(cand.to_dict(), warn_strict_v2=False, compiled_candidate=cand)

    crease_stem.parent.mkdir(parents=True, exist_ok=True)
    steps_stem.parent.mkdir(parents=True, exist_ok=True)

    crease_png = crease_stem.with_suffix(".png")
    crease_svg = crease_stem.with_suffix(".svg")
    steps_png = steps_stem.with_suffix(".png")
    steps_svg = steps_stem.with_suffix(".svg")

    render_a4_max_fullsize_sheet(sheet.cand_data, crease_png, dpi=dpi, _prepared=sheet)
    render_a4_max_fullsize_sheet(sheet.cand_data, crease_svg, dpi=dpi, _prepared=sheet)
    render_a4_step_manual(sheet.compiled_dict, list(sheet.instructions), steps_png, dpi=dpi)
    render_a4_step_manual(sheet.compiled_dict, list(sheet.instructions), steps_svg, dpi=dpi)

    return crease_png, crease_svg, steps_png, steps_svg


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crease-stem", type=Path, default=DEFAULT_CREASE_STEM)
    parser.add_argument("--steps-stem", type=Path, default=DEFAULT_STEPS_STEM)
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args(argv)

    paths = generate_a4_paper_figures(
        crease_stem=args.crease_stem,
        steps_stem=args.steps_stem,
        dpi=args.dpi,
    )
    for p in paths:
        print(f"[+] Wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
