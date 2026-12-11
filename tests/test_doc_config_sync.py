"""CI guardrail tests for config/document synchronization (Review 1-4).

Treats `config/milcy_map_elites.yaml` as the Single Source of Truth (SSOT) and verifies:
1. `README.md` documents `stability_range` (静安定余裕) consistently with
   `config/milcy_map_elites.yaml` (and similarly for `wing_loading_range` and
   `aspect_ratio_range` when listed).
2. `milcy/aero/flight_6dof.py` exists, is referenced in `README.md`, and exposes
   `LightweightFlight6DoF`.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Dict, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_YAML_PATH = REPO_ROOT / "config" / "milcy_map_elites.yaml"
README_PATH = REPO_ROOT / "README.md"
FLIGHT_6DOF_PATH = REPO_ROOT / "milcy" / "aero" / "flight_6dof.py"

_NUM = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"


def _load_map_elites_ssot() -> Dict[str, Tuple[float, float]]:
    """Load canonical MAP-Elites descriptor bounds from config/milcy_map_elites.yaml."""
    assert CONFIG_YAML_PATH.is_file(), f"Missing SSOT config file: {CONFIG_YAML_PATH}"
    raw = yaml.safe_load(CONFIG_YAML_PATH.read_text(encoding="utf-8"))
    assert isinstance(raw, dict) and isinstance(raw.get("map_elites"), dict), (
        "config/milcy_map_elites.yaml must define a top-level 'map_elites' mapping"
    )
    me = raw["map_elites"]
    ranges: Dict[str, Tuple[float, float]] = {}
    for key in ("wing_loading_range", "stability_range", "aspect_ratio_range"):
        val = me.get(key)
        assert isinstance(val, list) and len(val) == 2, f"Expected 2-element list for map_elites.{key}, got {val!r}"
        lo, hi = float(val[0]), float(val[1])
        assert math.isfinite(lo) and math.isfinite(hi) and lo < hi, (
            f"Invalid bounds for map_elites.{key}: [{lo}, {hi}]"
        )
        ranges[key] = (lo, hi)
    return ranges


def _extract_range_from_doc(text: str, label_patterns: Tuple[str, ...]) -> list[Tuple[float, float]]:
    """Extract all `[lo, hi]` numeric ranges immediately following any of the given labels."""
    matches: list[Tuple[float, float]] = []
    for label in label_patterns:
        pattern = re.compile(
            rf"(?:{label})[^\n\[]*\[(?:\s*)({_NUM})(?:\s*),(?:\s*)({_NUM})(?:\s*)\]",
            flags=re.IGNORECASE,
        )
        for m in pattern.finditer(text):
            matches.append((float(m.group(1)), float(m.group(2))))
    return matches


def test_readme_stability_range_matches_yaml_ssot() -> None:
    """README.md stability_range (静安定余裕) must not contradict config/milcy_map_elites.yaml."""
    ssot = _load_map_elites_ssot()
    assert README_PATH.is_file(), f"Missing README.md at {README_PATH}"
    readme = README_PATH.read_text(encoding="utf-8")

    exp_lo, exp_hi = ssot["stability_range"]
    found = _extract_range_from_doc(readme, (r"静安定余裕", r"stability_range"))
    assert found, (
        "README.md does not document stability_range / 静安定余裕 with a [lo, hi] range; "
        f"expected [{exp_lo:.2f}, {exp_hi:.2f}] from config/milcy_map_elites.yaml"
    )
    for doc_lo, doc_hi in found:
        assert math.isclose(doc_lo, exp_lo, abs_tol=1.0e-9) and math.isclose(doc_hi, exp_hi, abs_tol=1.0e-9), (
            f"README.md stability_range [{doc_lo}, {doc_hi}] contradicts "
            f"config/milcy_map_elites.yaml [{exp_lo}, {exp_hi}]"
        )


def test_readme_other_descriptor_ranges_match_yaml_ssot() -> None:
    """When README.md states wing_loading_range or aspect_ratio_range, they must match YAML SSOT."""
    ssot = _load_map_elites_ssot()
    readme = README_PATH.read_text(encoding="utf-8")

    for key, labels in (
        ("wing_loading_range", (r"翼面荷重", r"wing_loading_range")),
        ("aspect_ratio_range", (r"アスペクト比", r"aspect_ratio_range")),
    ):
        exp_lo, exp_hi = ssot[key]
        found = _extract_range_from_doc(readme, labels)
        for doc_lo, doc_hi in found:
            assert math.isclose(doc_lo, exp_lo, abs_tol=1.0e-9) and math.isclose(doc_hi, exp_hi, abs_tol=1.0e-9), (
                f"README.md {key} [{doc_lo}, {doc_hi}] contradicts "
                f"config/milcy_map_elites.yaml [{exp_lo}, {exp_hi}]"
            )


def test_flight_6dof_module_exists_and_is_importable() -> None:
    """Verify milcy/aero/flight_6dof.py exists, is referenced in README.md, and exposes LightweightFlight6DoF."""
    assert FLIGHT_6DOF_PATH.is_file(), f"Required 6DoF simulator module missing: {FLIGHT_6DOF_PATH}"
    readme = README_PATH.read_text(encoding="utf-8")
    assert "milcy/aero/flight_6dof.py" in readme, "README.md must reference milcy/aero/flight_6dof.py"

    from milcy.aero.flight_6dof import LightweightFlight6DoF

    assert hasattr(LightweightFlight6DoF, "simulate")
    assert hasattr(LightweightFlight6DoF, "simulate_batch")
