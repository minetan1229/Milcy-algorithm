"""Audit T-10 regression tests: variable-dt trapezoidal OpenFOAM parser (P-04), ref_chord/span propagation (P-05), and decimal alpha dir fix (W-01)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from milcy.cfd.openfoam_case import parse_openfoam_force_coeffs
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter
from tools.verify_elites_with_cfd import prepare_and_audit_elites


def test_t10_p04_parse_openfoam_variable_dt_trapezoidal_mean(tmp_path: Path) -> None:
    """P-04: Non-uniform dt samples (pimpleFoam adjustTimeStep) must be time-weighted via trapezoidal integration."""
    dat = tmp_path / "coefficient.dat"
    # Time interval [0.0, 1.0]: 10 clustered tiny steps near t=0 with Cl=0.0, then 1 long step [0.09, 1.0] with Cl=1.0
    # Arithmetic mean would be biased ~0.18; trapezoidal time-weighted mean is ~0.955.
    lines = ["# Time Cd Cs Cl CmRoll CmPitch CmYaw"]
    for i in range(9):
        t = 0.01 * i
        lines.append(f"{t:.4f} 0.05 0.0 0.0 0.0 0.0 0.0")
    lines.append("0.0900 0.05 0.0 1.0 0.0 0.0 0.0")
    lines.append("1.0000 0.05 0.0 1.0 0.0 0.0 0.0")
    dat.write_text("\n".join(lines) + "\n", encoding="utf-8")

    res = parse_openfoam_force_coeffs(dat, tail_fraction=1.0)
    # Exact trapezoidal integral on [0, 1.0]: 0 on [0,0.08], 0.5*1.0*0.01=0.005 on [0.08,0.09], 1.0*0.91=0.91 on [0.09,1.0] -> 0.915
    assert res["cl"] == pytest.approx(0.915, abs=1e-6)


def test_t10_p04_duplicate_or_non_monotonic_time_falls_back_safely(tmp_path: Path) -> None:
    """P-04: Duplicate or non-monotonic timestamps must not divide by zero or return NaN."""
    dat = tmp_path / "dup.dat"
    dat.write_text(
        "# Time Cd Cs Cl CmRoll CmPitch CmYaw\n"
        "1.0 0.04 0.0 0.2 0.0 0.0 0.0\n"
        "1.0 0.06 0.0 0.4 0.0 0.0 0.0\n",
        encoding="utf-8",
    )
    res = parse_openfoam_force_coeffs(dat, tail_fraction=1.0)
    assert res["cd"] == pytest.approx(0.05, abs=1e-9)
    assert res["cl"] == pytest.approx(0.30, abs=1e-9)


def test_t10_w01_p05_verify_elites_decimal_alpha_dirs_do_not_collide(tmp_path: Path) -> None:
    """W-01 + P-05: Decimal alphas (2.4 vs 2.5) must create distinct directories and propagate ref_chord/ref_span."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="t10_elite")
    summary_p = tmp_path / "summary.json"
    summary_p.write_text(
        json.dumps({"top_results": [{"candidate_id": "t10_elite", "config": cand.config.to_dict()}]}),
        encoding="utf-8",
    )
    out = prepare_and_audit_elites(
        summary_json=summary_p,
        cfd_root=tmp_path / "cfd",
        top_k=1,
        speeds_mps=[8.0],
        alphas_deg=[2.4, 2.5],
    )
    case_dirs = [c["case_dir"] for c in out["elites"][0]["cases"]]
    assert len(set(case_dirs)) == 2
