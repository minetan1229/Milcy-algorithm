"""Audit Cluster 03 regression tests: Origami speedup/fail-closed/fold-order & CFD parser/calibration."""

from __future__ import annotations

import math
import random
from typing import Optional, Sequence, Tuple


from milcy.origami.domain import (
    Vec3,
    _add3,
    _clip_segment_to_poly_edges_3d,
    _dot3,
    _len3,
    _scale3,
    _sub3,
)


def _ref_clip_segment_to_poly_edges_3d(
    p0: Vec3, p1: Vec3, poly: Sequence[Vec3]
) -> Optional[Tuple[Vec3, Vec3]]:
    """Reference implementation matching pre-optimization _clip_segment_to_poly_edges_3d."""
    seg = _sub3(p1, p0)
    seg_len = _len3(seg)
    if not math.isfinite(seg_len) or seg_len <= 1.0e-6 or len(poly) < 2:
        return None
    u = _scale3(seg, 1.0 / seg_len)
    best: Optional[Tuple[Vec3, Vec3]] = None
    best_len = 1.0e-6
    n = len(poly)
    for i in range(n):
        e0, e1 = poly[i], poly[(i + 1) % n]
        ed = _sub3(e1, e0)
        el = _len3(ed)
        if not math.isfinite(el) or el <= 1.0e-6:
            continue
        eu = _scale3(ed, 1.0 / el)
        if abs(_dot3(u, eu)) < 0.9999:
            continue
        rel0 = _sub3(e0, p0)
        t0 = _dot3(rel0, u)
        perp0 = _sub3(rel0, _scale3(u, t0))
        rel1 = _sub3(e1, p0)
        t1_chk = _dot3(rel1, u)
        perp1 = _sub3(rel1, _scale3(u, t1_chk))
        if _len3(perp0) > 1.0e-4 or _len3(perp1) > 1.0e-4:
            continue
        lo = max(0.0, min(t0, t1_chk))
        hi = min(seg_len, max(t0, t1_chk))
        if hi - lo > best_len:
            best_len = hi - lo
            best = (_add3(p0, _scale3(u, lo)), _add3(p0, _scale3(u, hi)))
    return best


def test_t07_clip_segment_equivalence_and_boundaries() -> None:
    """T-07: Inlined _clip_segment_to_poly_edges_3d matches reference and guards NaN/Inf/zero edges."""
    rng = random.Random(2026)
    max_err = 0.0
    hits = 0
    for _ in range(300):
        cx, cy, cz = rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2)
        poly = [
            (cx, cy, cz),
            (cx + 0.1, cy, cz),
            (cx + 0.1, cy + 0.08, cz),
            (cx, cy + 0.08, cz),
        ]
        if rng.random() < 0.5:
            p0 = (cx - 0.02, cy, cz)
            p1 = (cx + 0.12, cy, cz)
        else:
            p0 = (cx + rng.uniform(-0.05, 0.05), cy + 0.01, cz)
            p1 = (cx + 0.05, cy + 0.06, cz)
        ref = _ref_clip_segment_to_poly_edges_3d(p0, p1, poly)
        got = _clip_segment_to_poly_edges_3d(p0, p1, poly)
        assert (ref is None) == (got is None)
        if ref is not None and got is not None:
            hits += 1
            for a, b in zip(ref, got):
                for va, vb in zip(a, b):
                    max_err = max(max_err, abs(va - vb))
    assert hits > 50
    assert max_err <= 1.0e-15

    # Zero-length edge and non-finite (NaN / Inf) boundary guards
    poly_std = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)]
    assert _clip_segment_to_poly_edges_3d((float("nan"), 0.0, 0.0), (1.0, 0.0, 0.0), poly_std) is None
    assert _clip_segment_to_poly_edges_3d((float("inf"), 0.0, 0.0), (1.0, 0.0, 0.0), poly_std) is None
    assert _clip_segment_to_poly_edges_3d(
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        [(0.0, 0.0, 0.0), (float("nan"), 0.0, 0.0), (1.0, 0.0, 0.0), (float("nan"), 1.0, 0.0)],
    ) is None
    assert _clip_segment_to_poly_edges_3d(
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)],
    ) == ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))


def test_t08a_clamp_rejects_non_finite_and_preserves_finite_clamping() -> None:
    """T-08a: _clamp in layout.py and compiler.py rejects NaN/Inf while keeping finite clamping."""
    import pytest
    from milcy.origami.compiler import _clamp as compiler_clamp
    from milcy.origami.layout import _clamp as layout_clamp

    for fn in (layout_clamp, compiler_clamp):
        assert fn(-5.0, 0.0, 1.0) == 0.0
        assert fn(5.0, 0.0, 1.0) == 1.0
        assert fn(0.5, 0.0, 1.0) == 0.5
        for bad in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError):
                fn(bad, 0.0, 1.0)


def test_t08a_replay_exception_fails_closed(monkeypatch) -> None:
    """T-08a: Exceptions in 2.5D replay fail closed (flat_foldable_ok=False) with reason."""
    import milcy.origami.kernel_25d as k25d
    from milcy.interfaces import ParametricOrigamiConfig
    from milcy.origami.compiler import ParametricOrigamiCompiler, validate_crease_pattern_physics

    steps = ParametricOrigamiCompiler().compile_steps(ParametricOrigamiConfig())

    def _boom(*args, **kwargs):
        raise RuntimeError("injected 2.5D replay error")

    monkeypatch.setattr(k25d.Sequential2DOrigamiKernel, "clip_polygon", _boom)
    res = validate_crease_pattern_physics(steps, paper_gsm=80.0, nose_fold_count=4)
    assert res.flat_foldable_ok is False
    assert any("2.5D" in r or "replay" in r.lower() for r in res.reasons)


def test_t09_openfoam_parser_rejects_diverged_tail_and_tightens_gate(tmp_path) -> None:
    """T-09: Trailing NaN/Inf row forces converged=0.0; convergence gate enforces cd/cl/cm std limits."""
    from milcy.cfd.openfoam_case import parse_openfoam_force_coeffs

    # 1. Trailing NaN row after converged finite rows must keep finite means but force converged=0.0
    dat_div = tmp_path / "diverged.dat"
    dat_div.write_text(
        "# Time Cd Cs Cl CmRoll CmPitch CmYaw\n"
        "100 0.0500 0.0 0.3000 0.0 -0.0200 0.0\n"
        "200 0.0501 0.0 0.3001 0.0 -0.0201 0.0\n"
        "300 0.0500 0.0 0.3000 0.0 -0.0200 0.0\n"
        "400 0.0501 0.0 0.3001 0.0 -0.0201 0.0\n"
        "500 nan 0.0 0.3000 0.0 -0.0200 0.0\n",
        encoding="utf-8",
    )
    res_div = parse_openfoam_force_coeffs(dat_div, tail_fraction=1.0)
    assert math.isfinite(res_div["cd"]) and abs(res_div["cd"] - 0.05005) < 1e-6
    assert res_div["converged"] == 0.0

    # 2. Loose cd_std (~0.005 < old 0.015, >= new 0.002) must fail tightened gate
    dat_cd = tmp_path / "loose_cd.dat"
    dat_cd.write_text(
        "# Time Cd Cs Cl CmRoll CmPitch CmYaw\n"
        "100 0.045 0.0 0.300 0.0 -0.020 0.0\n"
        "200 0.055 0.0 0.300 0.0 -0.020 0.0\n"
        "300 0.045 0.0 0.300 0.0 -0.020 0.0\n"
        "400 0.055 0.0 0.300 0.0 -0.020 0.0\n",
        encoding="utf-8",
    )
    res_cd = parse_openfoam_force_coeffs(dat_cd, tail_fraction=1.0)
    assert res_cd["converged"] == 0.0

    # 3. Loose cm_pitch std (~0.01 >= 0.005) must fail tightened gate and expose cm_tail_std
    dat_cm = tmp_path / "loose_cm.dat"
    dat_cm.write_text(
        "# Time Cd Cs Cl CmRoll CmPitch CmYaw\n"
        "100 0.050 0.0 0.300 0.0 -0.010 0.0\n"
        "200 0.050 0.0 0.300 0.0 -0.030 0.0\n"
        "300 0.050 0.0 0.300 0.0 -0.010 0.0\n"
        "400 0.050 0.0 0.300 0.0 -0.030 0.0\n",
        encoding="utf-8",
    )
    res_cm = parse_openfoam_force_coeffs(dat_cm, tail_fraction=1.0)
    assert "cm_tail_std" in res_cm and res_cm["cm_tail_std"] >= 0.005
    assert res_cm["converged"] == 0.0

    # 4. Tight, finite tail passes
    dat_ok = tmp_path / "tight_ok.dat"
    dat_ok.write_text(
        "# Time Cd Cs Cl CmRoll CmPitch CmYaw\n"
        "100 0.0500 0.0 0.3000 0.0 -0.0200 0.0\n"
        "200 0.0502 0.0 0.3005 0.0 -0.0202 0.0\n"
        "300 0.0501 0.0 0.3002 0.0 -0.0201 0.0\n"
        "400 0.0500 0.0 0.3001 0.0 -0.0200 0.0\n",
        encoding="utf-8",
    )
    res_ok = parse_openfoam_force_coeffs(dat_ok, tail_fraction=1.0)
    assert res_ok["converged"] == 1.0
    assert res_ok["cm_tail_std"] < 0.005


def test_t09_spearman_rank_corr_guards_short_and_non_finite() -> None:
    """T-09: _spearman_rank_corr returns 0.0 on n < 2 or NaN/Inf inputs."""
    from milcy.cfd.calibration import _spearman_rank_corr

    assert _spearman_rank_corr([], []) == 0.0
    assert _spearman_rank_corr([1.0], [1.0]) == 0.0
    assert _spearman_rank_corr([1.0, float("nan"), 3.0], [1.0, 2.0, 3.0]) == 0.0
    assert _spearman_rank_corr([1.0, 2.0, 3.0], [1.0, float("inf"), 3.0]) == 0.0
    assert abs(_spearman_rank_corr([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) - 1.0) < 1e-12


def test_t09_real_openfoam_calibration_report_21pts_regression() -> None:
    """T-09: Real 21-point OpenFOAM calibration dataset maintains Spearman rank fidelity."""
    import json
    from pathlib import Path
    from milcy.cfd.calibration import (
        CFDCalibrationPoint,
        CFDCalibrationProfile,
        evaluate_calibration_holdout,
    )

    report = json.loads(Path("docs/data/openfoam_calibration_report.json").read_text(encoding="utf-8"))
    cases = report["cases"]
    assert len(cases) == 21

    pts = [
        CFDCalibrationPoint(
            candidate_id=str(c["candidate_id"]),
            ar=float(c["ar"]),
            speed_mps=float(c["speed_mps"]),
            alpha_deg=float(c["alpha_deg"]),
            vlm_cl=float(c["vlm_cl"]),
            vlm_cd=float(c["vlm_cd"]),
            vlm_cm=float(c["vlm_cm"]),
            cfd_cl=float(c["cfd_cl"]),
            cfd_cd=float(c["cfd_cd"]),
            cfd_cm=float(c["cfd_cm"]),
            vlm_x_ac_rel=float(c.get("vlm_x_ac_rel", 0.0)),
        )
        for c in cases
    ]
    prof = CFDCalibrationProfile.from_dict(report["fitted_profile"])
    metrics = evaluate_calibration_holdout(pts, prof)
    assert math.isfinite(metrics["ld_spearman_rho"])
    assert metrics["ld_spearman_rho"] > 0.80
    assert metrics["cm_rmse"] < 0.005
    assert metrics["cd_rmse"] < 0.005
    assert metrics["cl_rmse"] < 0.015


def test_t08b_fc56_nose_folds_precede_wing_folds_and_step11_badge() -> None:
    from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig, ParametricWingSpec
    from milcy.origami.adapter import OrigamiAdapter
    from tools.generate_printable_a4 import build_folding_instructions

    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=6),
        wing=ParametricWingSpec(has_winglet=True),
    )
    cand = adapter.compile_candidate(cfg, candidate_id="t08b-fc6")
    macro_names = [m["name"] for m in cand.metadata["macro_steps"]]
    keel_idx = macro_names.index("body_keel_fold")
    rf_idx = macro_names.index("nose_reinforce_fold")
    tk_idx = macro_names.index("nose_tuck_fold")
    wing_idx = macro_names.index("wing_folds")
    assert keel_idx < wing_idx < rf_idx < tk_idx

    instructions = build_folding_instructions(cand.to_dict())
    steps = [inst["step"] for inst in instructions]
    assert "(11)" not in steps
    if len(instructions) >= 11:
        assert "⑪" in steps
