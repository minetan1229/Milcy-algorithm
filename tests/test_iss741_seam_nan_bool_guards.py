"""Regression tests for ISS-741: seam NaN/Inf/bool/np.bool_ guards across Tier-0, compiler, A4 tool, and 6DoF."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from milcy.origami.compiler import validate_crease_pattern_physics
from milcy.origami.genome import FoldStep
from tools.generate_printable_a4 import _format_benchmark_subtitle


def test_iss741_hit2_validate_tier0_rejects_fold_count_nan_bool_and_np_bool() -> None:
    """validate_tier0 must reject fold_count=NaN/True and np.bool_(True) on any config field."""
    adapter = OrigamiAdapter()
    base = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="hit2-base", include_macro=False)
    ok_base, _ = validate_tier0(base)
    assert ok_base is True

    # fold_count=NaN
    c_fc_nan = replace(base, config=replace(base.config, nose=replace(base.config.nose, fold_count=float("nan"))))  # type: ignore[arg-type]
    ok, reasons = validate_tier0(c_fc_nan)
    assert ok is False
    assert any("fold_count" in r for r in reasons)

    # fold_count=True
    c_fc_bool = replace(base, config=replace(base.config, nose=replace(base.config.nose, fold_count=True)))  # type: ignore[arg-type]
    ok, reasons = validate_tier0(c_fc_bool)
    assert ok is False
    assert any("fold_count" in r for r in reasons)

    # np.bool_(True) on nose_ballast_g and grain_angle_deg
    c_np_bal = replace(base, config=replace(base.config, nose=replace(base.config.nose, nose_ballast_g=np.bool_(True))))  # type: ignore[arg-type]
    ok, reasons = validate_tier0(c_np_bal)
    assert ok is False
    assert any("nose_ballast_g" in r for r in reasons)

    c_np_grain = replace(base, config=replace(base.config, grain_angle_deg=np.bool_(True)))  # type: ignore[arg-type]
    ok, reasons = validate_tier0(c_np_grain)
    assert ok is False
    assert any("grain_angle_deg" in r for r in reasons)


def test_iss741_hit3_validate_crease_pattern_physics_rejects_nan_inf_bool_steps() -> None:
    """validate_crease_pattern_physics must reject NaN/Inf/bool crease coordinates or fold angles."""
    bad_cases = [
        FoldStep(1, ((float("nan"), 0.0), (0.5, 1.0)), 180.0, True),
        FoldStep(1, ((float("inf"), 0.0), (0.5, 1.0)), 180.0, True),
        FoldStep(1, ((0.5, 0.0), (0.5, 1.0)), float("nan"), True),
        FoldStep(1, ((0.5, 0.0), (0.5, 1.0)), True, True),  # type: ignore[arg-type]
        FoldStep(1, ((np.bool_(True), 0.0), (0.5, 1.0)), 180.0, True),  # type: ignore[arg-type]
    ]
    for st in bad_cases:
        res = validate_crease_pattern_physics([st])
        assert res.flat_foldable_ok is False
        assert len(res.reasons) >= 1


def test_iss741_hit4_format_benchmark_subtitle_and_simulate_batch_bool_guards() -> None:
    """_format_benchmark_subtitle rejects NaN/Inf/bool/None; simulate_batch rejects bool/np.bool_ dt/duration_s."""
    # None cand_data must not raise AttributeError
    sub_none = _format_benchmark_subtitle("cid", None)
    assert "複合滑空スコア: N/A" in sub_none
    assert "6DoF滞空時間: N/A" in sub_none
    assert "飛行距離: N/A" in sub_none

    # NaN / Inf / bool / np.bool_ must all render as N/A
    sub_bad = _format_benchmark_subtitle(
        "cid",
        {
            "benchmark": {
                "composite_score": float("nan"),
                "mid_speed": {"flight_time_s": True, "distance_m": np.bool_(True)},
            }
        },
    )
    assert "nan" not in sub_bad.lower()
    assert "1.0000" not in sub_bad
    assert "1.00s" not in sub_bad
    assert "1.00m" not in sub_bad
    assert "複合滑空スコア: N/A" in sub_bad
    assert "6DoF滞空時間: N/A" in sub_bad
    assert "飛行距離: N/A" in sub_bad

    sub_inf = _format_benchmark_subtitle("cid", {"composite_score": float("inf")})
    assert "inf" not in sub_inf.lower()
    assert "複合滑空スコア: N/A" in sub_inf

    # simulate_batch must reject bool / np.bool_ for dt and duration_s
    sim = LightweightFlight6DoF(device="cpu")
    polar = VLMPolar(
        cl0=0.05, cl_alpha=2.2, cm0=0.01, cm_alpha=-0.25,
        cd0=0.025, induced_k=0.45, cl_max=0.9, stall_alpha_deg=15.0,
        panel_count=32, ref_area_m2=0.025, ref_chord_m=0.18, ref_span_m=0.14,
        static_margin_norm=0.38, dihedral_deg=4.0, elevon_deg=2.0, ref_speed_mps=8.0,
        valid=True,
    )
    for bad_dt in (True, np.bool_(True)):
        with pytest.raises(ValueError):
            sim.simulate_batch([polar], [0.006], [8.0], dt=bad_dt)  # type: ignore[arg-type]
    for bad_dur in (True, np.bool_(True)):
        with pytest.raises(ValueError):
            sim.simulate_batch([polar], [0.006], [8.0], duration_s=bad_dur)  # type: ignore[arg-type]
