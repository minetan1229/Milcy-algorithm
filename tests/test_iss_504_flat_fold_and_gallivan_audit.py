"""Regression tests for ISS-504: flat-fold audit triple blind spots and exact Gallivan thickness bound."""

from __future__ import annotations

import math

import pytest

from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from milcy.origami.compiler import (
    ParametricOrigamiCompiler,
    gallivan_min_fold_length_m,
    paper_thickness_m,
    validate_crease_pattern_physics,
)
from milcy.origami.genome import FoldStep


@pytest.mark.parametrize("ang", [180.0, 169.9999, 155.0, 150.0])
def test_near_flat_fold_angle_cannot_bypass_kawasaki_maekawa(ang: float) -> None:
    """CHAOS-2 / GEO-3: 169.9999 deg (or any |angle| >= 150 deg) must NOT bypass flat-foldability audit."""
    steps = [
        FoldStep(1, ((0.5, 0.0), (0.5, 1.0)), ang, mountain=True),
        FoldStep(2, ((0.0, 0.5), (0.5, 0.5)), ang, mountain=True),
        FoldStep(3, ((0.2, 0.2), (0.8, 0.8)), ang, mountain=True),
    ]
    res = validate_crease_pattern_physics(steps)
    assert res.flat_foldable_ok is False
    assert res.maekawa_violations >= 3


@pytest.mark.parametrize("grp", [("body_l",), ("body_r",), ("custom_panel",)])
def test_group_attached_isolated_slit_rejected(grp: tuple[str, ...]) -> None:
    """GEO-3 / REAL-6: Degree-1 interior slits with s.group set must be rejected (no s.group exemption)."""
    slit_grp = [
        FoldStep(1, ((0.5, 0.0), (0.5, 1.0)), 180.0, set_group_pair=("body_l", "body_r"), mountain=True),
        FoldStep(2, ((0.1, 0.5), (0.35, 0.5)), 180.0, group=grp, set_group="slit", mountain=True),
    ]
    res = validate_crease_pattern_physics(slit_grp, nose_fold_count=1, nose_length_ratio=0.5)
    assert res.flat_foldable_ok is False
    assert res.maekawa_violations >= 2


def test_25d_replay_exception_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """ENG-7: Any exception during 2.5D kernel replay must fail closed (flat_foldable_ok=False), never pass silently."""
    import milcy.origami.kernel_25d as k25d

    def _boom(*args: object, **kwargs: object) -> object:
        raise RuntimeError("injected 2.5D replay fault")

    monkeypatch.setattr(k25d.Sequential2DOrigamiKernel, "clip_polygon", _boom)
    cfg = ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=4, nose_length_ratio=0.35))
    steps = ParametricOrigamiCompiler().compile_steps(cfg)
    res = validate_crease_pattern_physics(steps, paper_gsm=100.0, nose_fold_count=4, nose_length_ratio=0.35)
    assert res.flat_foldable_ok is False
    assert res.maekawa_violations >= 1
    assert any("fail-closed" in r for r in res.reasons)


def test_gallivan_fc6_100gsm_rejected_without_fc5_cap_while_fc3_to_fc5_pass() -> None:
    """GEO-7 / REAL-3: fold_count=6 at 100 gsm must use true L_min(6)=280.4mm and fail thickness_limit_ok / Tier 0."""
    adapter = OrigamiAdapter()
    comp = ParametricOrigamiCompiler()

    for fc in (3, 4, 5):
        cfg = ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=fc, nose_length_ratio=0.35))
        steps = comp.compile_steps(cfg)
        res = validate_crease_pattern_physics(steps, paper_gsm=100.0, nose_fold_count=fc, nose_length_ratio=0.35)
        expected_req = gallivan_min_fold_length_m(paper_thickness_m(100.0), fc)
        assert math.isclose(res.required_length_m, expected_req, rel_tol=1e-9)
        assert res.thickness_limit_ok is True
        assert res.flat_foldable_ok is True
        cand = adapter.compile_candidate(cfg, candidate_id=f"iss504-fc{fc}")
        ok, reasons = validate_tier0(cand)
        assert ok is True, f"fc={fc} unexpectedly failed Tier 0: {reasons}"

    # fold_count=6 at 100 gsm (ratio=0.35 or 0.45): true L_min(6) = 280.39 mm > available_len -> MUST fail
    for ratio in (0.35, 0.45):
        cfg6 = ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=6, nose_length_ratio=ratio),
            paper_gsm=100.0,
        )
        steps6 = comp.compile_steps(cfg6)
        res6 = validate_crease_pattern_physics(steps6, paper_gsm=100.0, nose_fold_count=6, nose_length_ratio=ratio)
        expected_l6 = gallivan_min_fold_length_m(paper_thickness_m(100.0), 6)
        assert math.isclose(res6.required_length_m, expected_l6, rel_tol=1e-9)
        assert res6.required_length_m * 1000.0 > 280.0
        assert res6.thickness_limit_ok is False

        cand6 = adapter.compile_candidate(cfg6, candidate_id=f"iss504-fc6-r{ratio}")
        ok6, reasons6 = validate_tier0(cand6)
        assert ok6 is False
        assert any("Gallivan" in r for r in reasons6)

    # Thin paper (50 gsm, t=0.0625mm) with long nose (ratio=0.50 -> 148.5mm >= 140.2mm) satisfies Gallivan L_min(6)
    cfg6_thin = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=6, nose_length_ratio=0.50),
        paper_gsm=50.0,
    )
    res6_thin = validate_crease_pattern_physics(
        comp.compile_steps(cfg6_thin), paper_gsm=50.0, nose_fold_count=6, nose_length_ratio=0.50
    )
    assert res6_thin.thickness_limit_ok is True
