"""Regression tests for ISS-101 / ISS-02: strict uncut A4 sheet 3D continuity (zero elevon slit)."""

from __future__ import annotations

import copy
import math
import time

from milcy.aero.vlm import VLMSolver
from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter, check_uncut_continuity, extract_airframe_geometry
from milcy.origami.genome import adjacent_panel_pairs


def test_iss101_fold5_and_fold6_zero_non_slit_tearing() -> None:
    """5th/6th nose folds must preserve uncut 3D continuity (0.0mm gap) and shift CG forward."""
    adapter = OrigamiAdapter()
    cgs: dict[int, float] = {}
    for fc in (4, 5, 6):
        cfg_clean = ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=fc, nose_length_ratio=0.35, nose_ballast_g=0.0),
            wing=ParametricWingSpec(has_winglet=False, elevon_left_deg=0.0, elevon_right_deg=0.0),
        )
        cand = adapter.compile_candidate(cfg_clean, candidate_id=f"iss101-fc{fc}-clean")
        if fc <= 5:
            assert cand.metadata["tier0_valid"] is True
        else:
            assert cand.metadata["tier0_valid"] is False
            assert cand.geometry is not None and cand.geometry.thickness_limit_ok is False
        assert cand.geometry is not None
        cgs[fc] = cand.geometry.cg_m[0]
        folded = cand._folded_cache[1]  # type: ignore[attr-defined]
        ok_strict, worst_strict, viols_strict = check_uncut_continuity(
            folded.pattern, allow_elevon_slit=False
        )
        assert ok_strict, f"fc={fc} strict continuity failed: {viols_strict}"
        assert worst_strict < 1.0e-4, f"fc={fc} unexpected 3D gap: {worst_strict * 1000.0:.3f}mm"
        if fc >= 5:
            assert any(f.group == "nose_rf_l" for f in folded.faces)
            assert any(f.group == "nose_rf_r" for f in folded.faces)
        if fc >= 6:
            assert any(f.group == "nose_tuck_l" for f in folded.faces)
            assert any(f.group == "nose_tuck_r" for f in folded.faces)

    assert cgs[5] > cgs[4] + 0.001
    assert cgs[6] > cgs[5]


def test_iss02_uncut_diagonal_elevon_and_swept_winglet_zero_gap_and_monotonic_cm0() -> None:
    """ISS-02: Diagonal elevon + swept winglet must achieve 0.000mm gap (allow_elevon_slit=False) and monotonic VLM cm0."""
    adapter = OrigamiAdapter()
    vlm = VLMSolver(device="cpu")

    for has_wl in (False, True):
        cm0_vals: list[float] = []
        for elev_deg in (-15.0, -6.0, -2.0, 0.0, 2.0, 6.0, 15.0):
            cfg = ParametricOrigamiConfig(
                wing=ParametricWingSpec(
                    has_winglet=has_wl,
                    elevon_left_deg=elev_deg,
                    elevon_right_deg=elev_deg,
                ),
            )
            cand = adapter.compile_candidate(cfg, candidate_id=f"iss02-wl{int(has_wl)}-el{elev_deg}")
            assert cand.geometry is not None
            assert cand.metadata["tier0_valid"] is True, (
                f"wl={has_wl} el={elev_deg} failed Tier 0: {cand.metadata.get('tier0_reasons')}"
            )
            folded = cand._folded_cache[1]  # type: ignore[attr-defined]
            ok_def, worst_def, viols_def = check_uncut_continuity(folded.pattern)
            assert ok_def, f"default strict continuity failed: {viols_def}"
            assert worst_def < 1.0e-4, f"unexpected gap: {worst_def * 1000.0:.3f}mm"

            ok_strict, worst_strict, viols_strict = check_uncut_continuity(
                folded.pattern, allow_elevon_slit=False
            )
            assert ok_strict, f"wl={has_wl} el={elev_deg} strict continuity failed: {viols_strict}"
            assert worst_strict < 1.0e-4, f"wl={has_wl} el={elev_deg} gap={worst_strict * 1000.0:.3f}mm"

            geom = cand.geometry
            polar = vlm.evaluate_mesh(
                faces=folded.faces,
                cg_m=geom.cg_m,
                ref_area_m2=geom.planform_area_m2 or geom.wing_area_m2,
                ref_chord_m=geom.chord_m,
                ref_span_m=geom.wingspan_m,
                speed_mps=10.0,
                elevon_deg=0.0,
                dihedral_deg=float(cfg.wing.dihedral_deg),
            )
            assert polar.valid
            assert math.isfinite(polar.cm0) and math.isfinite(polar.cl0)
            cm0_vals.append(polar.cm0)

        # VLM pitch moment cm0 must increase monotonically with upward elevon deflection
        for i in range(len(cm0_vals) - 1):
            assert cm0_vals[i + 1] > cm0_vals[i], f"wl={has_wl} non-monotonic cm0: {cm0_vals}"

    # Asymmetric keel (crease_offset_u=0.48) and minimum span (wingspan_ratio=0.55)
    for has_wl in (False, True):
        for elev_deg in (-15.0, 0.0, 6.0, 15.0):
            cfg_ext = ParametricOrigamiConfig(
                keel=ParametricKeelSpec(crease_offset_u=0.48),
                wing=ParametricWingSpec(
                    wingspan_ratio=0.55,
                    has_winglet=has_wl,
                    elevon_left_deg=elev_deg,
                    elevon_right_deg=elev_deg,
                ),
            )
            cand_ext = adapter.compile_candidate(cfg_ext, candidate_id=f"iss02-ext-{int(has_wl)}-{elev_deg}")
            folded_ext = cand_ext._folded_cache[1]  # type: ignore[attr-defined]
            ok_ext, worst_ext, viols_ext = check_uncut_continuity(
                folded_ext.pattern, allow_elevon_slit=False
            )
            assert ok_ext, f"extreme wl={has_wl} el={elev_deg} failed: {viols_ext}"
            assert worst_ext < 1.0e-4


def test_iss101_check_uncut_continuity_detects_tear_and_runs_fast() -> None:
    """O(|E_links|) continuity check must reject any torn/slit mesh in Tier 0 (including elevons) in < 5ms."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(elevon_left_deg=6.0, elevon_right_deg=6.0)),
        candidate_id="iss101-perf",
    )
    folded = cand._folded_cache[1]  # type: ignore[attr-defined]
    adj = adjacent_panel_pairs(folded.pattern)

    t0 = time.perf_counter()
    for _ in range(20):
        ok, _, _ = check_uncut_continuity(folded.pattern, adjacency=adj, allow_elevon_slit=False)
        assert ok is True
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
    assert avg_ms < 5.0, f"check_uncut_continuity too slow: {avg_ms:.2f}ms"

    # Perturb wing_l and elevon_l translations by 5mm to simulate an injected physical slit/tear
    for grp in ("wing_l", "elevon_l"):
        torn = copy.deepcopy(folded)
        target = next(f for f in torn.pattern.faces if f.group == grp)
        tx, ty, tz = target.trans
        target.trans = (tx + 0.005, ty, tz)
        target.poly3d = [(p[0] + 0.005, p[1], p[2]) for p in target.poly3d]

        ok_torn, worst_torn, viols_torn = check_uncut_continuity(
            torn.pattern, adjacency=adj, allow_elevon_slit=False
        )
        assert ok_torn is False, f"Injected tear on {grp} must be rejected"
        assert worst_torn >= 0.004
        assert len(viols_torn) > 0

        geom_torn = extract_airframe_geometry(torn, step_count=cand.step_count)
        assert geom_torn.fold_valid is False
