"""Regression tests for ISS-101: uncut A4 sheet 3D continuity in nose/elevon folds."""

from __future__ import annotations

import copy
import time

from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter, check_uncut_continuity, extract_airframe_geometry
from milcy.origami.genome import adjacent_panel_pairs


def test_iss101_fold5_and_fold6_zero_non_slit_tearing() -> None:
    """5th/6th nose folds must preserve uncut 3D continuity (0.0mm non-slit gap) and shift CG forward."""
    adapter = OrigamiAdapter()
    cgs: dict[int, float] = {}
    for fc in (4, 5, 6):
        cfg_clean = ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=fc, nose_length_ratio=0.35, nose_ballast_g=1.2),
            wing=ParametricWingSpec(has_winglet=False, elevon_left_deg=0.0, elevon_right_deg=0.0),
        )
        cand = adapter.compile_candidate(cfg_clean, candidate_id=f"iss101-fc{fc}-clean")
        if fc <= 5:
            assert cand.metadata["tier0_valid"] is True
        else:
            assert cand.metadata["tier0_valid"] is False
            assert any("Gallivan" in r for r in cand.metadata["tier0_reasons"])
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


def test_iss101_elevon_inboard_of_winglet_eliminates_winglet_crease_tear() -> None:
    """Elevon must stay inboard of winglet with 0.0mm direct-link gap while tolerating elastic trim slit."""
    adapter = OrigamiAdapter()
    for elev_deg in (2.0, 6.0):
        cfg = ParametricOrigamiConfig(
            wing=ParametricWingSpec(has_winglet=True, elevon_left_deg=elev_deg, elevon_right_deg=elev_deg),
        )
        cand = adapter.compile_candidate(cfg, candidate_id=f"iss101-el-{elev_deg}")
        assert cand.metadata["tier0_valid"] is True
        folded = cand._folded_cache[1]  # type: ignore[attr-defined]
        ok, worst_gap, viols = check_uncut_continuity(folded.pattern, allow_elevon_slit=True)
        assert ok, f"elevon={elev_deg} continuity failed: {viols}"
        assert worst_gap < 1.0e-4

        # Elevon faces must not extend outboard of the winglet crease (no winglet-elevon overlap)
        el_max_z = max(abs(pt[2]) for f in folded.faces if f.group.startswith("elevon") for pt in f.poly3d)
        wl_min_z = min(abs(pt[2]) for f in folded.faces if f.group.startswith("winglet") for pt in f.poly3d)
        assert el_max_z <= wl_min_z + 1.0e-4

        # Strict uncut mode (allow_elevon_slit=False) must pass with < 0.1mm gap (ISS-502 continuous camber)
        ok_strict, worst_strict, viols_strict = check_uncut_continuity(folded.pattern, allow_elevon_slit=False)
        assert ok_strict, f"elevon={elev_deg} strict uncut continuity failed: {viols_strict}"
        assert worst_strict < 1.0e-4

        # Artificial 5mm tear on an elevon_l panel must be caught by strict continuity
        torn_el = copy.deepcopy(folded)
        el_face = next(f for f in torn_el.pattern.faces if f.group == "elevon_l")
        etx, ety, etz = el_face.trans
        el_face.trans = (etx, ety + 0.005, etz)
        el_face.poly3d = [(p[0], p[1] + 0.005, p[2]) for p in el_face.poly3d]
        ok_torn_el, worst_torn_el, _ = check_uncut_continuity(torn_el.pattern, allow_elevon_slit=False)
        assert not ok_torn_el
        assert worst_torn_el >= 0.004


def test_iss101_check_uncut_continuity_detects_tear_and_runs_fast() -> None:
    """O(|E_links|) continuity check must reject a torn mesh in Tier 0 and run in < 5ms."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss101-perf")
    folded = cand._folded_cache[1]  # type: ignore[attr-defined]
    adj = adjacent_panel_pairs(folded.pattern)

    t0 = time.perf_counter()
    for _ in range(20):
        ok, _, _ = check_uncut_continuity(folded.pattern, adjacency=adj)
        assert ok is True
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
    assert avg_ms < 5.0, f"check_uncut_continuity too slow: {avg_ms:.2f}ms"

    # Perturb a non-elevon face translation by 5mm to simulate a physical sheet tear
    torn = copy.deepcopy(folded)
    target = next(f for f in torn.pattern.faces if f.group == "wing_l")
    tx, ty, tz = target.trans
    target.trans = (tx + 0.005, ty, tz)
    target.poly3d = [(p[0] + 0.005, p[1], p[2]) for p in target.poly3d]

    ok_torn, worst_torn, viols_torn = check_uncut_continuity(torn.pattern, adjacency=adj)
    assert ok_torn is False
    assert worst_torn >= 0.004
    assert len(viols_torn) > 0

    geom_torn = extract_airframe_geometry(torn, step_count=cand.step_count)
    assert geom_torn.fold_valid is False
