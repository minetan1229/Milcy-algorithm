"""Regression tests for ISS-06: numerical/input sanitization and boundary glitch closure."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from milcy.aero.aeroelastic import orthotropic_spanwise_modulus
from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.cfd.stl_export import export_faces_to_stl
from milcy.cli import run_pipeline
from milcy.interfaces import (
    EvaluationMetric,
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from milcy.origami.layout import _clamp, compute_origami_layout_params
from milcy.search.grid import MAPElitesGridArchive
from milcy.trim.nelder_mead import NelderMeadTrimOptimizer


def test_iss06_layout_clamp_and_tier0_reject_nonfinite_inputs() -> None:
    """NaN/inf must never silently clamp to upper bound hi; Tier 0 must reject all non-finite config fields."""
    assert math.isclose(_clamp(float("nan"), 0.48, 0.52), 0.50, abs_tol=1.0e-12)
    assert math.isclose(_clamp(float("inf"), 0.40, 0.85), 0.625, abs_tol=1.0e-12)
    assert math.isclose(_clamp(float("-inf"), 0.40, 0.85), 0.625, abs_tol=1.0e-12)

    cfg_nan = ParametricOrigamiConfig(
        keel=ParametricKeelSpec(crease_offset_u=float("nan")),
        nose=ParametricNoseSpec(taper_ratio=float("nan")),
    )
    layout = compute_origami_layout_params(cfg_nan)
    assert math.isclose(layout.keel_offset_u, 0.50, abs_tol=1.0e-12)
    assert math.isclose(layout.taper, 0.625, abs_tol=1.0e-12)

    adapter = OrigamiAdapter()
    cand_nan = adapter.compile_candidate(cfg_nan, candidate_id="iss06-nan-cfg")
    ok, reasons = validate_tier0(cand_nan)
    assert ok is False
    assert any("crease_offset_u" in r for r in reasons)
    assert any("taper_ratio" in r for r in reasons)

    # grain_angle_deg = inf rejected by both Tier 0 and orthotropic_spanwise_modulus
    cfg_inf_grain = ParametricOrigamiConfig(grain_angle_deg=float("inf"))
    cand_inf = adapter.compile_candidate(cfg_inf_grain, candidate_id="iss06-inf-grain")
    ok_g, reasons_g = validate_tier0(cand_inf)
    assert ok_g is False
    assert any("grain_angle_deg" in r for r in reasons_g)
    with pytest.raises(ValueError, match="Non-finite grain_angle_deg"):
        orthotropic_spanwise_modulus(4.5e9, 1.8, float("inf"))


def test_iss06_evaluation_metric_whitelist_and_physical_bounds() -> None:
    """Unknown statuses and negative speed/altitude/bounce inputs must score 0.0."""
    base_kwargs = dict(
        speed_mps=8.0,
        flight_time_s=3.0,
        max_ld_ratio=8.0,
        steady_glide_fraction=0.8,
        stability=0.9,
        distance_m=15.0,
        max_altitude_m=2.0,
        landed=True,
        crashed=False,
        diverged=False,
        status="landed",
        bounce_count=0,
        launch_altitude_m=1.5,
    )
    assert EvaluationMetric(**base_kwargs).deterministic_score > 0.0
    assert EvaluationMetric(**{**base_kwargs, "status": "timeout"}).deterministic_score > 0.0

    for bad_overrides in (
        {"status": "completely_broken_status"},
        {"status": ""},
        {"speed_mps": 0.0},
        {"speed_mps": -5.0},
        {"launch_altitude_m": -1.0},
        {"bounce_count": -2},
        {"distance_m": -1.0},
        {"flight_time_s": -1.0},
    ):
        metric = EvaluationMetric(**{**base_kwargs, **bad_overrides})
        assert metric.deterministic_score == 0.0, f"Expected 0.0 for {bad_overrides}"


def test_iss06_stl_export_rejects_nonfinite_or_nonpositive_thickness(tmp_path: Path) -> None:
    """export_faces_to_stl must raise ValueError on non-finite or <= 0 thickness_m / nose_thickness_m."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss06-stl")
    folded = getattr(cand, "_folded_cache")[1]

    for bad_t in (0.0, -0.001, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="thickness_m"):
            export_faces_to_stl(folded.faces, tmp_path / "bad_t.stl", thickness_m=bad_t)
        with pytest.raises(ValueError, match="nose_thickness_m"):
            export_faces_to_stl(folded.faces, tmp_path / "bad_nt.stl", thickness_m=0.0012, nose_thickness_m=bad_t)


def test_iss06_flight_6dof_rejects_invalid_dt_and_duration() -> None:
    """simulate_batch must raise ValueError for dt <= 0 / non-finite or duration_s <= 0 / non-finite."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss06-6dof")
    pol = bench.build_polar(cand, speed_mps=8.0)
    sim = LightweightFlight6DoF(device="cpu")

    for bad_dt in (0.0, -0.002, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="dt"):
            sim.simulate_batch([pol], [0.005], [8.0], dt=bad_dt)
    for bad_dur in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="duration_s"):
            sim.simulate_batch([pol], [0.005], [8.0], duration_s=bad_dur)


def test_iss06_grid_and_cli_reject_invalid_bins(tmp_path: Path) -> None:
    """MAPElitesGridArchive and CLI run_pipeline must raise ValueError on malformed or non-positive bins."""
    for bad_bins in ((0, 6, 6), (-1, 6, 6), (6, 6), (6, 6, 6, 6)):
        with pytest.raises(ValueError, match="bins"):
            MAPElitesGridArchive(bins=bad_bins)  # type: ignore[arg-type]

    bad_yaml = tmp_path / "bad_bins.yaml"
    bad_yaml.write_text("map_elites:\n  bins: [6, 6]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="map_elites.bins"):
        run_pipeline(output_dir=str(tmp_path / "out"), iterations=1, config_path=str(bad_yaml))

    bad_yaml_zero = tmp_path / "bad_bins_zero.yaml"
    bad_yaml_zero.write_text("map_elites:\n  bins: [0, 6, 6]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="map_elites.bins"):
        run_pipeline(output_dir=str(tmp_path / "out2"), iterations=1, config_path=str(bad_yaml_zero))


def test_iss06_trim_syncs_or_clears_tier0_grip_cache() -> None:
    """After NelderMeadTrimOptimizer updates candidate.config, _tier0_grip_cache must match new config or be absent."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    cfg = ParametricOrigamiConfig(
        wing=ParametricWingSpec(dihedral_deg=1.0, elevon_left_deg=0.0, elevon_right_deg=0.0),
    )
    cand = adapter.compile_candidate(cfg, candidate_id="iss06-trim-cache")
    bench.evaluate_candidate(cand)
    old_cfg = cand.config
    # Inject a stale _tier0_grip_cache sentinel to confirm trim syncs/clears it
    setattr(cand, "_tier0_grip_cache", (old_cfg, cand.raw_genome, cand.geometry, 0, 999))

    opt = NelderMeadTrimOptimizer(adapter=adapter, benchmark=bench, max_iter=4)
    opt.optimize_trim(cand)
    gc = getattr(cand, "_tier0_grip_cache", None)
    if gc is not None:
        assert gc[0] == cand.config
        assert gc[4] == int(cand.geometry.penetrations)  # type: ignore[union-attr]


def test_iss09_nonfinite_fold_angle_rejected_and_diverse_sampling_survival() -> None:
    """Non-finite fold_angle_deg must fail flat-foldability audit; sample_diverse_config fc=4,5 must survive."""
    import random
    from milcy.origami.compiler import validate_crease_pattern_physics
    from milcy.origami.genome import FoldStep
    from milcy.search.mutation import mutate_parametric_config, sample_diverse_config

    bad_step = FoldStep(step_index=0, crease_line=((0.5, 0.0), (0.5, 1.0)), fold_angle_deg=float("nan"), mountain=True)
    res_nan = validate_crease_pattern_physics([bad_step], nose_fold_count=3, nose_length_ratio=0.35)
    assert res_nan.flat_foldable_ok is False
    assert res_nan.maekawa_violations >= 1

    rng = random.Random(42)
    adapter = OrigamiAdapter()
    ok_45 = 0
    tot_45 = 0
    for i in range(120):
        cfg = sample_diverse_config(rng)
        if cfg.nose.fold_count in (4, 5):
            tot_45 += 1
            cand = adapter.compile_candidate(cfg, candidate_id=f"iss09-s-{i}", include_macro=False)
            if cand.metadata.get("tier0_valid"):
                ok_45 += 1
    assert tot_45 > 0 and (ok_45 / tot_45) >= 0.35

    mut_cfg = mutate_parametric_config(
        ParametricOrigamiConfig(keel=ParametricKeelSpec(keel_depth_ratio=0.155)),
        mutation_rate=1.0,
        rng=rng,
    )
    assert 0.06 <= mut_cfg.keel.keel_depth_ratio <= 0.16
