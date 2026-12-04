"""Regression tests for first-principles physics, geometry, CFD, trim, and pipeline audit fixes."""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np

from milcy.aero.aeroelastic import elastica_cantilever_tip
from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.cfd.stl_export import export_faces_to_stl
from milcy.interfaces import (
    EvaluationMetric,
    FlightBenchmarkResult,
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter
from milcy.search.grid import MAPElitesGridArchive
from milcy.search.mutation import crossover_parametric_config, mutate_parametric_config
from milcy.search.surrogate import RBFSurrogateModel, extract_config_features
from milcy.trim.nelder_mead import NelderMeadTrimOptimizer


def test_p0_2_symmetric_x_crossing_elevons_rejected_by_tier0() -> None:
    """Symmetric X-crossing elevons across z=0 at dihedral >= 6 deg must be caught by Tier 0."""
    adapter = OrigamiAdapter()
    for dih in (6.0, 10.0, 15.0):
        cfg = ParametricOrigamiConfig(
            wing=ParametricWingSpec(
                dihedral_deg=dih,
                elevon_left_deg=12.0,
                elevon_right_deg=12.0,
                has_winglet=False,
            )
        )
        cand = adapter.compile_candidate(cfg)
        ok, reasons = adapter.validate_tier0(cand)
        assert not ok, f"Expected Tier 0 rejection for X-crossing at dihedral={dih}"
        assert any("intersection" in r.lower() or "penetration" in r.lower() for r in reasons)


def test_p0_3_elevon_does_not_cut_winglet() -> None:
    """Elevon fold must not rotate winglet faces or cause winglet self-penetration."""
    adapter = OrigamiAdapter()
    for el in (2.0, 6.0, 10.0):
        cfg = ParametricOrigamiConfig(
            wing=ParametricWingSpec(
                dihedral_deg=0.0,
                elevon_left_deg=el,
                elevon_right_deg=el,
                has_winglet=True,
                winglet_angle_deg=45.0,
            )
        )
        cand = adapter.compile_candidate(cfg)
        ok, reasons = adapter.validate_tier0(cand)
        assert ok, f"Unexpected Tier 0 failure for dihedral=0, elevon={el}: {reasons}"


def test_p1_8_six_fold_nose_tuck_no_self_penetration() -> None:
    """6-fold nose_tuck_l/r must preserve UV crease direction and stay inside the keel."""
    adapter = OrigamiAdapter()
    for nl in (0.22, 0.35, 0.55):
        for tp in (0.45, 0.65, 0.85):
            cfg = ParametricOrigamiConfig(
                nose=ParametricNoseSpec(fold_count=6, nose_length_ratio=nl, taper_ratio=tp)
            )
            cand = adapter.compile_candidate(cfg)
            _, reasons = adapter.validate_tier0(cand)
            pen_reasons = [r for r in reasons if "intersection" in r.lower() or "penetration" in r.lower()]
            assert not pen_reasons, f"Self-penetration at fc=6 nl={nl} tp={tp}: {pen_reasons}"


def test_p1_9_asymmetric_keel_crease_offset_passes_tier0() -> None:
    """Valid crease_offset_u != 0.5 must satisfy Kawasaki/Maekawa flat-foldability and zero penetration."""
    adapter = OrigamiAdapter()
    cg_zs = []
    for cu in (0.48, 0.49, 0.50, 0.51, 0.52):
        cfg = ParametricOrigamiConfig(keel=ParametricKeelSpec(crease_offset_u=cu))
        cand = adapter.compile_candidate(cfg)
        ok, reasons = adapter.validate_tier0(cand)
        assert ok, f"Tier 0 failed for crease_offset_u={cu}: {reasons}"
        assert cand.geometry is not None
        cg_zs.append(cand.geometry.cg_m[2])
    assert abs(cg_zs[2]) < 1.0e-6
    assert cg_zs[0] < cg_zs[1] < cg_zs[2] < cg_zs[3] < cg_zs[4]


def test_p1_1_dead_load_elastica_monotonic_high_load() -> None:
    """Dead-load cantilever elastica must stay on the monotonic fundamental branch up to lambda=1000."""
    prev_y = -1.0
    for lam in (1.0, 10.0, 50.0, 100.0, 150.0, 200.0, 500.0, 1000.0):
        z, y, th = elastica_cantilever_tip(
            semispan_m=1.0,
            uniform_line_load_npm=lam,
            ei_nm2=1.0,
            n_steps=120,
            follower_load=False,
        )
        assert math.isfinite(z) and math.isfinite(y) and math.isfinite(th)
        assert y > prev_y, f"Non-monotonic dead-load elastica at lambda={lam}: {y} <= {prev_y}"
        assert 0.0 <= th <= 0.5 * math.pi + 1.0e-6
        prev_y = y


def test_p1_2_axis_aligned_coplanar_stl_sheets_cluster_and_separate(tmp_path: Path) -> None:
    """Overlapping axis-aligned coplanar sheets (y=0) must cluster and separate along normal."""
    from types import SimpleNamespace

    poly = [(0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.1, 0.0, 0.1), (0.0, 0.0, 0.1)]
    f1 = SimpleNamespace(fid=1, poly3d=poly, normal=(0.0, 1.0, 0.0), group="wing_l")
    f2 = SimpleNamespace(fid=2, poly3d=poly, normal=(0.0, 1.0, 0.0), group="wing_l")
    out_stl = tmp_path / "stacked_flat.stl"
    export_faces_to_stl([f1, f2], out_stl, thickness_m=0.002)
    ys = [
        float(line.split()[2])
        for line in out_stl.read_text(encoding="utf-8").splitlines()
        if line.strip().startswith("vertex ")
    ]
    assert (max(ys) - min(ys)) > 0.0038


def test_p1_4_and_p1_5_nelder_mead_high_fidelity_consistency() -> None:
    """Unimproved high_fidelity trim must not mix fidelities or report fake improvement."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, dt=0.002, device="cpu", perturbation_weight=0.0)
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(nose_ballast_g=1.0),
        wing=ParametricWingSpec(elevon_left_deg=2.0, elevon_right_deg=2.0, dihedral_deg=3.5),
    )
    cand = adapter.compile_candidate(cfg)
    ok, _ = adapter.validate_tier0(cand)
    assert ok
    # Inject artificially inflated Stage 2 (10x5) score so high_fidelity (12x6) cannot beat orig_score
    fake_m = EvaluationMetric(
        speed_mps=6.0,
        flight_time_s=5.0,
        max_ld_ratio=10.0,
        steady_glide_fraction=0.9,
        stability=0.9,
        distance_m=20.0,
        max_altitude_m=1.5,
        landed=True,
        crashed=False,
        diverged=False,
        status="landed",
    )
    cand.benchmark = FlightBenchmarkResult(low_speed=fake_m, mid_speed=fake_m, composite_score=99.0, valid=True)
    cand.metadata.pop("vlm_polar", None)

    trimmer = NelderMeadTrimOptimizer(
        adapter=adapter,
        benchmark=bench,
        max_iter=2,
        elevon_bounds=(2.0, 2.0),
        dihedral_bounds=(3.5, 3.5),
        high_fidelity=True,
        n_span=12,
        n_chord=6,
    )
    res = trimmer.optimize_trim(cand)
    assert abs(res.optimized_score - res.initial_score) < 1.0e-9
    assert res.optimized_score < 50.0
    assert cand.metadata.get("vlm_polar", {}).get("high_fidelity_lattice") == "12x6"


def test_p1_7_grid_rejects_failed_status_and_purges_peak_score() -> None:
    """Archive must reject status='failed'/'error' even if crashed=False, and purge _cell_peak_score."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig()
    cand = adapter.compile_candidate(cfg)
    ok, _ = adapter.validate_tier0(cand)
    assert ok
    assert cand.geometry is not None
    cand.descriptor = cand.geometry.compute_behavior_descriptor(stability=0.25)

    ok_m = EvaluationMetric(
        speed_mps=10.0,
        flight_time_s=3.0,
        max_ld_ratio=8.0,
        steady_glide_fraction=0.8,
        stability=0.8,
        distance_m=15.0,
        max_altitude_m=1.5,
        landed=True,
        crashed=False,
        diverged=False,
        status="landed",
    )
    bad_m = EvaluationMetric(
        speed_mps=6.0,
        flight_time_s=0.0,
        max_ld_ratio=0.0,
        steady_glide_fraction=0.0,
        stability=0.0,
        distance_m=0.0,
        max_altitude_m=1.5,
        landed=False,
        crashed=False,
        diverged=False,
        status="failed",
    )
    cand.benchmark = FlightBenchmarkResult(low_speed=bad_m, mid_speed=ok_m, composite_score=1.5, valid=True)

    archive = MAPElitesGridArchive()
    assert not archive.add_candidate(cand)

    # Add valid candidate, then corrupt it and verify purge clears _cell_peak_score
    cand.benchmark = FlightBenchmarkResult(low_speed=ok_m, mid_speed=ok_m, composite_score=1.5, valid=True)
    assert archive.add_candidate(cand)
    assert len(archive._cell_peak_score) == 1
    cand.benchmark = FlightBenchmarkResult(low_speed=bad_m, mid_speed=ok_m, composite_score=1.5, valid=True)
    removed = archive.purge_invalid_elites()
    assert removed == 1
    assert len(archive._cell_peak_score) == 0


def test_p1_6_and_p1_11_surrogate_nan_guard_and_nose_length_domain() -> None:
    """Surrogate must not record NaN scores as feasible, must mask NaN queries, and must not saturate long noses."""
    surr = RBFSurrogateModel(min_samples=4)
    base = ParametricOrigamiConfig()
    surr.observe(base, float("nan"), feasible=True)
    assert surr.sample_count == 0
    assert surr._feas_ys[-1] == 0.0

    for i in range(6):
        c = ParametricOrigamiConfig(wing=ParametricWingSpec(elevon_left_deg=float(i), elevon_right_deg=float(i)))
        surr.observe(c, 1.0 + 0.1 * i, feasible=True)

    nan_cfg = ParametricOrigamiConfig(wing=ParametricWingSpec(dihedral_deg=float("nan")))
    mu, std = surr.predict([base, nan_cfg])
    pf = surr.predict_feasibility([base, nan_cfg])
    assert np.all(np.isfinite(mu)) and np.all(np.isfinite(std)) and np.all(np.isfinite(pf))
    assert pf[1] == 0.0

    # P1-11: nose_length_ratio in (0.42, 0.55] preserved by mutation/crossover and distinct in extended features
    c_a = ParametricOrigamiConfig(nose=ParametricNoseSpec(nose_length_ratio=0.50, taper_ratio=0.85))
    c_b = ParametricOrigamiConfig(nose=ParametricNoseSpec(nose_length_ratio=0.55, taper_ratio=0.85))
    f_a = extract_config_features(c_a, include_extended=True)
    f_b = extract_config_features(c_b, include_extended=True)
    assert f_a[2] < f_b[2] <= 1.01
    child = crossover_parametric_config(c_a, c_b, rng=random.Random(7))
    assert 0.50 <= child.nose.nose_length_ratio <= 0.55
    mut = mutate_parametric_config(c_b, rng=random.Random(7), mutation_rate=0.0)
    assert abs(mut.nose.nose_length_ratio - 0.55) < 1.0e-9
