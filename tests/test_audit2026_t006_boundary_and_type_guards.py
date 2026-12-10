"""Regression tests for Audit 2026 T006: trim bounds, CLI null YAML/feasibility, grid ranges, calibration & bool guards."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from milcy.cfd.calibration import CFDCalibrationProfile, load_calibration_profile
from milcy.cli import _bootstrap_random_population, run_pipeline
from milcy.interfaces import (
    EvaluationMetric,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter
from milcy.search.grid import MAPElitesGridArchive
from milcy.trim.nelder_mead import NelderMeadTrimOptimizer, estimate_analytical_trim_elevon_deg


def test_t006_nelder_mead_defaults_and_nonfinite_tier0_fail() -> None:
    opt = NelderMeadTrimOptimizer(max_iter=1, max_restarts=0)
    assert opt.elevon_bounds == (-4.0, 8.0)
    assert opt.dihedral_bounds == (0.0, 8.0)

    ce, cd, pen = opt._project(float("nan"), float("inf"))
    assert math.isfinite(ce) and math.isfinite(cd) and math.isfinite(pen)
    assert -4.0 <= ce <= 8.0 and 0.0 <= cd <= 8.0

    # Tier-0 failure (bad paper_gsm) with (nan, inf) must return clamped finite point and finite cost
    adapter = OrigamiAdapter()
    bad_cand = adapter.compile_candidate(
        ParametricOrigamiConfig(paper_gsm=10.0),
        candidate_id="t006-bad-gsm",
        include_macro=False,
    )
    cost, pt, _ = opt._evaluate_point(float("nan"), float("inf"), bad_cand)
    assert math.isfinite(cost)
    assert math.isfinite(pt[0]) and math.isfinite(pt[1])
    assert -4.0 <= pt[0] <= 8.0 and 0.0 <= pt[1] <= 8.0


def test_t006_estimate_analytical_trim_rejects_bad_mass_and_speed() -> None:
    polar = SimpleNamespace(ref_area_m2=0.02, cl_alpha=2.0, cl0=0.05, cl_max=0.9, cm0=-0.02, cm_alpha=-0.2)
    for bad_m in (0.0, -0.005, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            estimate_analytical_trim_elevon_deg(polar, mass_kg=bad_m, speed_mps=8.0)
    for bad_v in (0.0, -5.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            estimate_analytical_trim_elevon_deg(polar, mass_kg=0.005, speed_mps=bad_v)
    val = estimate_analytical_trim_elevon_deg(polar, mass_kg=0.005, speed_mps=8.0)
    assert math.isfinite(val) and -4.0 <= val <= 8.0


def test_t006_cli_bootstrap_passes_feasible_flag_and_null_yaml(tmp_path: Path) -> None:
    observed: list[bool] = []

    class FakeSurrogate:
        def observe(self, cfg, score, feasible=True):
            observed.append(bool(feasible))

    class FakeArchive:
        def __init__(self) -> None:
            self.cells = {}

        def add_candidate(self, cand) -> None:
            self.cells[cand.candidate_id] = cand

    class FakeBench:
        def __init__(self) -> None:
            self._n = 0

        def evaluate_candidate(self, cand):
            self._n += 1
            valid = (self._n % 2) == 0
            return SimpleNamespace(valid=valid, composite_score=0.5 if valid else 0.0)

    import random

    engine = SimpleNamespace(
        rng=random.Random(0),
        adapter=OrigamiAdapter(),
        benchmark=FakeBench(),
        surrogate=FakeSurrogate(),
        archive=FakeArchive(),
        num_islands=2,
        _update_island=lambda idx, cand: None,
    )
    _bootstrap_random_population(engine, count=2)
    assert len(observed) >= 2
    assert False in observed and True in observed

    # Null YAML sections must not crash
    yaml_path = tmp_path / "null_sections.yaml"
    yaml_path.write_text("map_elites:\nbenchmark:\ntrim:\nsurrogate:\n", encoding="utf-8")
    out_dir = tmp_path / "out"
    res = run_pipeline(
        iterations=0,
        seed=42,
        output_dir=str(out_dir),
        top_k=1,
        trim_iterations=0,
        bootstrap_count=1,
        mcts_iterations=2,
        config_path=str(yaml_path),
        use_mcts=False,
        use_trim=False,
    )
    assert isinstance(res, dict)


def test_t006_grid_rejects_nonpositive_bins_and_reversed_ranges() -> None:
    for bad_bins in ((0, 6, 6), (-1, 6, 6), (6, 6, 0), (True, 6, 6)):
        with pytest.raises(ValueError, match="bins"):
            MAPElitesGridArchive(bins=bad_bins)  # type: ignore[arg-type]
    for bad_ranges in (
        ((0.24, 0.14), (0.10, 0.65), (0.62, 1.25)),
        ((0.14, 0.14), (0.10, 0.65), (0.62, 1.25)),
        ((float("nan"), 0.24), (0.10, 0.65), (0.62, 1.25)),
    ):
        with pytest.raises(ValueError, match="range"):
            MAPElitesGridArchive(ranges=bad_ranges)


def test_t006_calibration_missing_explicit_path_and_from_dict_validation() -> None:
    with pytest.raises(FileNotFoundError):
        load_calibration_profile(Path("/tmp/no_such_cal_file_999.json"))

    # Default path=None still works
    prof = load_calibration_profile(None)
    assert isinstance(prof, CFDCalibrationProfile)

    for bad_payload in (
        {"cd0_form_offset": True},
        {"polhamus_kv": float("nan")},
        {"oswald_efficiency_cap": float("inf")},
        {"cd0_layer_drag": "0.001"},
        {"version": 123},
    ):
        with pytest.raises(ValueError):
            CFDCalibrationProfile.from_dict(bad_payload)


def test_t006_interfaces_reject_bool_numerics() -> None:
    m = EvaluationMetric(
        flight_time_s=2.0,
        distance_m=10.0,
        max_altitude_m=1.6,
        max_ld_ratio=5.0,
        steady_glide_fraction=0.8,
        stability=0.8,
        speed_mps=True,  # type: ignore[arg-type]
        landed=True,
        crashed=False,
        diverged=False,
        status="landed",
    )
    assert m.deterministic_score == 0.0

    for bad_dict in (
        {"paper_gsm": True},
        {"grain_angle_deg": False},
        {"nose": {"fold_count": True}},
        {"nose": {"fold_angles_deg": [180.0, True]}},
        {"keel": {"keel_depth_ratio": False}},
        {"wing": {"dihedral_deg": True}},
    ):
        with pytest.raises(ValueError):
            ParametricOrigamiConfig.from_dict(bad_dict)

    # Legitimate bool fields remain accepted
    ok_cfg = ParametricOrigamiConfig.from_dict({"wing": {"has_winglet": False}, "keel": {"has_lock_fold": True}})
    assert ok_cfg.wing.has_winglet is False
    assert ok_cfg.keel.has_lock_fold is True
