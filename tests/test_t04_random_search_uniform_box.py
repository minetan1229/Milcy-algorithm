"""Regression tests for T-04 (SHA-01): uniform box sampling in random_search baseline."""

from __future__ import annotations

import numpy as np

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.eval.robustness import RobustnessEvaluator
from milcy.interfaces import ParametricOrigamiConfig
import tools.run_paper_benchmarks as rpb


def _capture_random_search_configs(monkeypatch, iterations: int = 500, seed: int = 42) -> list[ParametricOrigamiConfig]:
    sampled: list[ParametricOrigamiConfig] = []

    class _RecordingAdapter:
        def compile_candidate(self, cfg: ParametricOrigamiConfig, candidate_id: str = ""):
            sampled.append(cfg)
            return None

    monkeypatch.setattr(rpb, "OrigamiAdapter", _RecordingAdapter)
    monkeypatch.setattr(rpb, "validate_tier0", lambda cand: (False, ["recorded"]))

    rpb._run_random_search(
        iterations=iterations,
        seed=seed,
        eval_benchmark=None,  # type: ignore[arg-type]
        robustness_eval=None,  # type: ignore[arg-type]
    )
    return sampled


def test_t04_random_search_covers_full_declared_search_box(monkeypatch) -> None:
    """random_search must sample uniformly across the full declared parameter box, not collapse around default."""
    cfgs = _capture_random_search_configs(monkeypatch, iterations=600, seed=42)
    assert len(cfgs) == 600

    spans = np.array([c.wing.wingspan_ratio for c in cfgs])
    keels = np.array([c.keel.keel_depth_ratio for c in cfgs])
    winglets = np.array([c.wing.winglet_angle_deg for c in cfgs])
    tapers = np.array([c.nose.taper_ratio for c in cfgs])
    nose_lens = np.array([c.nose.nose_length_ratio for c in cfgs])
    dihedrals = np.array([c.wing.dihedral_deg for c in cfgs])
    elevons_l = np.array([c.wing.elevon_left_deg for c in cfgs])
    elevons_r = np.array([c.wing.elevon_right_deg for c in cfgs])
    fold_counts = {c.nose.fold_count for c in cfgs}
    has_winglets = {c.wing.has_winglet for c in cfgs}

    # Box bounds from milcy/search/mutation.py must be respected and covered (>85% span)
    for arr, lo, hi, name in [
        (spans, 0.55, 0.88, "wingspan_ratio"),
        (keels, 0.06, 0.14, "keel_depth_ratio"),
        (winglets, 15.0, 80.0, "winglet_angle_deg"),
        (tapers, 0.45, 0.85, "taper_ratio"),
        (nose_lens, 0.22, 0.42, "nose_length_ratio"),
        (dihedrals, 0.0, 8.0, "dihedral_deg"),
        (elevons_l, -4.0, 8.0, "elevon_left_deg"),
        (elevons_r, -4.0, 8.0, "elevon_right_deg"),
    ]:
        assert arr.min() >= lo - 1e-12 and arr.max() <= hi + 1e-12, f"{name} out of declared box [{lo}, {hi}]"
        coverage = (arr.max() - arr.min()) / (hi - lo)
        assert coverage > 0.85, f"{name} collapsed: coverage={coverage:.3f}, range=[{arr.min():.4f}, {arr.max():.4f}]"

    # Specifically verify previously unreachable upper/lower tails (SHA-01)
    assert (spans > 0.75).mean() > 0.25, "wingspan_ratio failed to reach upper box (>0.75)"
    assert (keels > 0.10).mean() > 0.35, "keel_depth_ratio failed to reach upper box (>0.10)"
    assert (winglets > 65.0).mean() > 0.15, "winglet_angle_deg failed to reach upper box (>65)"
    assert (winglets < 25.0).mean() > 0.10, "winglet_angle_deg failed to reach lower box (<25)"

    assert fold_counts == {3, 4, 5}
    assert has_winglets == {True, False}

    # Pure A4 80gsm, 0g ballast invariants preserved
    for c in cfgs:
        assert c.paper_gsm == 80.0
        assert c.nose.nose_ballast_g == 0.0
        assert c.grain_angle_deg == 0.0


def test_t04_random_search_is_deterministic_for_same_seed(monkeypatch) -> None:
    """Identical seed must produce identical sequence of uniformly sampled configs."""
    c1 = _capture_random_search_configs(monkeypatch, iterations=25, seed=123)
    c2 = _capture_random_search_configs(monkeypatch, iterations=25, seed=123)
    assert c1 == c2


def test_t04_random_search_end_to_end_produces_valid_evaluations() -> None:
    """Real end-to-end _run_random_search must yield Tier-0-valid physical evaluations."""
    bench = DeterministicFlightBenchmark(duration_s=2.0, dt=0.002, device="cpu", perturbation_weight=0.25)
    rob = RobustnessEvaluator(benchmark=bench, duration_s=2.0, dt=0.002, device='cpu')
    res = rpb._run_random_search(iterations=15, seed=42, eval_benchmark=bench, robustness_eval=rob)
    assert res["total_evaluations"] == 15.0
    assert res["best_score"] > 0.1
    assert res["qd_score"] > 0.1
    assert res["coverage"] > 0.0
