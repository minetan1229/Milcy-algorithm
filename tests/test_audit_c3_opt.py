"""Audit Cluster 03 regression tests (T-07, T-08, T-09)."""

from __future__ import annotations

from dataclasses import replace


from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.eval.robustness import RobustnessEvaluator
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter
from milcy.search.grid import MAPElitesGridArchive


def test_t07_is_geometry_valid_ssot_and_robustness_gate() -> None:
    """T-07: is_geometry_valid SSOT must reject invalid/zero-keel/non-finite geometry in both grid and Stage 4."""
    from milcy.search.grid import is_geometry_valid

    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="t07-base", include_macro=False)
    assert cand.geometry is not None
    assert is_geometry_valid(cand.geometry) is True
    assert is_geometry_valid(None) is False
    assert is_geometry_valid(replace(cand.geometry, fold_valid=False)) is False
    assert is_geometry_valid(replace(cand.geometry, penetrations=3)) is False
    assert is_geometry_valid(replace(cand.geometry, keel_height_m=0.0)) is False
    assert is_geometry_valid(replace(cand.geometry, keel_length_m=float("nan"))) is False
    assert is_geometry_valid(replace(cand.geometry, thickness_limit_ok=False)) is False
    assert is_geometry_valid(replace(cand.geometry, flat_foldable_ok=False)) is False

    ev = RobustnessEvaluator(duration_s=1.0, dt=0.002, device="cpu", n_span=8, n_chord=4)

    # tier0_valid missing (None) + invalid geometry must be rejected
    bad_geom_cand = replace(
        cand,
        geometry=replace(cand.geometry, penetrations=5, fold_valid=False),
        metadata={k: v for k, v in cand.metadata.items() if k != "tier0_valid"},
    )
    rep_bad = ev.evaluate(bad_geom_cand, seed=42)
    assert rep_bad.overall_robustness_score == 0.0
    assert rep_bad.details.get("error") == "invalid_geometry"

    # tier0_valid missing (None) + zero keel must be rejected
    zero_keel_cand = replace(
        cand,
        geometry=replace(cand.geometry, keel_height_m=0.0),
        metadata={k: v for k, v in cand.metadata.items() if k != "tier0_valid"},
    )
    rep_keel = ev.evaluate(zero_keel_cand, seed=42)
    assert rep_keel.overall_robustness_score == 0.0
    assert rep_keel.details.get("error") == "invalid_geometry"

    # tier0_valid not in (True, None) must be rejected
    weird_tier0_cand = replace(cand, metadata={**cand.metadata, "tier0_valid": "bad"})
    rep_tier0 = ev.evaluate(weird_tier0_cand, seed=42)
    assert rep_tier0.overall_robustness_score == 0.0
    assert rep_tier0.details.get("error") == "tier0_invalid"


def test_t07_purge_invalid_elites_clears_cell_peak_score() -> None:
    """T-07: purge_invalid_elites must pop purged bin_idx from _cell_peak_score."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, dt=0.002, device="cpu")
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="t07-purge", include_macro=False)
    bench.evaluate_candidate(cand)
    assert cand.benchmark is not None and cand.benchmark.valid

    archive = MAPElitesGridArchive(bins=(6, 6, 6))
    assert archive.add_candidate(cand) is True
    assert len(archive.cells) == 1
    assert len(archive._cell_peak_score) == 1

    cand.metadata["tier0_valid"] = False
    purged = archive.purge_invalid_elites()
    assert purged == 1
    assert len(archive.cells) == 0
    assert len(archive.curiosity) == 0
    assert len(archive._cell_peak_score) == 0
