"""Regression tests for ISS-702: eliminate duplicate penetration/grip checks in compile_candidate."""

from __future__ import annotations

import copy
from dataclasses import replace
import random
from typing import Any

from milcy.interfaces import ParametricKeelSpec, ParametricOrigamiConfig
from milcy.origami import adapter as adapter_mod
from milcy.origami import genome as genome_mod
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from milcy.search.mutation import mutate_parametric_config


def test_compile_candidate_calls_penetration_and_grip_exactly_once(monkeypatch: Any) -> None:
    """compile_candidate must invoke detect_penetrations, evaluate_grip, and adjacent_panel_pairs exactly once."""
    counts = {"detect": 0, "strict": 0, "grip": 0, "adj": 0}
    orig_det = adapter_mod.detect_penetrations
    orig_strict = adapter_mod.detect_strict_self_intersections
    orig_grip = adapter_mod.evaluate_grip
    orig_adj = adapter_mod.adjacent_panel_pairs

    def spy_det(*args: Any, **kwargs: Any) -> Any:
        counts["detect"] += 1
        return orig_det(*args, **kwargs)

    def spy_strict(*args: Any, **kwargs: Any) -> Any:
        counts["strict"] += 1
        return orig_strict(*args, **kwargs)

    def spy_grip(*args: Any, **kwargs: Any) -> Any:
        counts["grip"] += 1
        return orig_grip(*args, **kwargs)

    def spy_adj(*args: Any, **kwargs: Any) -> Any:
        counts["adj"] += 1
        return orig_adj(*args, **kwargs)

    monkeypatch.setattr(adapter_mod, "detect_penetrations", spy_det)
    monkeypatch.setattr(adapter_mod, "detect_strict_self_intersections", spy_strict)
    monkeypatch.setattr(genome_mod, "detect_penetrations", spy_det)
    monkeypatch.setattr(adapter_mod, "evaluate_grip", spy_grip)
    monkeypatch.setattr(adapter_mod, "adjacent_panel_pairs", spy_adj)

    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss702-once")
    assert cand.metadata["tier0_valid"] is True
    assert counts["strict"] == 1, f"Expected 1 single-pass detect_strict_self_intersections call, got {counts['strict']}"
    assert counts["detect"] == 0, f"Expected 0 redundant detect_penetrations calls (ISS-303), got {counts['detect']}"
    assert counts["grip"] == 1, f"Expected 1 evaluate_grip call, got {counts['grip']}"
    assert counts["adj"] == 1, f"Expected 1 adjacent_panel_pairs call, got {counts['adj']}"


def test_iss702_preserves_tamper_resistance_on_geometry_and_cache() -> None:
    """Tampering with geometry fields, penetrations, config, or raw_genome must never return stale validity."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss702-tamper")
    assert cand.geometry is not None
    ok0, _ = validate_tier0(cand)
    assert ok0 is True

    # 1. Tamper penetrations count -> must reject
    c_pen = copy.deepcopy(cand)
    assert c_pen.geometry is not None
    c_pen.geometry = replace(c_pen.geometry, penetrations=3)
    assert validate_tier0(c_pen)[0] is False

    # 2. Tamper mass_kg / cg_m / fold_valid -> must reject
    c_mass = copy.deepcopy(cand)
    assert c_mass.geometry is not None
    c_mass.geometry = replace(c_mass.geometry, mass_kg=-0.01)
    assert validate_tier0(c_mass)[0] is False

    c_cg = copy.deepcopy(cand)
    assert c_cg.geometry is not None
    c_cg.geometry = replace(c_cg.geometry, cg_m=(0.99, 0.0, 0.0))
    assert validate_tier0(c_cg)[0] is False

    c_fv = copy.deepcopy(cand)
    assert c_fv.geometry is not None
    c_fv.geometry = replace(c_fv.geometry, fold_valid=False)
    assert validate_tier0(c_fv)[0] is False

    # 3. Poison cache p_raw=99 and mutate config/raw_genome -> cache must miss and recompute valid=True
    c_cfg = copy.deepcopy(cand)
    gc = c_cfg._tier0_grip_cache  # type: ignore[attr-defined]
    setattr(c_cfg, "_tier0_grip_cache", (gc[0], gc[1], gc[2], gc[3], 99))
    c_cfg.config = ParametricOrigamiConfig(keel=ParametricKeelSpec(crease_offset_u=0.505))
    assert validate_tier0(c_cfg)[0] is True


def test_iss702_exact_parity_across_50_diverse_configs() -> None:
    """Cached compile_candidate Tier-0 result must match fresh uncached validate_tier0 across 50 configs."""
    adapter = OrigamiAdapter()
    rng = random.Random(2026)
    for idx in range(50):
        cfg = (
            ParametricOrigamiConfig()
            if idx == 0
            else mutate_parametric_config(ParametricOrigamiConfig(), mutation_rate=0.9, rng=rng)
        )
        cand = adapter.compile_candidate(cfg, candidate_id=f"iss702-50-{idx}", include_macro=False)
        ok_cached = bool(cand.metadata["tier0_valid"])
        reasons_cached = list(cand.metadata["tier0_reasons"])

        if hasattr(cand, "_tier0_grip_cache"):
            delattr(cand, "_tier0_grip_cache")
        ok_fresh, reasons_fresh = validate_tier0(cand)
        assert ok_cached == ok_fresh, f"idx={idx}: cached={ok_cached} != fresh={ok_fresh}"
        assert reasons_cached == reasons_fresh, f"idx={idx}: {reasons_cached} != {reasons_fresh}"
