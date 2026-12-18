"""Regression tests for ISS-303: 3D AABB culling, _convex_overlap parity, and tamper-proof validate_tier0 cache."""

from __future__ import annotations

import pytest

import copy
import random
import time

from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter, detect_strict_self_intersections, validate_tier0
from milcy.origami.domain import _convex_overlap
from milcy.origami.genome import adjacent_panel_pairs, separated_polygons


def test_convex_overlap_matches_reference_sat_on_random_polygons() -> None:
    """Generator-free _convex_overlap must match reference generator SAT on 200 random convex pairs."""
    rng = random.Random(303)

    def _ref_overlap(a, b) -> bool:
        if len(a) < 3 or len(b) < 3:
            return False
        if max(p[0] for p in a) < min(p[0] for p in b) - 1e-9 or max(p[0] for p in b) < min(p[0] for p in a) - 1e-9:
            return False
        if max(p[1] for p in a) < min(p[1] for p in b) - 1e-9 or max(p[1] for p in b) < min(p[1] for p in a) - 1e-9:
            return False
        import math

        for poly in (a, b):
            n = len(poly)
            for i in range(n):
                p0, p1 = poly[i], poly[(i + 1) % n]
                dx, dy = -(p1[1] - p0[1]), p1[0] - p0[0]
                norm = math.hypot(dx, dy)
                if norm <= 1e-12:
                    continue
                ax0, ax1 = dx / norm, dy / norm
                if max(p[0] * ax0 + p[1] * ax1 for p in a) < min(p[0] * ax0 + p[1] * ax1 for p in b) - 1e-9:
                    return False
                if max(p[0] * ax0 + p[1] * ax1 for p in b) < min(p[0] * ax0 + p[1] * ax1 for p in a) - 1e-9:
                    return False
        return True

    for _ in range(200):
        cx1, cy1, r1 = rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(0.05, 0.5)
        cx2, cy2, r2 = rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(0.05, 0.5)
        a = [(cx1 - r1, cy1 - r1), (cx1 + r1, cy1 - r1), (cx1 + r1, cy1 + r1), (cx1 - r1, cy1 + r1)]
        b = [(cx2 - r2, cy2 - r2), (cx2 + r2, cy2 - r2), (cx2 + r2, cy2 + r2), (cx2 - r2, cy2 + r2)]
        assert _convex_overlap(a, b) == _ref_overlap(a, b)


def test_validate_tier0_cache_invalidates_on_tampered_penetrations_genome_or_config() -> None:
    """Tampering with candidate.geometry.penetrations, raw_genome, or config must bypass _tier0_grip_cache."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss303-tamper")
    ok0, _ = validate_tier0(cand)
    assert ok0 is True
    assert hasattr(cand, "_tier0_grip_cache")

    # 1. Poison cached p_raw to 99 while keeping valid candidate untouched -> cache hit would return invalid
    #    Then mutate candidate.geometry.penetrations -> cache MUST miss and re-evaluate cleanly!
    g_cache = cand._tier0_grip_cache  # type: ignore[attr-defined]
    setattr(cand, "_tier0_grip_cache", (g_cache[0], g_cache[1], g_cache[2], 99, 99))
    ok_after_pen_mismatch, reasons_pen = validate_tier0(cand)
    assert ok_after_pen_mismatch is True, f"Cache failed to invalidate on penetrations mismatch: {reasons_pen}"

    # 2. Tamper raw_genome replacement -> cache MUST miss and re-evaluate
    g_cache2 = cand._tier0_grip_cache  # type: ignore[attr-defined]
    setattr(cand, "_tier0_grip_cache", (g_cache2[0], g_cache2[1], g_cache2[2], g_cache2[3], 99))
    cand.raw_genome = copy.deepcopy(cand.raw_genome)
    ok_after_genome_swap, reasons_gen = validate_tier0(cand)
    assert ok_after_genome_swap is True, f"Cache failed to invalidate on raw_genome swap: {reasons_gen}"

    # 3. Tamper config -> cache MUST miss and re-evaluate
    g_cache3 = cand._tier0_grip_cache  # type: ignore[attr-defined]
    setattr(cand, "_tier0_grip_cache", (g_cache3[0], g_cache3[1], g_cache3[2], g_cache3[3], 99))
    cand.config = ParametricOrigamiConfig(keel=ParametricKeelSpec(crease_offset_u=0.51))
    ok_after_cfg_change, reasons_cfg = validate_tier0(cand)
    assert ok_after_cfg_change is True, f"Cache failed to invalidate on config mutation: {reasons_cfg}"


@pytest.mark.benchmark
def test_repeat_validate_tier0_and_strict_intersections_parity_and_speed() -> None:
    """Repeat validate_tier0 must be sub-millisecond and match fresh validation across diverse configs."""
    adapter = OrigamiAdapter()
    rng = random.Random(303)
    for i in range(10):
        cfg = ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=rng.choice([3, 4, 5]), nose_ballast_g=rng.uniform(0.0, 1.5)),
            wing=ParametricWingSpec(
                wingspan_ratio=rng.uniform(0.58, 0.86),
                dihedral_deg=rng.uniform(0.0, 10.0),
                has_winglet=rng.choice([True, False]),
            ),
            keel=ParametricKeelSpec(crease_offset_u=rng.uniform(0.48, 0.52)),
        )
        cand = adapter.compile_candidate(cfg, candidate_id=f"iss303-p-{i}")
        t0 = time.perf_counter()
        ok_cached, reasons_cached = validate_tier0(cand)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert dt_ms < 1.0, f"Cached validate_tier0 took {dt_ms:.3f} ms"

        # Clear cache and verify exact parity with uncached run
        if hasattr(cand, "_tier0_grip_cache"):
            delattr(cand, "_tier0_grip_cache")
        ok_fresh, reasons_fresh = validate_tier0(cand)
        assert ok_cached == ok_fresh
        assert reasons_cached == reasons_fresh

    # Also confirm detect_strict_self_intersections runs cleanly with AABB culling
    c0 = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss303-aabb")
    geom_obj = c0._folded_cache[1]  # type: ignore[attr-defined]
    hits = detect_strict_self_intersections(
        geom_obj.faces, adjacent_panel_pairs(geom_obj.pattern), polygons=separated_polygons(geom_obj, alpha=0.30)
    )
    assert hits == []
