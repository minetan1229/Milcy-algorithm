"""Regression & performance tests for Cluster 04 (T-10, T-11, T-12)."""

from __future__ import annotations

import time

import numpy as np

from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.mcts import MCTSOrigamiGenerator, _config_key
from milcy.search.mutation import mutate_parametric_config
from milcy.search.surrogate import RBFSurrogateModel, extract_config_features


def test_t10_mcts_leaf_memoization_avoids_duplicate_compiles() -> None:
    """T-10: MCTS must not recompile identical leaf configs on repeated visits."""
    adapter = OrigamiAdapter()
    compile_keys: list[tuple] = []
    orig_compile = adapter.compile_candidate

    def counting_compile(cfg: ParametricOrigamiConfig, *args, **kwargs):
        compile_keys.append(_config_key(cfg))
        return orig_compile(cfg, *args, **kwargs)

    adapter.compile_candidate = counting_compile  # type: ignore[method-assign]
    gen = MCTSOrigamiGenerator(adapter=adapter, seed=42)
    results = gen.search_valid_candidates(iterations=50, top_k=5)

    assert len(results) >= 1
    assert len(compile_keys) == len(set(compile_keys)), (
        f"Duplicate MCTS leaf compilations detected: total={len(compile_keys)}, unique={len(set(compile_keys))}"
    )

    # Determinism & exact parity across fresh runs
    gen2 = MCTSOrigamiGenerator(seed=42)
    results2 = gen2.search_valid_candidates(iterations=50, top_k=5)
    assert [_config_key(c.config) for c in results] == [_config_key(c.config) for c in results2]


def test_t10_surrogate_feasibility_caches_arrays_and_matches_exact() -> None:
    """T-10: predict_feasibility must cache _Xf_fit/_yf_fit and match exact NW formula."""
    import random

    rng = random.Random(42)
    model = RBFSurrogateModel(length_scale=0.65, noise_var=0.05, min_samples=12, max_samples=256)
    base = ParametricOrigamiConfig()
    for i in range(256):
        cfg = mutate_parametric_config(base, mutation_rate=0.7, rng=rng)
        model.observe(cfg, score=0.2 + 0.002 * i, feasible=(i % 4 != 0))

    pool = [mutate_parametric_config(base, mutation_rate=0.8, rng=rng) for _ in range(12)]
    p1 = model.predict_feasibility(pool)

    # Verify cached arrays exist and are reused without rebuilding on repeated calls
    assert hasattr(model, "_Xf_fit") and hasattr(model, "_yf_fit")
    assert model._Xf_fit.shape == (256, 14)
    assert model._yf_fit.shape == (256,)
    xf_ref = model._Xf_fit
    yf_ref = model._yf_fit

    t0 = time.perf_counter()
    for _ in range(200):
        p2 = model.predict_feasibility(pool)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert model._Xf_fit is xf_ref
    assert model._yf_fit is yf_ref
    assert np.array_equal(p1, p2)

    # Exact parity against direct Nadaraya-Watson computation
    xq = np.stack([extract_config_features(c, include_extended=True) for c in pool], axis=0)
    xf = np.stack(model._feas_xs, axis=0)
    yf = np.asarray(model._feas_ys, dtype=np.float64)
    w = model._kernel(xq, xf)
    expected = np.clip((0.4 + w @ yf) / np.maximum(0.6 + np.sum(w, axis=1), 1.0e-9), 0.0, 1.0)
    assert np.allclose(p1, expected, rtol=0.0, atol=1.0e-15)
    assert elapsed_ms < 2000.0

    # Verify observe() invalidates cache
    model.observe(pool[0], score=0.9, feasible=True)
    p3 = model.predict_feasibility(pool)
    assert model._Xf_fit is not xf_ref
    assert np.all(np.isfinite(p3))
