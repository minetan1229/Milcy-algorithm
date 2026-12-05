"""Regression tests for ISS-512 (STRICT_DOMINANCE_OPT):
- Stage 3 Nelder-Mead trim memoization & redundant build_polar elimination
- Surrogate GP/RBF BLAS kernel, solve_triangular, feasibility cache, single-extract select
- 2.5D reflection matrix closed-form S^{-1} R_phys S
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.kernel_25d import (
    SHEET_LENGTH_M,
    SHEET_WIDTH_M,
    _matmul3,
    identity3,
    make_reflection_matrix,
)
import milcy.search.surrogate as surrogate_mod
from milcy.search.surrogate import RBFSurrogateModel, extract_config_features
from milcy.trim.nelder_mead import NelderMeadTrimOptimizer


def _reference_reflection_matrix(
    p0: Tuple[float, float],
    d: Tuple[float, float],
    sheet_width_m: float = SHEET_WIDTH_M,
    sheet_length_m: float = SHEET_LENGTH_M,
):
    w = float(sheet_width_m)
    h = float(sheet_length_m)
    if w <= 1e-12 or h <= 1e-12:
        return identity3()
    px, py = p0[0] * w, p0[1] * h
    dx_m, dy_m = d[0] * w, d[1] * h
    norm = math.hypot(dx_m, dy_m)
    if norm < 1e-12:
        return identity3()
    dx, dy = dx_m / norm, dy_m / norm
    nx, ny = -dy, dx
    dot_p0_n = px * nx + py * ny
    r_phys = (
        (1.0 - 2.0 * nx * nx, -2.0 * nx * ny, 2.0 * nx * dot_p0_n),
        (-2.0 * nx * ny, 1.0 - 2.0 * ny * ny, 2.0 * ny * dot_p0_n),
        (0.0, 0.0, 1.0),
    )
    scale = ((w, 0.0, 0.0), (0.0, h, 0.0), (0.0, 0.0, 1.0))
    scale_inv = ((1.0 / w, 0.0, 0.0), (0.0, 1.0 / h, 0.0), (0.0, 0.0, 1.0))
    return _matmul3(scale_inv, _matmul3(r_phys, scale))


def _rand_cfg(rng: np.random.Generator) -> ParametricOrigamiConfig:
    return ParametricOrigamiConfig(
        nose=ParametricNoseSpec(
            fold_count=int(rng.integers(3, 6)),
            nose_length_ratio=float(rng.uniform(0.24, 0.40)),
            taper_ratio=float(rng.uniform(0.50, 0.80)),
            nose_ballast_g=float(rng.uniform(0.0, 0.8)),
        ),
        keel=ParametricKeelSpec(
            keel_depth_ratio=float(rng.uniform(0.07, 0.13)),
            crease_offset_u=float(rng.uniform(0.49, 0.51)),
            has_lock_fold=bool(rng.integers(0, 2)),
        ),
        wing=ParametricWingSpec(
            wingspan_ratio=float(rng.uniform(0.60, 0.85)),
            dihedral_deg=float(rng.uniform(1.0, 7.0)),
            elevon_left_deg=float(rng.uniform(-2.0, 6.0)),
            elevon_right_deg=float(rng.uniform(-2.0, 6.0)),
            winglet_angle_deg=float(rng.uniform(20.0, 70.0)),
            has_winglet=bool(rng.integers(0, 2)),
        ),
        paper_gsm=float(rng.choice([80.0, 100.0, 120.0])),
        grain_angle_deg=float(rng.choice([0.0, 90.0])),
    )


def test_reflection_matrix_closed_form_equivalence_and_involution() -> None:
    rng = np.random.default_rng(51201)
    for w, h in [(SHEET_WIDTH_M, SHEET_LENGTH_M), (0.25, 0.25), (0.15, 0.35)]:
        for _ in range(80):
            p0 = (float(rng.uniform(0.0, 1.0)), float(rng.uniform(0.0, 1.0)))
            d = (float(rng.uniform(-1.0, 1.0)), float(rng.uniform(-1.0, 1.0)))
            m_fast = make_reflection_matrix(p0, d, sheet_width_m=w, sheet_length_m=h)
            m_ref = _reference_reflection_matrix(p0, d, sheet_width_m=w, sheet_length_m=h)
            diff = float(np.max(np.abs(np.asarray(m_fast) - np.asarray(m_ref))))
            assert diff <= 1.0e-15, f"Closed-form reflection diff={diff}"
            # Involution R^2 == I
            r2 = _matmul3(m_fast, m_fast)
            inv_err = float(np.max(np.abs(np.asarray(r2) - np.eye(3))))
            assert inv_err <= 1.0e-13, f"Involution error={inv_err}"

    # Degenerate guards
    assert make_reflection_matrix((0.5, 0.5), (0.0, 0.0)) == identity3()
    assert make_reflection_matrix((0.5, 0.5), (1.0, 0.0), sheet_width_m=0.0) == identity3()


def test_surrogate_blas_and_solve_triangular_strict_equivalence() -> None:
    rng = np.random.default_rng(51202)
    train_cfgs = [_rand_cfg(rng) for _ in range(180)]
    train_scores = [float(rng.uniform(0.1, 2.0)) for _ in range(180)]
    train_feas = [bool(rng.random() > 0.15) for _ in range(180)]
    query_cfgs = [_rand_cfg(rng) for _ in range(32)]

    surr = RBFSurrogateModel(length_scale=0.65, noise_var=0.05, max_samples=128)
    for c, s, f in zip(train_cfgs, train_scores, train_feas):
        surr.observe(c, s, feasible=f)

    mu, std = surr.predict(query_cfgs)
    pf = surr.predict_feasibility(query_cfgs)
    top = surr.select_top_indices(query_cfgs, k=8, kappa=0.5)

    # Exact naive reference (3D broadcasting kernel + np.linalg.solve)
    X = np.stack(surr._xs, axis=0)
    y = np.asarray(surr._ys, dtype=np.float64)
    y_mean = float(np.mean(y))
    y_std = float(np.std(y))
    y_std = y_std if y_std > 1.0e-6 else 1.0
    y_norm = (y - y_mean) / y_std
    ls2 = surr.length_scale * surr.length_scale

    def naive_kernel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        diff = a[:, None, :] - b[None, :, :]
        return np.exp(-0.5 * np.sum(diff * diff, axis=-1) / ls2)

    K = naive_kernel(X, X)
    K[np.diag_indices_from(K)] += surr.noise_var
    L = np.linalg.cholesky(K)
    v = np.linalg.solve(L, y_norm)
    alpha = np.linalg.solve(L.T, v)

    Xq = np.stack([extract_config_features(c, include_extended=True) for c in query_cfgs], axis=0)
    K_star = naive_kernel(Xq, X)
    mu_ref = y_mean + y_std * (K_star @ alpha)
    vq = np.linalg.solve(L, K_star.T)
    std_ref = y_std * np.sqrt(np.maximum(1.0 - np.sum(vq * vq, axis=0), 0.0))

    Xf = np.stack(surr._feas_xs, axis=0)
    yf = np.asarray(surr._feas_ys, dtype=np.float64)
    W = naive_kernel(Xq, Xf)
    pf_ref = np.clip((0.4 + W @ yf) / np.maximum(0.6 + np.sum(W, axis=1), 1.0e-9), 0.0, 1.0)
    acq_ref = pf_ref * (np.maximum(mu_ref + 0.5 * std_ref, 0.0) + 1.0e-3)
    top_ref = [int(i) for i in np.argsort(-acq_ref)[:8]]

    assert float(np.max(np.abs(mu - mu_ref))) <= 1.0e-12
    assert float(np.max(np.abs(std - std_ref))) <= 1.0e-12
    assert float(np.max(np.abs(pf - pf_ref))) <= 1.0e-12
    assert top == top_ref

    # Updating feasibility cache with an infeasible observation must invalidate _feas_dirty
    bad_cfg = query_cfgs[0]
    pf_before = float(surr.predict_feasibility([bad_cfg])[0])
    for _ in range(5):
        surr.observe(bad_cfg, 0.0, feasible=False)
    pf_after = float(surr.predict_feasibility([bad_cfg])[0])
    assert pf_after < pf_before


def test_surrogate_select_extracts_features_once_and_respects_monkeypatch(monkeypatch) -> None:
    rng = np.random.default_rng(51203)
    surr = RBFSurrogateModel(min_samples=8, max_samples=64)
    for _ in range(16):
        surr.observe(_rand_cfg(rng), float(rng.uniform(0.2, 1.5)), feasible=True)
    query_cfgs = [_rand_cfg(rng) for _ in range(10)]

    call_count = [0]
    orig_extract = surrogate_mod.extract_config_features

    def counted_extract(cfg, *, include_extended: bool = False):
        call_count[0] += 1
        return orig_extract(cfg, include_extended=include_extended)

    monkeypatch.setattr(surrogate_mod, "extract_config_features", counted_extract)
    _ = surr.select_top_indices(query_cfgs, k=4)
    # Must extract features once per query config (10), not twice (20)
    assert call_count[0] == len(query_cfgs)

    # Monkey-patched predict/predict_feasibility on instance must still be respected
    surr.predict = lambda cfgs: (np.linspace(0.0, 1.0, len(cfgs)), np.zeros(len(cfgs)))  # type: ignore[method-assign]
    surr.predict_feasibility = lambda cfgs: np.ones(len(cfgs))  # type: ignore[method-assign]
    assert surr.select_top_indices(query_cfgs, k=3) == [9, 8, 7]


def test_nelder_mead_memoization_preserves_barrier_penalty_and_reuses_polar() -> None:
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark()
    vlm_calls = [0]
    orig_eval = bench.vlm.evaluate_mesh

    def counted_eval(*args, **kwargs):
        vlm_calls[0] += 1
        return orig_eval(*args, **kwargs)

    bench.vlm.evaluate_mesh = counted_eval  # type: ignore[method-assign]

    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss512-nm")
    opt = NelderMeadTrimOptimizer(
        adapter=adapter,
        benchmark=bench,
        max_iter=4,
        elevon_bounds=(-5.0, 10.0),
        dihedral_bounds=(0.0, 10.0),
        high_fidelity=True,
        n_span=8,
        n_chord=4,
    )

    # 1. Direct _evaluate_point memoization must reuse VLM at clamped boundary while preserving barrier_penalty
    cache = {}
    c_in, pt_in, _ = opt._evaluate_point(10.0, 0.0, cand, eval_cache=cache)
    calls_after_first = vlm_calls[0]
    assert calls_after_first == 1
    c_oob1, pt_oob1, _ = opt._evaluate_point(12.0, -2.0, cand, eval_cache=cache)
    c_oob2, pt_oob2, _ = opt._evaluate_point(15.0, -4.0, cand, eval_cache=cache)
    # Zero extra VLM calls because clamped point (10.0, 0.0) is already cached
    assert vlm_calls[0] == calls_after_first
    assert pt_in == pt_oob1 == pt_oob2 == (10.0, 0.0)
    # Distinct out-of-bounds inputs must retain strictly increasing barrier penalties
    assert c_oob1 > c_in
    assert c_oob2 > c_oob1

    # 2. Full optimize_trim reuses simplex[0][2]'s cached polar for analytical trim seed
    vlm_calls[0] = 0
    tr = opt.optimize_trim(cand)
    assert math.isfinite(tr.optimized_score)
    assert tr.iterations >= 1
    # Verify polar cache on simplex[0] avoided redundant initial build_polar VLM solve
    # (initial simplex = 3 VLM calls + analytical seed = at most 1 + 4 iters)
    assert vlm_calls[0] <= 14
