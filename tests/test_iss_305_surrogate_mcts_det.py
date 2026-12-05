"""Regression tests for ISS-305: RBF surrogate Gram/triangular solve parity, stable ties, and MCTS determinism."""

from __future__ import annotations

import random

import numpy as np

from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.mcts import MCTSOrigamiGenerator
from milcy.search.surrogate import RBFSurrogateModel, extract_config_features


def _ref_kernel(a: np.ndarray, b: np.ndarray, ls: float) -> np.ndarray:
    diff = a[:, None, :] - b[None, :, :]
    sq_dist = np.sum(diff * diff, axis=-1)
    return np.exp(-0.5 * sq_dist / (ls * ls))


def test_gram_kernel_near_coincident_cluster_parity_and_exact_unit_diagonal() -> None:
    """Gram-matrix _kernel must match 3D-broadcast reference to < 1e-12 even on a 1e-7 cluster and keep diag == 1.0."""
    sur = RBFSurrogateModel(length_scale=0.65, noise_var=0.05)
    base = extract_config_features(ParametricOrigamiConfig(), include_extended=True)
    rng = np.random.default_rng(305)
    cluster = base[None, :] + rng.normal(0.0, 1.0e-7, size=(64, base.shape[0]))

    k_gram = sur._kernel(cluster, cluster)
    k_ref = _ref_kernel(cluster, cluster, sur.length_scale)

    assert float(np.max(np.abs(k_gram - k_ref))) < 1.0e-12
    assert float(np.max(np.abs(np.diag(k_gram) - 1.0))) == 0.0

    # Cholesky must succeed cleanly with noise_var on diagonal
    k_reg = k_gram.copy()
    k_reg[np.diag_indices_from(k_reg)] += sur.noise_var
    l_gram = np.linalg.cholesky(k_reg)
    k_ref_reg = k_ref.copy()
    k_ref_reg[np.diag_indices_from(k_ref_reg)] += sur.noise_var
    l_ref = np.linalg.cholesky(k_ref_reg)
    assert float(np.max(np.abs(l_gram - l_ref))) < 1.0e-11


def test_surrogate_triangular_solve_matches_dense_lu_reference() -> None:
    """Gram kernel + solve_triangular must match reference 3D-diff + np.linalg.solve to < 1e-12."""
    rng = random.Random(305)
    cfgs = [
        ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=rng.choice([3, 4, 5]), nose_ballast_g=rng.uniform(0.0, 1.5)),
            wing=ParametricWingSpec(
                wingspan_ratio=rng.uniform(0.55, 0.88),
                dihedral_deg=rng.uniform(0.0, 10.0),
                elevon_left_deg=rng.uniform(-2.0, 4.0),
                elevon_right_deg=rng.uniform(-2.0, 4.0),
            ),
            keel=ParametricKeelSpec(crease_offset_u=rng.uniform(0.48, 0.52)),
        )
        for _ in range(48)
    ]
    scores = [rng.uniform(0.1, 1.8) for _ in range(48)]
    queries = cfgs[:10]

    sur = RBFSurrogateModel(length_scale=0.65, noise_var=0.05, max_samples=64)
    for c, sc in zip(cfgs, scores):
        sur.observe(c, sc, feasible=True)
    mu, std = sur.predict(queries)

    # Reference pure-NumPy 3D diff + dense np.linalg.solve
    x_tr = np.stack([extract_config_features(c, include_extended=True) for c in cfgs], axis=0)
    y_tr = np.asarray(scores, dtype=np.float64)
    y_mean, y_std = float(np.mean(y_tr)), float(np.std(y_tr))
    y_norm = (y_tr - y_mean) / y_std
    k_mat = _ref_kernel(x_tr, x_tr, 0.65)
    k_mat[np.diag_indices_from(k_mat)] += 0.05
    l_mat = np.linalg.cholesky(k_mat)
    alpha = np.linalg.solve(l_mat.T, np.linalg.solve(l_mat, y_norm))
    x_q = np.stack([extract_config_features(c, include_extended=True) for c in queries], axis=0)
    k_star = _ref_kernel(x_q, x_tr, 0.65)
    v = np.linalg.solve(l_mat, k_star.T)
    mu_ref = y_mean + y_std * (k_star @ alpha)
    std_ref = y_std * np.sqrt(np.maximum(1.0 - np.sum(v * v, axis=0), 0.0))

    assert float(np.max(np.abs(mu - mu_ref))) < 1.0e-12
    assert float(np.max(np.abs(std - std_ref))) < 1.0e-12


def test_surrogate_select_top_indices_stable_tie_breaking() -> None:
    """Identical candidate configs (exact ties) must preserve deterministic input index order."""
    sur = RBFSurrogateModel(min_samples=4)
    base = ParametricOrigamiConfig()
    for i in range(6):
        sur.observe(base, 1.0 + 0.01 * i, feasible=True)
    tied_queries = [base for _ in range(10)]
    assert sur.select_top_indices(tied_queries, k=4) == [0, 1, 2, 3]


def test_mcts_generator_same_seed_produces_identical_deterministic_candidate_ids() -> None:
    """MCTSOrigamiGenerator with the same seed must produce identical configs and deterministic candidate_ids."""
    r1 = MCTSOrigamiGenerator(seed=123).search_valid_candidates(iterations=10, top_k=3)
    r2 = MCTSOrigamiGenerator(seed=123).search_valid_candidates(iterations=10, top_k=3)

    assert len(r1) == len(r2) and len(r1) > 0
    assert [c.config for c in r1] == [c.config for c in r2]
    assert [c.candidate_id for c in r1] == [c.candidate_id for c in r2]
    assert all(c.candidate_id.startswith("mcts-s123-") for c in r1)
