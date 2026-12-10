"""Lightweight pure-NumPy GP/RBF UCB surrogate for SAIL-style pre-screening.

Physics guardrail:
  This surrogate ONLY ranks mutated ``ParametricOrigamiConfig`` proposals before
  expensive folding, VLM, and 6-DoF evaluation. Predicted scores are NEVER
  inserted into ``MAPElitesGridArchive``; every archived elite is verified by
  the full physical pipeline (Tier 0 -> 3D VLM -> Batch 6DoF).
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import solve_triangular

from milcy.interfaces import ParametricOrigamiConfig


def extract_config_features(
    cfg: ParametricOrigamiConfig,
    *,
    include_extended: bool = False,
) -> np.ndarray:
    """Map a ``ParametricOrigamiConfig`` to a normalized 12D (or 14D extended) feature vector in ~[0, 1]."""
    nose = cfg.nose
    keel = cfg.keel
    wing = cfg.wing
    elevon_mean = 0.5 * (float(wing.elevon_left_deg) + float(wing.elevon_right_deg))
    elevon_asym = abs(float(wing.elevon_left_deg) - float(wing.elevon_right_deg))
    has_winglet = bool(getattr(wing, "has_winglet", True))
    winglet_angle_feat = (float(wing.winglet_angle_deg) - 15.0) / 65.0 if has_winglet else 0.0
    feats = [
        (float(nose.fold_count) - 3.0) / 2.0,
        float(getattr(cfg, "grain_angle_deg", 0.0)) / 90.0,
        (float(nose.nose_length_ratio) + 0.5 * (float(getattr(nose, "taper_ratio", 0.65)) - 0.65) - 0.22) / 0.20,
        float(getattr(nose, "nose_ballast_g", 0.0)) / 1.5,
        (float(keel.keel_depth_ratio) - 0.06) / 0.08,
        (float(wing.wingspan_ratio) - 0.55) / 0.33,
        float(wing.dihedral_deg) / 8.0,
        (elevon_mean + 4.0) / 12.0,
        elevon_asym / 12.0,
        1.0 if has_winglet else 0.0,
        winglet_angle_feat,
        (float(cfg.paper_gsm) - 60.0) / 100.0,
    ]
    if include_extended:
        feats.extend(
            [
                (float(nose.taper_ratio) - 0.45) / 0.40,
                (float(keel.crease_offset_u) - 0.48) / 0.04,
            ]
        )
    return np.clip(np.array(feats, dtype=np.float64), -0.5, 1.5)


class RBFSurrogateModel:
    """Fast Gaussian-Process / RBF kernel regressor with UCB acquisition (pure NumPy)."""

    _MLE_LENGTH_SCALE_GRID: Tuple[float, ...] = (0.35, 0.50, 0.65, 0.90, 1.25, 1.75, 2.50)
    _MLE_NOISE_VAR_GRID: Tuple[float, ...] = (0.02, 0.05, 0.12, 0.25)

    def __init__(
        self,
        length_scale: float = 0.65,
        noise_var: float = 0.05,
        min_samples: int = 12,
        max_samples: int = 256,
        *,
        tune_hyperparams: bool = False,
        min_mle_samples: int = 16,
    ) -> None:
        self.length_scale = max(float(length_scale), 1.0e-3)
        self.noise_var = max(float(noise_var), 1.0e-5)
        self.min_samples = max(4, int(min_samples))
        self.max_samples = max(self.min_samples, int(max_samples))
        self.tune_hyperparams = bool(tune_hyperparams)
        self.min_mle_samples = max(self.min_samples, int(min_mle_samples))
        self._xs: List[np.ndarray] = []
        self._ys: List[float] = []
        self._feas_xs: List[np.ndarray] = []
        self._feas_ys: List[float] = []
        self._feas_dirty: bool = True
        self._Xf_cache: np.ndarray = np.empty((0, 14), dtype=np.float64)
        self._yf_cache: np.ndarray = np.empty((0,), dtype=np.float64)
        self._dirty: bool = False
        self._X_fit: np.ndarray = np.empty((0, 14), dtype=np.float64)
        self._L: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._alpha: np.ndarray = np.empty((0,), dtype=np.float64)
        self._y_mean: float = 0.0
        self._y_std: float = 1.0
        self._last_lml: Optional[float] = None

    @property
    def sample_count(self) -> int:
        return len(self._ys)

    @property
    def is_ready(self) -> bool:
        return len(self._ys) >= self.min_samples

    @property
    def log_marginal_likelihood(self) -> Optional[float]:
        return self._last_lml

    def observe(self, cfg: ParametricOrigamiConfig, score: float, feasible: bool = True) -> None:
        """Record a verified physical evaluation outcome (tracks feasibility separately from score GP)."""
        feat = extract_config_features(cfg, include_extended=True)
        if not np.all(np.isfinite(feat)):
            return
        self._feas_xs.append(feat)
        self._feas_ys.append(1.0 if feasible else 0.0)
        if len(self._feas_ys) > self.max_samples:
            self._feas_xs = self._feas_xs[-self.max_samples :]
            self._feas_ys = self._feas_ys[-self.max_samples :]
        self._feas_dirty = True
        if not feasible or not np.isfinite(score):
            return
        self._xs.append(feat)
        self._ys.append(float(score))
        if len(self._ys) > self.max_samples:
            # Retain top-25% elites plus most recent 75% to avoid FIFO forgetting of high-performing regions
            n_elite = max(1, self.max_samples // 4)
            ys_arr = np.asarray(self._ys, dtype=np.float64)
            elite_idxs = set(int(i) for i in np.argsort(-ys_arr, kind="stable")[:n_elite])
            keep_idxs = sorted(elite_idxs)
            for i in range(len(self._ys) - 1, -1, -1):
                if len(keep_idxs) >= self.max_samples:
                    break
                if i not in elite_idxs:
                    keep_idxs.append(i)
            keep_idxs.sort()
            self._xs = [self._xs[i] for i in keep_idxs]
            self._ys = [self._ys[i] for i in keep_idxs]
        self._dirty = True

    def _kernel(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        aa = np.sum(a * a, axis=1, keepdims=True)
        bb = aa.T if (a is b) else np.sum(b * b, axis=1, keepdims=True).T
        sq_dist = np.maximum(aa + bb - 2.0 * (a @ b.T), 0.0)
        if a is b:
            np.fill_diagonal(sq_dist, 0.0)
        return np.exp(-0.5 * sq_dist / (self.length_scale * self.length_scale))

    def _fit_if_needed(self) -> bool:
        if not self.is_ready:
            return False
        if not self._dirty and self._L.shape[0] == len(self._ys):
            return True
        X = np.stack(self._xs, axis=0)
        y = np.asarray(self._ys, dtype=np.float64)
        self._y_mean = float(np.mean(y))
        y_std = float(np.std(y))
        self._y_std = y_std if y_std > 1.0e-6 else 1.0
        y_norm = (y - self._y_mean) / self._y_std

        if self.tune_hyperparams and len(y_norm) >= self.min_mle_samples:
            self._tune_hyperparams_mle(X, y_norm)

        K = self._kernel(X, X)
        K[np.diag_indices_from(K)] += self.noise_var
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            K[np.diag_indices_from(K)] += 1.0e-2
            L = np.linalg.cholesky(K)

        v = solve_triangular(L, y_norm, lower=True, check_finite=False)
        alpha = solve_triangular(L, v, lower=True, trans="T", check_finite=False)
        n_obs = len(y_norm)
        self._last_lml = float(
            -0.5 * float(np.dot(v, v))
            - float(np.sum(np.log(np.maximum(np.diag(L), 1.0e-12))))
            - 0.5 * n_obs * math.log(2.0 * math.pi)
        )
        self._X_fit = X
        self._L = L
        self._alpha = alpha
        self._dirty = False
        return True

    def _tune_hyperparams_mle(self, X: np.ndarray, y_norm: np.ndarray) -> None:
        """Bounded GP log-marginal-likelihood grid search for (length_scale, noise_var)."""
        aa = np.sum(X * X, axis=1, keepdims=True)
        sq_dist = np.maximum(aa + aa.T - 2.0 * (X @ X.T), 0.0)
        np.fill_diagonal(sq_dist, 0.0)
        n_obs, diag_idx = len(y_norm), np.diag_indices(len(y_norm))
        const_term, best = 0.5 * n_obs * math.log(2.0 * math.pi), (-math.inf, self.length_scale, self.noise_var)
        for cand_l in self._MLE_LENGTH_SCALE_GRID:
            k_base = np.exp(-0.5 * sq_dist / (cand_l * cand_l))
            for cand_nv in self._MLE_NOISE_VAR_GRID:
                k_mat = k_base.copy()
                k_mat[diag_idx] += cand_nv
                try:
                    L = np.linalg.cholesky(k_mat)
                except np.linalg.LinAlgError:
                    continue
                v = solve_triangular(L, y_norm, lower=True, check_finite=False)
                lml = -0.5 * float(np.dot(v, v)) - float(np.sum(np.log(np.maximum(np.diag(L), 1.0e-12)))) - const_term
                if math.isfinite(lml) and lml > best[0]:
                    best = (lml, cand_l, cand_nv)
        if math.isfinite(best[0]):
            self.length_scale, self.noise_var = float(best[1]), float(best[2])

    def predict(
        self,
        configs: Sequence[ParametricOrigamiConfig],
        _xq: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (mean_scores, std_scores) for candidate configurations."""
        n = len(configs)
        if n == 0:
            return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.float64)
        if not self._fit_if_needed():
            return np.zeros(n, dtype=np.float64), np.ones(n, dtype=np.float64)

        Xq = _xq if _xq is not None else np.stack([extract_config_features(c, include_extended=True) for c in configs], axis=0)
        finite_mask = np.all(np.isfinite(Xq), axis=1)
        Xq_safe = np.where(finite_mask[:, None], Xq, 0.0)
        K_star = self._kernel(Xq_safe, self._X_fit)  # (n, N)
        mu_norm = K_star @ self._alpha
        v = solve_triangular(self._L, K_star.T, lower=True, check_finite=False)  # (N, n)
        var_norm = np.maximum(1.0 - np.sum(v * v, axis=0), 0.0)
        mu = self._y_mean + self._y_std * mu_norm
        std = self._y_std * np.sqrt(var_norm)
        mu = np.where(finite_mask & np.isfinite(mu), mu, 0.0)
        std = np.where(finite_mask & np.isfinite(std), std, 1.0)
        return mu, std

    def predict_feasibility(
        self,
        configs: Sequence[ParametricOrigamiConfig],
        _xq: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Estimate P(feasible | x) via RBF Nadaraya-Watson with Beta(2, 1) prior smoothing."""
        n = len(configs)
        if n == 0:
            return np.empty((0,), dtype=np.float64)
        if not self._feas_xs:
            return np.ones(n, dtype=np.float64)
        Xq = _xq if _xq is not None else np.stack([extract_config_features(c, include_extended=True) for c in configs], axis=0)
        finite_mask = np.all(np.isfinite(Xq), axis=1)
        Xq_safe = np.where(finite_mask[:, None], Xq, 0.0)
        if self._feas_dirty or self._Xf_cache.shape[0] != len(self._feas_xs):
            self._Xf_cache = np.stack(self._feas_xs, axis=0)
            self._yf_cache = np.asarray(self._feas_ys, dtype=np.float64)
            self._feas_dirty = False
        Xf = self._Xf_cache
        yf = self._yf_cache
        W = self._kernel(Xq_safe, Xf)  # (n, M)
        # Beta(2, 1) pseudo-count prior (alpha0=0.4, beta0=0.2) keeps unobserved regions optimistic
        # while driving repeatedly infeasible pockets smoothly toward 0.0
        alpha0, beta0 = 0.4, 0.2
        num = alpha0 + W @ yf
        den = (alpha0 + beta0) + np.sum(W, axis=1)
        p_feas = np.clip(num / np.maximum(den, 1.0e-9), 0.0, 1.0)
        return np.where(finite_mask & np.isfinite(p_feas), p_feas, 0.0)

    def select_top_indices(
        self,
        configs: Sequence[ParametricOrigamiConfig],
        k: int,
        kappa: float = 0.5,
    ) -> List[int]:
        """Select top-k candidate indices by Constrained UCB = P(feasible|x) * shifted_UCB."""
        n = len(configs)
        if k <= 0 or n == 0:
            return []
        if k >= n:
            return list(range(n))
        if "predict" not in self.__dict__ and "predict_feasibility" not in self.__dict__:
            xq = np.stack([extract_config_features(c, include_extended=True) for c in configs], axis=0)
            mu, std = self.predict(configs, _xq=xq)
            p_feas = self.predict_feasibility(configs, _xq=xq)
        else:
            mu, std = self.predict(configs)
            p_feas = self.predict_feasibility(configs)
        ucb = mu + float(kappa) * std
        # Batch-independent non-negative clamp preserves IIA (unrelated negative UCBs cannot flip ranks)
        ucb_pos = np.maximum(ucb, 0.0) + 1.0e-3
        acq = p_feas * ucb_pos
        order = np.argsort(-acq, kind="stable")
        return [int(i) for i in order[:k]]
