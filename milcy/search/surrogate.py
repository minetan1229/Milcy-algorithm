"""Lightweight pure-NumPy GP/RBF UCB surrogate for SAIL-style pre-screening.

Physics guardrail:
  This surrogate ONLY ranks mutated ``ParametricOrigamiConfig`` proposals before
  expensive folding, VLM, and 6-DoF evaluation. Predicted scores are NEVER
  inserted into ``MAPElitesGridArchive``; every archived elite is verified by
  the full physical pipeline (Tier 0 -> 3D VLM -> Batch 6DoF).
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from milcy.interfaces import ParametricOrigamiConfig


def extract_config_features(cfg: ParametricOrigamiConfig) -> np.ndarray:
    """Map a ``ParametricOrigamiConfig`` to a normalized 10D feature vector in ~[0, 1]."""
    nose = cfg.nose
    keel = cfg.keel
    wing = cfg.wing
    elevon_mean = 0.5 * (float(wing.elevon_left_deg) + float(wing.elevon_right_deg))
    elevon_asym = abs(float(wing.elevon_left_deg) - float(wing.elevon_right_deg))
    raw = np.array(
        [
            (float(nose.fold_count) - 3.0) / 2.0,
            (float(nose.taper_ratio) - 0.45) / 0.40,
            (float(nose.nose_length_ratio) - 0.22) / 0.33,
            float(getattr(nose, "nose_ballast_g", 0.0)) / 1.5,
            (float(keel.keel_depth_ratio) - 0.06) / 0.08,
            (float(wing.wingspan_ratio) - 0.55) / 0.33,
            float(wing.dihedral_deg) / 8.0,
            (elevon_mean + 4.0) / 12.0,
            elevon_asym / 12.0,
            1.0 if bool(getattr(wing, "has_winglet", True)) else 0.0,
            (float(wing.winglet_angle_deg) - 15.0) / 65.0,
            (float(cfg.paper_gsm) - 60.0) / 100.0,
        ],
        dtype=np.float64,
    )
    return np.clip(raw, -0.5, 1.5)


class RBFSurrogateModel:
    """Fast Gaussian-Process / RBF kernel regressor with UCB acquisition (pure NumPy)."""

    def __init__(
        self,
        length_scale: float = 0.65,
        noise_var: float = 0.05,
        min_samples: int = 12,
        max_samples: int = 256,
    ) -> None:
        self.length_scale = max(float(length_scale), 1.0e-3)
        self.noise_var = max(float(noise_var), 1.0e-5)
        self.min_samples = max(4, int(min_samples))
        self.max_samples = max(self.min_samples, int(max_samples))
        self._xs: List[np.ndarray] = []
        self._ys: List[float] = []
        self._dirty: bool = False
        self._X_fit: np.ndarray = np.empty((0, 12), dtype=np.float64)
        self._L: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._alpha: np.ndarray = np.empty((0,), dtype=np.float64)
        self._y_mean: float = 0.0
        self._y_std: float = 1.0
        self._feas_xs: List[np.ndarray] = []
        self._feas_labels: List[float] = []

    @property
    def sample_count(self) -> int:
        return len(self._ys)

    @property
    def is_ready(self) -> bool:
        return len(self._ys) >= self.min_samples

    def observe(self, cfg: ParametricOrigamiConfig, score: float, feasible: bool = True) -> None:
        """Record a verified physical evaluation outcome.

        Feasibility outcomes are tracked in a dedicated classifier buffer so Tier-0 infeasible
        regions are penalized without distorting the objective GP regression targets.
        """
        feat = extract_config_features(cfg)
        self._feas_xs.append(feat)
        self._feas_labels.append(1.0 if (feasible and np.isfinite(score)) else 0.0)
        if len(self._feas_labels) > self.max_samples * 2:
            self._feas_xs = self._feas_xs[-(self.max_samples * 2) :]
            self._feas_labels = self._feas_labels[-(self.max_samples * 2) :]
        if not feasible or not np.isfinite(score):
            return
        self._xs.append(feat)
        self._ys.append(float(score))
        if len(self._ys) > self.max_samples:
            # Retain top-25% elites plus most recent 75% to avoid FIFO forgetting of high-performing regions
            n_elite = max(1, self.max_samples // 4)
            ys_arr = np.asarray(self._ys, dtype=np.float64)
            elite_idxs = set(int(i) for i in np.argsort(-ys_arr)[:n_elite])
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
        diff = a[:, None, :] - b[None, :, :]
        sq_dist = np.sum(diff * diff, axis=-1)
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

        K = self._kernel(X, X)
        K[np.diag_indices_from(K)] += self.noise_var
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            K[np.diag_indices_from(K)] += 1.0e-2
            L = np.linalg.cholesky(K)

        v = np.linalg.solve(L, y_norm)
        alpha = np.linalg.solve(L.T, v)
        self._X_fit = X
        self._L = L
        self._alpha = alpha
        self._dirty = False
        return True

    def predict(self, configs: Sequence[ParametricOrigamiConfig]) -> Tuple[np.ndarray, np.ndarray]:
        """Return (mean_scores, std_scores) for candidate configurations."""
        n = len(configs)
        if n == 0:
            return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.float64)
        if not self._fit_if_needed():
            return np.zeros(n, dtype=np.float64), np.ones(n, dtype=np.float64)

        Xq = np.stack([extract_config_features(c) for c in configs], axis=0)
        K_star = self._kernel(Xq, self._X_fit)  # (n, N)
        mu_norm = K_star @ self._alpha
        v = np.linalg.solve(self._L, K_star.T)  # (N, n)
        var_norm = np.maximum(1.0 - np.sum(v * v, axis=0), 0.0)
        mu = self._y_mean + self._y_std * mu_norm
        std = self._y_std * np.sqrt(var_norm)
        return mu, std

    def predict_feasibility(self, configs: Sequence[ParametricOrigamiConfig]) -> np.ndarray:
        """Estimate P(feasible | x) via RBF Nadaraya-Watson kernel regression with optimistic prior."""
        n = len(configs)
        if n == 0:
            return np.empty((0,), dtype=np.float64)
        if not self._feas_xs:
            return np.ones(n, dtype=np.float64)
        Xq = np.stack([extract_config_features(c) for c in configs], axis=0)
        Xf = np.stack(self._feas_xs, axis=0)
        yf = np.asarray(self._feas_labels, dtype=np.float64)
        # Tighter bandwidth so infeasible regions are localized without suppressing distant niches
        diff = Xq[:, None, :] - Xf[None, :, :]
        bw = max(0.35 * self.length_scale, 0.08)
        W = np.exp(-0.5 * np.sum(diff * diff, axis=-1) / (bw * bw))
        prior_w = 0.25
        p_feas = (W @ yf + prior_w * 1.0) / (np.sum(W, axis=1) + prior_w)
        return np.clip(p_feas, 0.05, 1.0)

    def select_top_indices(
        self,
        configs: Sequence[ParametricOrigamiConfig],
        k: int,
        kappa: float = 0.5,
    ) -> List[int]:
        """Select top-k candidate indices via Expected Feasible UCB with Local Penalization."""
        n = len(configs)
        if k >= n:
            return list(range(n))
        mu, std = self.predict(configs)
        p_feas = self.predict_feasibility(configs)
        ucb_raw = mu + float(kappa) * std
        # Shift to positive before multiplying by feasibility probability
        shift = float(np.min(ucb_raw)) - 1.0e-6 if np.min(ucb_raw) <= 0.0 else 0.0
        acq = p_feas * (ucb_raw - shift)

        Xq = np.stack([extract_config_features(c) for c in configs], axis=0)
        K_qq = self._kernel(Xq, Xq)
        selected: List[int] = []
        avail = np.ones(n, dtype=bool)
        pen = np.ones(n, dtype=np.float64)
        for _ in range(k):
            scores = np.where(avail, acq * pen, -np.inf)
            best = int(np.argmax(scores))
            selected.append(best)
            avail[best] = False
            # Local Penalization suppresses near-duplicate proposals within the same batch
            pen *= np.clip(1.0 - 0.85 * K_qq[:, best], 0.05, 1.0)
        return selected
