"""Regression tests for Audit 2026 T010: vectorized 3-component VLM Biot-Savart & unified _xp wake matrix."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import pytest

from milcy.aero.vlm import VLMSolver, extract_vlm_panels_from_faces
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.genome import fold_genome


def _ref_trailing_wake_tensor(
    solver: VLMSolver,
    pts: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    wake_dir: Tuple[float, float, float] = (-1.0, 0.0, 0.0),
) -> np.ndarray:
    P = np.asarray(pts, dtype=np.float64)[:, None, :]
    A = np.asarray(a, dtype=np.float64)[None, :, :]
    B = np.asarray(b, dtype=np.float64)[None, :, :]
    w_arr = np.asarray(wake_dir, dtype=float)
    w_norm = max(float(np.linalg.norm(w_arr)), 1.0e-12)
    wake = np.asarray(w_arr / w_norm, dtype=np.float64)[None, None, :]
    eps = solver._effective_core_eps(a, b)
    eps2 = eps * eps

    def _semi_inf(origin: np.ndarray) -> np.ndarray:
        r = P - origin
        r_norm = np.sqrt(np.sum(r * r, axis=-1, keepdims=True) + eps2)
        cross = np.cross(wake, r)
        dot_wr = np.sum(wake * r, axis=-1, keepdims=True)
        denom = r_norm * (r_norm - dot_wr) + eps2
        return cross / (4.0 * math.pi * denom)

    return _semi_inf(B) - _semi_inf(A)


def _ref_bound_vortex_tensor(
    solver: VLMSolver,
    pts: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    zero_diag: bool = False,
) -> np.ndarray:
    P = np.asarray(pts, dtype=np.float64)[:, None, :]
    A = np.asarray(a, dtype=np.float64)[None, :, :]
    B = np.asarray(b, dtype=np.float64)[None, :, :]
    eps = solver._effective_core_eps(a, b)
    eps2 = eps * eps

    r1 = P - A
    r2 = P - B
    r0 = B - A
    cross = np.cross(r1, r2)
    r0_sq = np.sum(r0 * r0, axis=-1, keepdims=True)
    cross_sq = np.sum(cross * cross, axis=-1, keepdims=True) + eps2 * r0_sq
    n1 = np.sqrt(np.sum(r1 * r1, axis=-1, keepdims=True) + eps2)
    n2 = np.sqrt(np.sum(r2 * r2, axis=-1, keepdims=True) + eps2)
    dot_term = np.sum(r0 * r1, axis=-1, keepdims=True) / n1 - np.sum(r0 * r2, axis=-1, keepdims=True) / n2
    v_bound = (dot_term / (4.0 * math.pi * cross_sq)) * cross
    if zero_diag and pts.shape[0] == a.shape[0]:
        eye_mask = np.eye(pts.shape[0], dtype=bool)[:, :, None]
        v_bound = np.where(eye_mask, 0.0, v_bound)
    return v_bound


@pytest.mark.parametrize("n_span,n_chord", [(10, 5), (12, 6)])
@pytest.mark.parametrize(
    "wake_dir",
    [
        (-1.0, 0.0, 0.0),
        (-2.0, 0.0, 0.0),
        (-0.98, 0.17, 0.05),
    ],
)
def test_t010_biot_savart_tensors_match_xp_cross_reference(
    n_span: int,
    n_chord: int,
    wake_dir: Tuple[float, float, float],
) -> None:
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig()
    cand = adapter.compile_candidate(cfg, candidate_id="t010-ref", include_macro=False)
    folded = fold_genome(cand.raw_genome, paper_gsm=cfg.paper_gsm)
    solver = VLMSolver(device="cpu")
    panels = extract_vlm_panels_from_faces(folded.faces, n_span=n_span, n_chord=n_chord)

    pts = np.stack([p.collocation for p in panels], axis=0)
    norms = np.stack([p.normal for p in panels], axis=0)
    a = np.stack([p.bound_a for p in panels], axis=0)
    b = np.stack([p.bound_b for p in panels], axis=0)
    mids = 0.5 * (a + b)

    t_ref = _ref_trailing_wake_tensor(solver, pts, a, b, wake_dir=wake_dir)
    t_got = solver._trailing_wake_tensor(pts, a, b, wake_dir=wake_dir)
    assert np.allclose(t_got, t_ref, rtol=1.0e-12, atol=1.0e-12)

    b_ref = _ref_bound_vortex_tensor(solver, pts, a, b, zero_diag=False)
    b_got = solver._bound_vortex_tensor(pts, a, b, zero_diag=False)
    assert np.allclose(b_got, b_ref, rtol=1.0e-12, atol=1.0e-12)

    bm_ref = _ref_bound_vortex_tensor(solver, mids, a, b, zero_diag=True)
    bm_got = solver._bound_vortex_tensor(mids, a, b, zero_diag=True)
    assert np.allclose(bm_got, bm_ref, rtol=1.0e-12, atol=1.0e-12)
    # Diagonal entries must be strictly zero when zero_diag=True
    diag_vals = bm_got[np.arange(len(panels)), np.arange(len(panels)), :]
    assert np.all(diag_vals == 0.0)

    # Full AIC and wake matrix parity
    aic_ref = np.sum((b_ref + t_ref) * norms[:, None, :], axis=-1)
    diag_scale = max(float(np.mean(np.abs(np.diag(aic_ref)))), 1.0e-12)
    aic_ref = aic_ref - np.eye(len(panels), dtype=np.float64) * (solver.tikhonov_reg * diag_scale)
    aic_got = solver._build_aic(panels, wake_dir=wake_dir)
    assert np.allclose(aic_got, aic_ref, rtol=1.0e-12, atol=1.0e-12)

    wake_ref = _ref_trailing_wake_tensor(solver, mids, a, b, wake_dir=wake_dir) + bm_ref
    wake_got = solver._build_wake_matrix(panels, wake_dir=wake_dir)
    assert np.allclose(wake_got, wake_ref, rtol=1.0e-12, atol=1.0e-12)
