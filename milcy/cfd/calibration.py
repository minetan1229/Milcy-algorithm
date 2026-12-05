"""CFD-to-VLM/6DoF multi-fidelity calibration profile, Huber fitter, and holdout validator."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from milcy.aero.aero_model import (
    evaluate_attached_aero,
    induced_k_effective,
    low_ar_cl_scale,
    polhamus_kv_effective,
)

DEFAULT_CALIBRATION_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "cfd_calibration.json"


@dataclass(frozen=True)
class CFDCalibrationProfile:
    """Versioned calibration parameters bridging 3D VLM+6DoF to viscous 3D CFD."""

    version: str = "1.0-low-ar-viscous-baseline"
    source: str = "helmbold_polhamus_low_re_baseline"
    # Low-AR linear lift slope correction: blends VLM CL_alpha toward Helmbold/viscous low-AR slope
    low_ar_cl_alpha_blend: float = 0.85
    # Polhamus leading-edge vortex lift coefficient Kv for low-AR delta wings (C_Lv = Kv * sin^2(a) * cos(a))
    polhamus_kv: float = 0.85
    # Viscous form + fold-step + blunt-nose drag calibration (eliminates cd0=0.0180 floor-lock)
    cd0_form_offset: float = 0.016
    cd0_layer_drag: float = 0.0012
    cd0_re_ref: float = 1.2e5
    cd0_re_exp: float = 0.35
    # Realistic upper cap on Oswald span efficiency e_eff (prevents ideal 1/(pi*AR) floor-lock)
    oswald_efficiency_cap: float = 0.82
    # Pitch moment & aerodynamic center calibration from viscous CFD
    cl0_bias: float = 0.0
    cm0_bias: float = 0.0
    x_ac_shift_c: float = 0.0
    stall_alpha_offset_deg: float = 0.0
    # Empirical baseline damping scales used by VLM strip-theory damping derivatives
    cm_q_base: float = -0.95
    cl_p_base: float = -0.50
    cn_r_base: float = -0.22

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CFDCalibrationProfile":
        valid_keys = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)


@dataclass(frozen=True)
class CFDCalibrationPoint:
    """Single viscous 3D CFD reference observation paired with raw VLM predictions."""

    candidate_id: str
    ar: float
    speed_mps: float
    alpha_deg: float
    vlm_cl: float
    vlm_cd: float
    vlm_cm: float
    cfd_cl: float
    cfd_cd: float
    cfd_cm: float
    reynolds: float = 1.0e5
    layer_count: int = 4
    nose_thickness_m: float = 0.0
    ref_chord_m: float = 0.25
    vlm_cd0: Optional[float] = None
    vlm_cdi: Optional[float] = None
    vlm_x_ac_rel: Optional[float] = None


def load_calibration_profile(path: Optional[Path] = None) -> CFDCalibrationProfile:
    """Load CFDCalibrationProfile from JSON, falling back to physics-grounded defaults."""
    target = Path(path) if path is not None else DEFAULT_CALIBRATION_PATH
    if not target.exists():
        return CFDCalibrationProfile()
    raw = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return CFDCalibrationProfile()
    return CFDCalibrationProfile.from_dict(raw)


def save_calibration_profile(profile: CFDCalibrationProfile, path: Optional[Path] = None) -> Path:
    """Persist CFDCalibrationProfile as formatted JSON."""
    target = Path(path) if path is not None else DEFAULT_CALIBRATION_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(profile.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return target


def _predict_point(pt: CFDCalibrationPoint, prof: CFDCalibrationProfile) -> Tuple[float, float, float]:
    """Apply calibration profile to a raw VLM point via shared aero_model SSOT."""
    a_rad = math.radians(pt.alpha_deg)
    ar = max(pt.ar, 0.2)
    cl_scale = low_ar_cl_scale(ar, prof.low_ar_cl_alpha_blend)
    kv_eff = polhamus_kv_effective(ar, prof.polhamus_kv)

    re_ratio = max(prof.cd0_re_ref / max(pt.reynolds, 5.0e3), 0.25) ** prof.cd0_re_exp
    cd0_thick = 0.20 * max(0.0, (float(pt.nose_thickness_m) - 0.0020) / max(float(pt.ref_chord_m), 1.0e-3))
    cd0_add = max(0.0, prof.cd0_form_offset * re_ratio + prof.cd0_layer_drag * max(0, pt.layer_count - 2) + cd0_thick)
    if pt.vlm_cd0 is not None:
        cd0_base = max(float(pt.vlm_cd0), 0.0)
        vlm_cdi_est = max(pt.vlm_cd - cd0_base, 0.0)
        if abs(pt.vlm_cl) > 1.0e-3 and vlm_cdi_est > 1.0e-6:
            e_vlm = max(0.35, min(1.15, (pt.vlm_cl ** 2) / (math.pi * ar * vlm_cdi_est)))
        else:
            e_vlm = 0.85
    elif pt.vlm_cdi is not None:
        vlm_cdi_est = max(float(pt.vlm_cdi), 0.0)
        cd0_base = max(pt.vlm_cd - vlm_cdi_est, 0.0)
        if abs(pt.vlm_cl) > 1.0e-3 and vlm_cdi_est > 1.0e-6:
            e_vlm = max(0.35, min(1.15, (pt.vlm_cl ** 2) / (math.pi * ar * vlm_cdi_est)))
        else:
            e_vlm = 0.85
    else:
        cd0_base = max(pt.vlm_cd - (pt.vlm_cl ** 2) / (math.pi * 0.78 * ar), 0.0)
        e_vlm = 0.85

    k_eff = induced_k_effective(ar, prof.oswald_efficiency_cap, e_vlm)
    cl_lin = pt.vlm_cl * cl_scale + prof.cl0_bias
    cm_lin = pt.vlm_cm * cl_scale + prof.cm0_bias + prof.x_ac_shift_c * cl_lin
    x_ac_rel = (float(pt.vlm_x_ac_rel) if pt.vlm_x_ac_rel is not None else 0.0) + prof.x_ac_shift_c

    pred_cl, _, pred_cd, pred_cm = evaluate_attached_aero(
        alpha=a_rad,
        cl_lin=cl_lin,
        cm_lin=cm_lin,
        cd0=cd0_base + cd0_add,
        induced_k=k_eff,
        polhamus_kv=kv_eff,
        x_ac_rel=x_ac_rel,
        polhamus_cm_coeff=0.08,
        cl_max=None,
        xp=np,
    )
    return float(pred_cl), float(pred_cd), float(pred_cm)


def _spearman_rank_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Compute Spearman rank correlation coefficient without external dependencies."""
    n = len(xs)
    if n < 2:
        return 1.0

    def _ranks(vals: Sequence[float]) -> np.ndarray:
        arr = np.asarray(vals, dtype=float)
        order = np.argsort(arr, kind="mergesort")
        ranks = np.empty(n, dtype=float)
        i = 0
        while i < n:
            j = i
            while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
                j += 1
            avg_rank = 0.5 * (i + j)
            ranks[order[i : j + 1]] = avg_rank
            i = j + 1
        return ranks

    rx = _ranks(xs)
    ry = _ranks(ys)
    rx = rx - np.mean(rx)
    ry = ry - np.mean(ry)
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    if denom < 1.0e-12:
        return 0.0
    return float(np.dot(rx, ry) / denom)


def evaluate_calibration_holdout(
    points: Sequence[CFDCalibrationPoint],
    profile: CFDCalibrationProfile,
) -> Dict[str, float]:
    """Evaluate calibrated VLM accuracy and ranking fidelity against CFD reference points."""
    if not points:
        return {
            "count": 0.0,
            "cl_rmse": 0.0,
            "cd_rmse": 0.0,
            "cm_rmse": 0.0,
            "ld_spearman_rho": 0.0,
            "cm_sign_agreement": 0.0,
        }

    cl_errs: List[float] = []
    cd_errs: List[float] = []
    cm_errs: List[float] = []
    pred_lds: List[float] = []
    cfd_lds: List[float] = []
    sign_ok = 0

    for pt in points:
        pcl, pcd, pcm = _predict_point(pt, profile)
        cl_errs.append(pcl - pt.cfd_cl)
        cd_errs.append(pcd - pt.cfd_cd)
        cm_errs.append(pcm - pt.cfd_cm)
        pred_lds.append(pcl / max(pcd, 1.0e-4))
        cfd_lds.append(pt.cfd_cl / max(pt.cfd_cd, 1.0e-4))
        if (pcm >= 0.0 and pt.cfd_cm >= 0.0) or (pcm < 0.0 and pt.cfd_cm < 0.0):
            sign_ok += 1

    return {
        "count": float(len(points)),
        "cl_rmse": float(np.sqrt(np.mean(np.square(cl_errs)))),
        "cd_rmse": float(np.sqrt(np.mean(np.square(cd_errs)))),
        "cm_rmse": float(np.sqrt(np.mean(np.square(cm_errs)))),
        "ld_spearman_rho": _spearman_rank_corr(pred_lds, cfd_lds),
        "cm_sign_agreement": float(sign_ok) / float(len(points)),
    }


def fit_calibration_from_cfd_dataset(
    points: Sequence[CFDCalibrationPoint],
    base: Optional[CFDCalibrationProfile] = None,
    _run_cv: bool = True,
) -> Tuple[CFDCalibrationProfile, Dict[str, float]]:
    """Fit CFDCalibrationProfile parameters to viscous CFD points via robust Huber least-squares."""
    from scipy.optimize import least_squares

    init_prof = base or CFDCalibrationProfile()
    if not points:
        return init_prof, evaluate_calibration_holdout(points, init_prof)

    x0 = np.array(
        [
            init_prof.low_ar_cl_alpha_blend,
            init_prof.polhamus_kv,
            init_prof.cd0_form_offset,
            init_prof.oswald_efficiency_cap,
            init_prof.cl0_bias,
            init_prof.cm0_bias,
            init_prof.x_ac_shift_c,
        ],
        dtype=float,
    )
    lb = np.array([0.0, 0.0, 0.0, 0.45, -0.20, -0.15, -0.25], dtype=float)
    ub = np.array([1.0, 2.5, 0.12, 0.95, 0.25, 0.15, 0.25], dtype=float)

    def _profile_from_vec(vec: np.ndarray) -> CFDCalibrationProfile:
        return CFDCalibrationProfile(
            version="1.1-cfd-fitted",
            source="openfoam_huber_fit",
            low_ar_cl_alpha_blend=float(vec[0]),
            polhamus_kv=float(vec[1]),
            cd0_form_offset=float(vec[2]),
            cd0_layer_drag=init_prof.cd0_layer_drag,
            cd0_re_ref=init_prof.cd0_re_ref,
            cd0_re_exp=init_prof.cd0_re_exp,
            oswald_efficiency_cap=float(vec[3]),
            cl0_bias=float(vec[4]),
            cm0_bias=float(vec[5]),
            x_ac_shift_c=float(vec[6]),
            stall_alpha_offset_deg=init_prof.stall_alpha_offset_deg,
            cm_q_base=init_prof.cm_q_base,
            cl_p_base=init_prof.cl_p_base,
            cn_r_base=init_prof.cn_r_base,
        )

    def _residuals(vec: np.ndarray) -> np.ndarray:
        prof = _profile_from_vec(vec)
        res: List[float] = []
        for pt in points:
            pcl, pcd, pcm = _predict_point(pt, prof)
            res.append(pcl - pt.cfd_cl)
            res.append(4.0 * (pcd - pt.cfd_cd))
            res.append(3.0 * (pcm - pt.cfd_cm))
        return np.asarray(res, dtype=float)

    opt = least_squares(_residuals, x0, bounds=(lb, ub), loss="huber", f_scale=0.05, max_nfev=250)
    fitted = _profile_from_vec(opt.x)
    metrics = evaluate_calibration_holdout(points, fitted)
    if _run_cv and len(points) >= 4:
        cv = evaluate_calibration_kfold(points, base=init_prof, parsimonious=False)
        metrics.update(cv)
    return fitted, metrics


def evaluate_calibration_kfold(
    points: Sequence[CFDCalibrationPoint],
    base: Optional[CFDCalibrationProfile] = None,
    active_params: Optional[Sequence[str]] = None,
    reg_weight: float = 0.01,
    k_folds: int = 5,
    parsimonious: bool = True,
) -> Dict[str, float]:
    """Compute out-of-sample K-fold cross-validation metrics to prevent training-error optimism."""
    n = len(points)
    if n < 2:
        return {"cv_cl_rmse": 0.0, "cv_cd_rmse": 0.0, "cv_cm_rmse": 0.0, "cv_ld_spearman_rho": 0.0}
    unique_cids = sorted({pt.candidate_id for pt in points})
    use_group_cv = len(unique_cids) >= 2
    folds = min(int(k_folds), len(unique_cids)) if use_group_cv else max(2, min(int(k_folds), n))
    cid_to_fold = {cid: idx % folds for idx, cid in enumerate(unique_cids)}
    cl_errs: List[float] = []
    cd_errs: List[float] = []
    cm_errs: List[float] = []
    pred_lds: List[float] = []
    cfd_lds: List[float] = []
    for f_idx in range(folds):
        if use_group_cv:
            val_pts = [pt for pt in points if cid_to_fold[pt.candidate_id] == f_idx]
            trn_pts = [pt for pt in points if cid_to_fold[pt.candidate_id] != f_idx]
        else:
            val_pts = [pt for idx, pt in enumerate(points) if idx % folds == f_idx]
            trn_pts = [pt for idx, pt in enumerate(points) if idx % folds != f_idx]
        if not val_pts or not trn_pts:
            continue
        if parsimonious:
            params_eff = PARSIMONIOUS_CFD_PARAMS if active_params is None else active_params
            prof, _ = fit_parsimonious_cfd_calibration(
                trn_pts, base=base, active_params=params_eff, reg_weight=reg_weight, _run_cv=False
            )
        else:
            prof, _ = fit_calibration_from_cfd_dataset(trn_pts, base=base, _run_cv=False)
        for pt in val_pts:
            pcl, pcd, pcm = _predict_point(pt, prof)
            cl_errs.append(pcl - pt.cfd_cl)
            cd_errs.append(pcd - pt.cfd_cd)
            cm_errs.append(pcm - pt.cfd_cm)
            pred_lds.append(pcl / max(pcd, 1.0e-4))
            cfd_lds.append(pt.cfd_cl / max(pt.cfd_cd, 1.0e-4))
    if not cl_errs:
        return {"cv_cl_rmse": 0.0, "cv_cd_rmse": 0.0, "cv_cm_rmse": 0.0, "cv_ld_spearman_rho": 0.0}
    return {
        "cv_cl_rmse": float(np.sqrt(np.mean(np.square(cl_errs)))),
        "cv_cd_rmse": float(np.sqrt(np.mean(np.square(cd_errs)))),
        "cv_cm_rmse": float(np.sqrt(np.mean(np.square(cm_errs)))),
        "cv_ld_spearman_rho": _spearman_rank_corr(pred_lds, cfd_lds),
    }


PARSIMONIOUS_CFD_PARAMS: Tuple[str, ...] = (
    "polhamus_kv",
    "cd0_form_offset",
    "oswald_efficiency_cap",
    "x_ac_shift_c",
)

_PARAM_BOUNDS_AND_PRIORS: Dict[str, Tuple[float, float, float, float]] = {
    "low_ar_cl_alpha_blend": (0.0, 1.0, 0.85, 0.35),
    "polhamus_kv": (0.0, 2.5, 1.10, 0.70),
    "cd0_form_offset": (0.005, 0.06, 0.014, 0.015),
    "oswald_efficiency_cap": (0.45, 0.90, 0.65, 0.20),
    "cl0_bias": (-0.20, 0.25, 0.0, 0.05),
    "cm0_bias": (-0.10, 0.10, 0.0, 0.03),
    "x_ac_shift_c": (-0.15, 0.15, 0.0, 0.08),
}


def fit_parsimonious_cfd_calibration(
    points: Sequence[CFDCalibrationPoint],
    base: Optional[CFDCalibrationProfile] = None,
    active_params: Sequence[str] = PARSIMONIOUS_CFD_PARAMS,
    reg_weight: float = 0.01,
    _run_cv: bool = True,
) -> Tuple[CFDCalibrationProfile, Dict[str, float]]:
    """Fit a parsimonious subset of physical CFD parameters via MAP-regularized Huber least-squares.

    Locks non-active parameters (e.g. cl0_bias=0, cm0_bias=0, low_ar_cl_alpha_blend=0.85)
    to prevent overfitting when calibrating against a compact OpenFOAM RANS dataset.
    """
    from dataclasses import replace
    from scipy.optimize import least_squares

    init_prof = base or CFDCalibrationProfile(
        low_ar_cl_alpha_blend=0.85,
        polhamus_kv=1.10,
        cd0_form_offset=0.014,
        cd0_layer_drag=0.0,
        oswald_efficiency_cap=0.60,
        cl0_bias=0.0,
        cm0_bias=0.0,
        x_ac_shift_c=-0.02,
    )
    param_names = [k for k in active_params if k in _PARAM_BOUNDS_AND_PRIORS]
    if not points or not param_names:
        return init_prof, evaluate_calibration_holdout(points, init_prof)

    x0 = np.array([float(getattr(init_prof, k)) for k in param_names], dtype=float)
    lb = np.array([_PARAM_BOUNDS_AND_PRIORS[k][0] for k in param_names], dtype=float)
    ub = np.array([_PARAM_BOUNDS_AND_PRIORS[k][1] for k in param_names], dtype=float)
    x0 = np.clip(x0, lb, ub)
    p_mean = np.array([_PARAM_BOUNDS_AND_PRIORS[k][2] for k in param_names], dtype=float)
    p_sig = np.array([_PARAM_BOUNDS_AND_PRIORS[k][3] for k in param_names], dtype=float)

    def _profile_from_vec(vec: np.ndarray) -> CFDCalibrationProfile:
        updates = {k: float(v) for k, v in zip(param_names, vec)}
        return replace(
            init_prof,
            version=f"1.3-openfoam-{len(param_names)}param-map",
            source="openfoam_parsimonious_map_fit",
            **updates,
        )

    def _huber_equiv(r: float, delta: float = 0.05) -> float:
        ar_val = abs(r)
        if ar_val <= delta:
            return r
        return math.copysign(math.sqrt(2.0 * delta * ar_val - delta * delta), r)

    def _residuals(vec: np.ndarray) -> np.ndarray:
        prof = _profile_from_vec(vec)
        res: List[float] = []
        for pt in points:
            pcl, pcd, pcm = _predict_point(pt, prof)
            res.append(_huber_equiv(pcl - pt.cfd_cl))
            res.append(_huber_equiv(4.0 * (pcd - pt.cfd_cd)))
            res.append(_huber_equiv(3.0 * (pcm - pt.cfd_cm)))
        # Keep Gaussian MAP prior strictly quadratic outside Huber clipping
        if reg_weight > 0.0:
            for i in range(len(param_names)):
                res.append(float(reg_weight) * (float(vec[i]) - float(p_mean[i])) / float(p_sig[i]))
        return np.asarray(res, dtype=float)

    opt = least_squares(_residuals, x0, bounds=(lb, ub), loss="linear", max_nfev=300)
    fitted = _profile_from_vec(opt.x)
    metrics = evaluate_calibration_holdout(points, fitted)
    active_bounds = sum(
        1
        for v, lo, hi in zip(opt.x, lb, ub)
        if (v - lo) <= 1.0e-5 * max(hi - lo, 1.0) or (hi - v) <= 1.0e-5 * max(hi - lo, 1.0)
    )
    metrics["active_bound_count"] = float(active_bounds)
    if _run_cv and len(points) >= 4:
        cv = evaluate_calibration_kfold(
            points, base=init_prof, active_params=param_names, reg_weight=reg_weight, parsimonious=True
        )
        metrics.update(cv)
    return fitted, metrics


def evaluate_calibration_nested_loocv(
    points: Sequence[CFDCalibrationPoint],
    base: Optional[CFDCalibrationProfile] = None,
    active_params: Optional[Sequence[str]] = None,
    reg_grid: Sequence[float] = (0.002, 0.01, 0.05, 0.15),
) -> Dict[str, Any]:
    """Hyperparameter-leak-free Nested Leave-One-Airframe-Out Cross-Validation.

    Outer loop holds out one complete airframe (``candidate_id``). Inner loop selects
    ``reg_weight`` from ``reg_grid`` strictly on the remaining N-1 airframes via group CV,
    refits on those N-1 airframes, and evaluates on the unseen outer airframe.
    """
    unique_cids = sorted({pt.candidate_id for pt in points})
    if len(unique_cids) < 2:
        return {
            "nested_cv_count": 0,
            "nested_cv_airframes": len(unique_cids),
            "cl_rmse": 0.0,
            "cd_rmse": 0.0,
            "cm_rmse": 0.0,
            "ld_spearman_rho": 0.0,
            "cm_sign_agreement": 0.0,
            "selected_reg_weights": [],
        }

    params_eff = PARSIMONIOUS_CFD_PARAMS if active_params is None else active_params
    grid_vals = [float(r) for r in reg_grid] if reg_grid else [0.01]
    cl_errs: List[float] = []
    cd_errs: List[float] = []
    cm_errs: List[float] = []
    pred_lds: List[float] = []
    cfd_lds: List[float] = []
    sign_ok = 0
    selected_regs: List[float] = []

    for held_cid in unique_cids:
        val_pts = [pt for pt in points if pt.candidate_id == held_cid]
        trn_pts = [pt for pt in points if pt.candidate_id != held_cid]
        if not val_pts or not trn_pts:
            continue

        trn_cids = sorted({pt.candidate_id for pt in trn_pts})
        best_reg = grid_vals[0]
        if len(trn_cids) >= 2 and len(grid_vals) > 1:
            best_loss = float("inf")
            for cand_reg in grid_vals:
                inner = evaluate_calibration_kfold(
                    trn_pts,
                    base=base,
                    active_params=params_eff,
                    reg_weight=cand_reg,
                    k_folds=len(trn_cids),
                    parsimonious=True,
                )
                loss = (
                    inner["cv_cl_rmse"]
                    + 4.0 * inner["cv_cd_rmse"]
                    + 3.0 * inner["cv_cm_rmse"]
                )
                if loss < best_loss:
                    best_loss = loss
                    best_reg = cand_reg
        selected_regs.append(best_reg)

        prof, _ = fit_parsimonious_cfd_calibration(
            trn_pts,
            base=base,
            active_params=params_eff,
            reg_weight=best_reg,
            _run_cv=False,
        )
        for pt in val_pts:
            pcl, pcd, pcm = _predict_point(pt, prof)
            cl_errs.append(pcl - pt.cfd_cl)
            cd_errs.append(pcd - pt.cfd_cd)
            cm_errs.append(pcm - pt.cfd_cm)
            pred_lds.append(pcl / max(pcd, 1.0e-4))
            cfd_lds.append(pt.cfd_cl / max(pt.cfd_cd, 1.0e-4))
            if (pcm >= 0.0 and pt.cfd_cm >= 0.0) or (pcm < 0.0 and pt.cfd_cm < 0.0):
                sign_ok += 1

    if not cl_errs:
        return {
            "nested_cv_count": 0,
            "nested_cv_airframes": len(unique_cids),
            "cl_rmse": 0.0,
            "cd_rmse": 0.0,
            "cm_rmse": 0.0,
            "ld_spearman_rho": 0.0,
            "cm_sign_agreement": 0.0,
            "selected_reg_weights": selected_regs,
        }

    return {
        "nested_cv_count": len(cl_errs),
        "nested_cv_airframes": len(unique_cids),
        "cl_rmse": float(np.sqrt(np.mean(np.square(cl_errs)))),
        "cd_rmse": float(np.sqrt(np.mean(np.square(cd_errs)))),
        "cm_rmse": float(np.sqrt(np.mean(np.square(cm_errs)))),
        "ld_spearman_rho": _spearman_rank_corr(pred_lds, cfd_lds),
        "cm_sign_agreement": float(sign_ok) / float(len(cl_errs)),
        "selected_reg_weights": selected_regs,
    }
