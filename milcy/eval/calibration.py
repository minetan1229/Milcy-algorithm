"""Sim-to-Real physical calibration module from real-world flight test JSON logs.

Calibrates 4 physically identifiable residual parameters with hard physical bounds,
Huber robust loss + L2 MAP prior, and a Leave-One-Candidate-Out (LOCO) CV gate:
  1. cd0_bias        in [-0.010, +0.050]  (parasitic/interference drag offset; cd0 >= 0.012)
  2. cl_alpha_scale  in [ 0.75,   1.15 ]  (low-Re lift-slope scaling; cl_alpha <= 2*pi)
  3. cm0_bias        in [-0.04,  +0.04 ]  (systematic hand-fold pitch trim bias)
  4. stiffness_scale in [ 0.35,   2.00 ]  (aeroelastic bending stiffness multiplier)

CLI usage:
    python -m milcy.eval.calibration --log real_flights.json --out config/sim2real_calibration.yaml
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml
from scipy.optimize import minimize

from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar
from milcy.interfaces import (
    AircraftCandidate,
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter

# Hard physical bounds for the 4 identifiable residual parameters
CD0_BIAS_BOUNDS: Tuple[float, float] = (-0.010, 0.050)
CL_ALPHA_SCALE_BOUNDS: Tuple[float, float] = (0.75, 1.15)
CM0_BIAS_BOUNDS: Tuple[float, float] = (-0.04, 0.04)
STIFFNESS_SCALE_BOUNDS: Tuple[float, float] = (0.35, 2.00)


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def _huber(r: float, delta: float = 1.0) -> float:
    ar = abs(r)
    if ar <= delta:
        return 0.5 * ar * ar
    return delta * (ar - 0.5 * delta)


@dataclass(frozen=True)
class CalibrationProfile:
    """Physically bounded Sim-to-Real residual calibration parameters."""

    cd0_bias: float = 0.0
    cl_alpha_scale: float = 1.0
    cm0_bias: float = 0.0
    stiffness_scale: float = 1.0
    source_trials: int = 0
    loco_mae_before: float = 0.0
    loco_mae_after: float = 0.0
    accepted: bool = True

    def clamped(self) -> "CalibrationProfile":
        return CalibrationProfile(
            cd0_bias=_clamp(self.cd0_bias, *CD0_BIAS_BOUNDS),
            cl_alpha_scale=_clamp(self.cl_alpha_scale, *CL_ALPHA_SCALE_BOUNDS),
            cm0_bias=_clamp(self.cm0_bias, *CM0_BIAS_BOUNDS),
            stiffness_scale=_clamp(self.stiffness_scale, *STIFFNESS_SCALE_BOUNDS),
            source_trials=int(self.source_trials),
            loco_mae_before=float(self.loco_mae_before),
            loco_mae_after=float(self.loco_mae_after),
            accepted=bool(self.accepted),
        )

    def apply_to_polar(self, polar: VLMPolar) -> VLMPolar:
        """Apply calibrated residual offsets while enforcing hard physical limits."""
        c = self.clamped()
        new_cd0 = max(0.012, float(polar.cd0) + c.cd0_bias)
        new_cl_alpha = float(np.clip(float(polar.cl_alpha) * c.cl_alpha_scale, 0.3, 2.0 * math.pi))
        new_cm0 = float(polar.cm0) + c.cm0_bias
        return replace(
            polar,
            cd0=new_cd0,
            cl_alpha=new_cl_alpha,
            cm0=new_cm0,
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self.clamped())

    def to_yaml(self, path: Path | str) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CalibrationProfile":
        return cls(
            cd0_bias=float(data.get("cd0_bias", 0.0)),
            cl_alpha_scale=float(data.get("cl_alpha_scale", 1.0)),
            cm0_bias=float(data.get("cm0_bias", 0.0)),
            stiffness_scale=float(data.get("stiffness_scale", 1.0)),
            source_trials=int(data.get("source_trials", 0)),
            loco_mae_before=float(data.get("loco_mae_before", 0.0)),
            loco_mae_after=float(data.get("loco_mae_after", 0.0)),
            accepted=bool(data.get("accepted", True)),
        ).clamped()

    @classmethod
    def from_yaml(cls, path: Path | str) -> "CalibrationProfile":
        p = Path(path)
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return cls()
        return cls.from_dict(raw)


@dataclass(frozen=True)
class RealFlightTrial:
    """Single real-world hand-launch test observation linked to an aircraft candidate."""

    candidate: AircraftCandidate
    launch_speed_mps: float
    launch_altitude_m: float
    flight_time_s: float
    distance_m: float
    launch_pitch_deg: float = 0.0
    stall_observed: bool = False
    wing_flex_observed: bool = False


@dataclass(frozen=True)
class CalibrationResult:
    """Outcome of Sim-to-Real calibration including LOCO cross-validation audit."""

    profile: CalibrationProfile
    accepted: bool
    reason: str
    train_mae_before: float
    train_mae_after: float
    loco_mae_before: float
    loco_mae_after: float


def config_from_dict(cfg_dict: Dict[str, Any]) -> ParametricOrigamiConfig:
    """Reconstruct ``ParametricOrigamiConfig`` from an exported elite JSON config dict."""
    nose_d = cfg_dict.get("nose", {})
    keel_d = cfg_dict.get("keel", {})
    wing_d = cfg_dict.get("wing", {})
    angles = nose_d.get("fold_angles_deg", (180.0, -180.0, 180.0, -180.0))
    nose = ParametricNoseSpec(
        fold_count=int(nose_d.get("fold_count", 4)),
        taper_ratio=float(nose_d.get("taper_ratio", 0.65)),
        nose_length_ratio=float(nose_d.get("nose_length_ratio", 0.28)),
        nose_ballast_g=float(nose_d.get("nose_ballast_g", 0.0)),
        fold_angles_deg=tuple(float(a) for a in angles),
    )
    keel = ParametricKeelSpec(
        keel_depth_ratio=float(keel_d.get("keel_depth_ratio", 0.08)),
        has_lock_fold=bool(keel_d.get("has_lock_fold", True)),
        lock_fold_angle_deg=float(keel_d.get("lock_fold_angle_deg", 180.0)),
        keel_layers=int(keel_d.get("keel_layers", 4)),
        crease_offset_u=float(keel_d.get("crease_offset_u", 0.5)),
    )
    wing = ParametricWingSpec(
        wingspan_ratio=float(wing_d.get("wingspan_ratio", 0.75)),
        dihedral_deg=float(wing_d.get("dihedral_deg", 3.5)),
        elevon_left_deg=float(wing_d.get("elevon_left_deg", 2.0)),
        elevon_right_deg=float(wing_d.get("elevon_right_deg", 2.0)),
        winglet_angle_deg=float(wing_d.get("winglet_angle_deg", 45.0)),
        has_winglet=bool(wing_d.get("has_winglet", True)),
    )
    return ParametricOrigamiConfig(
        nose=nose,
        keel=keel,
        wing=wing,
        paper_gsm=float(cfg_dict.get("paper_gsm", 100.0)),
    )


def load_real_flight_log(
    log_path: Path | str,
    adapter: Optional[OrigamiAdapter] = None,
) -> List[RealFlightTrial]:
    """Load real-world flight trials from a JSON log file."""
    lp = Path(log_path)
    raw = json.loads(lp.read_text(encoding="utf-8"))
    adp = adapter or OrigamiAdapter()
    cand_cache: Dict[str, AircraftCandidate] = {}
    trials: List[RealFlightTrial] = []

    for idx, entry in enumerate(raw.get("trials", [])):
        elite_path_str = entry.get("elite_json")
        if elite_path_str:
            ep = Path(elite_path_str)
            if not ep.is_absolute():
                ep = (lp.parent / ep).resolve() if (lp.parent / ep).exists() else ep
            cache_key = str(ep)
            if cache_key not in cand_cache:
                elite_data = json.loads(ep.read_text(encoding="utf-8"))
                cfg = config_from_dict(elite_data["config"])
                cid = str(elite_data.get("candidate_id", f"real-cand-{idx}"))
                cand_cache[cache_key] = adp.compile_candidate(cfg, candidate_id=cid)
            cand = cand_cache[cache_key]
        elif "config" in entry:
            cid = str(entry.get("candidate_id", f"real-cand-{idx}"))
            if cid not in cand_cache:
                cand_cache[cid] = adp.compile_candidate(config_from_dict(entry["config"]), candidate_id=cid)
            cand = cand_cache[cid]
        else:
            raise ValueError(f"Trial {idx} must provide either 'elite_json' or 'config'")

        trials.append(
            RealFlightTrial(
                candidate=cand,
                launch_speed_mps=float(entry.get("launch_speed_mps", 8.0)),
                launch_altitude_m=float(entry.get("launch_altitude_m", 1.5)),
                launch_pitch_deg=float(entry.get("launch_pitch_deg", 0.0)),
                flight_time_s=float(entry["flight_time_s"]),
                distance_m=float(entry["distance_m"]),
                stall_observed=bool(entry.get("stall_observed", False)),
                wing_flex_observed=bool(entry.get("wing_flex_observed", False)),
            )
        )
    return trials


class SimToRealCalibrator:
    """Fits physically bounded Sim-to-Real residuals via Huber MAP + LOCO CV gate."""

    def __init__(
        self,
        benchmark: Optional[Any] = None,
        sim: Optional[LightweightFlight6DoF] = None,
        duration_s: float = 6.0,
        dt: float = 0.002,
        prior_reg: float = 0.08,
        device: str = "cpu",
    ) -> None:
        from milcy.aero.benchmark import DeterministicFlightBenchmark

        self.benchmark = benchmark or DeterministicFlightBenchmark(
            duration_s=duration_s, dt=dt, device=device, perturbation_weight=0.0
        )
        self.sim = sim or self.benchmark.sim
        self.duration_s = float(duration_s)
        self.dt = float(dt)
        self.prior_reg = float(prior_reg)

    def _simulate_trials(
        self,
        trials: Sequence[RealFlightTrial],
        base_polars: Sequence[VLMPolar],
        profile: CalibrationProfile,
    ) -> List[Tuple[float, float, bool]]:
        """Simulate all trials in one vectorized batch under ``profile``."""
        polars: List[VLMPolar] = []
        masses: List[float] = []
        inertias: List[Optional[Tuple[float, float, float]]] = []
        speeds: List[float] = []
        pitches: List[float] = []
        alts: List[float] = []

        for t, base_p in zip(trials, base_polars):
            geom = t.candidate.geometry
            assert geom is not None
            cal_p = profile.apply_to_polar(base_p)
            tip_ratio, flex_dih, _ = self.benchmark.compute_aeroelastic_flex(
                t.candidate,
                cal_p,
                speed_mps=t.launch_speed_mps,
                stiffness_scale=profile.stiffness_scale,
            )
            cal_p_flex = replace(
                cal_p,
                dihedral_deg=cal_p.dihedral_deg + flex_dih,
                cd0=cal_p.cd0 + 0.004 * min(tip_ratio, 0.5),
            )
            polars.append(cal_p_flex)
            masses.append(geom.mass_kg)
            inertias.append(geom.inertia_kg_m2)
            speeds.append(t.launch_speed_mps)
            pitches.append(t.launch_pitch_deg)
            alts.append(t.launch_altitude_m)

        summaries = self.sim.simulate_batch(
            polars=polars,
            masses_kg=masses,
            launch_speeds_mps=speeds,
            launch_pitches_deg=pitches,
            launch_altitudes_m=alts,
            duration_s=self.duration_s,
            dt=self.dt,
            inertias_kg_m2=inertias,
        )
        return [(s.flight_time_s, s.distance_m, s.steady_glide_fraction < 0.35) for s in summaries]

    def _mae(
        self,
        trials: Sequence[RealFlightTrial],
        base_polars: Sequence[VLMPolar],
        profile: CalibrationProfile,
    ) -> float:
        preds = self._simulate_trials(trials, base_polars, profile)
        errs: List[float] = []
        for t, (pt, pd, _) in zip(trials, preds):
            et = abs(pt - t.flight_time_s) / max(t.flight_time_s, 0.5)
            ed = abs(pd - t.distance_m) / max(t.distance_m, 2.0)
            errs.append(0.5 * (et + ed))
        return float(np.mean(errs)) if errs else 0.0

    def _fit_theta(
        self,
        trials: Sequence[RealFlightTrial],
        base_polars: Sequence[VLMPolar],
        max_evals: int = 55,
    ) -> CalibrationProfile:
        bounds = [
            CD0_BIAS_BOUNDS,
            CL_ALPHA_SCALE_BOUNDS,
            CM0_BIAS_BOUNDS,
            STIFFNESS_SCALE_BOUNDS,
        ]
        theta0 = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float64)
        prior_scales = np.array([0.025, 0.15, 0.025, 0.50], dtype=np.float64)

        def objective(theta: np.ndarray) -> float:
            prof = CalibrationProfile(
                cd0_bias=float(theta[0]),
                cl_alpha_scale=float(theta[1]),
                cm0_bias=float(theta[2]),
                stiffness_scale=float(theta[3]),
            ).clamped()
            preds = self._simulate_trials(trials, base_polars, prof)
            loss = 0.0
            for t, (pt, pd, pred_stall) in zip(trials, preds):
                rt = (pt - t.flight_time_s) / max(0.35, 0.20 * t.flight_time_s)
                rd = (pd - t.distance_m) / max(1.0, 0.20 * t.distance_m)
                loss += _huber(rt, delta=1.5) + _huber(rd, delta=1.5)
                if bool(pred_stall) != bool(t.stall_observed):
                    loss += 0.25
            loss /= max(1, len(trials))
            reg = self.prior_reg * float(np.sum(((theta - theta0) / prior_scales) ** 2))
            return float(loss + reg)

        init_simplex = np.vstack([
            theta0,
            theta0 + np.array([0.020, 0.0, 0.0, 0.0]),
            theta0 + np.array([0.0, -0.08, 0.0, 0.0]),
            theta0 + np.array([0.0, 0.0, 0.015, 0.0]),
            theta0 + np.array([0.0, 0.0, 0.0, -0.25]),
        ])
        res = minimize(
            objective,
            x0=theta0,
            method="Nelder-Mead",
            bounds=bounds,
            options={"initial_simplex": init_simplex, "maxfev": max(15, int(max_evals)), "xatol": 1e-3, "fatol": 1e-3},
        )
        best = res.x if res.x is not None else theta0
        return CalibrationProfile(
            cd0_bias=float(best[0]),
            cl_alpha_scale=float(best[1]),
            cm0_bias=float(best[2]),
            stiffness_scale=float(best[3]),
            source_trials=len(trials),
        ).clamped()

    def fit(
        self,
        trials: Sequence[RealFlightTrial],
        max_evals: int = 55,
        min_loco_improvement: float = 0.01,
    ) -> CalibrationResult:
        """Fit calibration parameters and gate acceptance via Leave-One-Candidate-Out CV."""
        valid_trials = [t for t in trials if t.candidate.geometry is not None]
        if not valid_trials:
            default = CalibrationProfile(accepted=False)
            return CalibrationResult(
                profile=default,
                accepted=False,
                reason="No valid trials with compiled geometry",
                train_mae_before=0.0,
                train_mae_after=0.0,
                loco_mae_before=0.0,
                loco_mae_after=0.0,
            )

        base_polars = [
            self.benchmark.build_polar(t.candidate, speed_mps=t.launch_speed_mps)
            for t in valid_trials
        ]
        identity = CalibrationProfile(source_trials=len(valid_trials))
        train_before = self._mae(valid_trials, base_polars, identity)
        fitted = self._fit_theta(valid_trials, base_polars, max_evals=max_evals)
        train_after = self._mae(valid_trials, base_polars, fitted)

        # Leave-One-Candidate-Out CV gate when >= 2 distinct candidates exist
        cand_ids = sorted({t.candidate.candidate_id for t in valid_trials})
        if len(cand_ids) >= 2:
            fold_before: List[float] = []
            fold_after: List[float] = []
            for hold_cid in cand_ids:
                tr_idx = [i for i, t in enumerate(valid_trials) if t.candidate.candidate_id != hold_cid]
                va_idx = [i for i, t in enumerate(valid_trials) if t.candidate.candidate_id == hold_cid]
                tr_t = [valid_trials[i] for i in tr_idx]
                tr_p = [base_polars[i] for i in tr_idx]
                va_t = [valid_trials[i] for i in va_idx]
                va_p = [base_polars[i] for i in va_idx]
                fold_prof = self._fit_theta(tr_t, tr_p, max_evals=max(25, max_evals // 2))
                fold_before.append(self._mae(va_t, va_p, identity))
                fold_after.append(self._mae(va_t, va_p, fold_prof))
            loco_before = float(np.mean(fold_before))
            loco_after = float(np.mean(fold_after))
            accepted = (loco_before - loco_after) >= min_loco_improvement
            reason = (
                "Accepted: LOCO CV MAE improved"
                if accepted
                else f"Rejected: LOCO CV MAE did not improve by >= {min_loco_improvement:.3f}"
            )
        else:
            loco_before = train_before
            loco_after = train_after
            accepted = (train_before - train_after) >= min_loco_improvement
            reason = (
                "Accepted (single-candidate fit improved MAE)"
                if accepted
                else "Rejected: training MAE did not improve sufficiently"
            )

        final_profile = (
            replace(
                fitted,
                loco_mae_before=loco_before,
                loco_mae_after=loco_after,
                accepted=True,
            )
            if accepted
            else replace(
                identity,
                loco_mae_before=loco_before,
                loco_mae_after=loco_after,
                accepted=False,
            )
        )
        return CalibrationResult(
            profile=final_profile,
            accepted=accepted,
            reason=reason,
            train_mae_before=train_before,
            train_mae_after=train_after,
            loco_mae_before=loco_before,
            loco_mae_after=loco_after,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate Milcy VLM/6DoF physics from real flight JSON logs")
    parser.add_argument("--log", type=str, required=True, help="Path to real flight JSON log")
    parser.add_argument("--out", type=str, default="config/sim2real_calibration.yaml", help="Output YAML path")
    parser.add_argument("--max-evals", type=int, default=55, help="Optimizer max evaluations")
    parser.add_argument("--device", type=str, default="cpu", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    trials = load_real_flight_log(args.log)
    calibrator = SimToRealCalibrator(device=args.device)
    res = calibrator.fit(trials, max_evals=args.max_evals)
    res.profile.to_yaml(args.out)
    print(
        json.dumps(
            {
                "accepted": res.accepted,
                "reason": res.reason,
                "train_mae_before": res.train_mae_before,
                "train_mae_after": res.train_mae_after,
                "loco_mae_before": res.loco_mae_before,
                "loco_mae_after": res.loco_mae_after,
                "profile": res.profile.to_dict(),
                "output_yaml": args.out,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
