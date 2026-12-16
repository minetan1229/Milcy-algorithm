#!/usr/bin/env python3
"""Issue #87 strict CFD V&V suite generator & forced-pitch harmonic Cm_q + Cm_alpha_dot identifier."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from milcy.cfd.openfoam_case import generate_openfoam_case


def identify_cmq_from_pitch_time_series(
    times_s: Sequence[float],
    cm_values: Sequence[float],
    *,
    amplitude_deg: float,
    freq_hz: float,
    speed_mps: float,
    ref_chord_m: float,
    discard_cycles: float = 1.0,
) -> Dict[str, float]:
    """Identify (Cm0, Cm_alpha, Cm_q + Cm_alpha_dot) via harmonic Fourier projection of forced pitch oscillation.

    Assumes OpenFOAM `oscillatingRotatingMotion` pitch angle:
        theta(t) = A * sin(omega * t),   q(t) = A * omega * cos(omega * t)
        Cm(t) = Cm0 + Cm_alpha * A * sin(omega * t) + (Cm_q + Cm_alpha_dot) * (c / (2 U)) * A * omega * cos(omega * t)
    """
    t = np.asarray(times_s, dtype=np.float64)
    cm = np.asarray(cm_values, dtype=np.float64)
    if t.ndim != 1 or cm.ndim != 1 or len(t) != len(cm) or len(t) < 8:
        raise ValueError("times_s and cm_values must be 1D arrays of equal length >= 8")
    if not (amplitude_deg > 0.0 and freq_hz > 0.0 and speed_mps > 0.0 and ref_chord_m > 0.0):
        raise ValueError("amplitude_deg, freq_hz, speed_mps, and ref_chord_m must all be > 0")

    period = 1.0 / float(freq_hz)
    t_start = float(t[0]) + max(0.0, float(discard_cycles)) * period
    mask = t >= t_start
    if int(np.count_nonzero(mask)) < 8:
        mask = np.ones_like(t, dtype=bool)
    t_fit = t[mask]
    cm_fit = cm[mask]

    amp_rad = math.radians(float(amplitude_deg))
    omega = 2.0 * math.pi * float(freq_hz)
    k_red = omega * float(ref_chord_m) / (2.0 * float(speed_mps))

    # Least-squares harmonic fit handles non-uniform adaptive pimpleFoam time steps exactly
    X = np.column_stack(
        [
            np.ones_like(t_fit),
            amp_rad * np.sin(omega * t_fit),
            (amp_rad * k_red) * np.cos(omega * t_fit),
        ]
    )
    beta, _, _, _ = np.linalg.lstsq(X, cm_fit, rcond=None)
    cm_pred = X @ beta
    resid = cm_fit - cm_pred
    rmse = float(np.sqrt(np.mean(resid * resid)))
    ss_tot = float(np.sum((cm_fit - np.mean(cm_fit)) ** 2))
    r2 = 1.0 - float(np.sum(resid * resid)) / ss_tot if ss_tot > 1.0e-18 else 1.0

    return {
        "cm0": float(beta[0]),
        "cm_alpha_per_rad": float(beta[1]),
        "cm_q_plus_cm_alpha_dot": float(beta[2]),
        "reduced_frequency_k": float(k_red),
        "fit_rmse": rmse,
        "fit_r2": r2,
        "n_samples": float(len(t_fit)),
        "cycles_used": float((t_fit[-1] - t_fit[0]) / period),
    }


def parse_forced_pitch_coefficient_dat(
    coeff_dat_path: Path,
    *,
    amplitude_deg: float,
    freq_hz: float,
    speed_mps: float,
    ref_chord_m: float,
    discard_cycles: float = 1.0,
    body_frame_sign: float = -1.0,
) -> Dict[str, float]:
    """Read OpenFOAM `forceCoeffs` `coefficient.dat` from a forced-pitch pimpleFoam run and identify Cm_q."""
    path = Path(coeff_dat_path)
    if not path.exists():
        raise FileNotFoundError(f"coefficient.dat not found: {path}")

    times: List[float] = []
    cms: List[float] = []
    col_map: Dict[str, int] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            toks = line.lstrip("#").strip().split()
            if toks and toks[0].lower() == "time":
                col_map = {tok.lower(): idx for idx, tok in enumerate(toks)}
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        try:
            vals = [float(x) for x in parts]
        except ValueError:
            continue
        t_i = col_map.get("time", 0)
        cm_i = col_map.get("cmpitch", col_map.get("cm", 3))
        if max(t_i, cm_i) < len(vals) and math.isfinite(vals[t_i]) and math.isfinite(vals[cm_i]):
            times.append(vals[t_i])
            cms.append(body_frame_sign * vals[cm_i])

    return identify_cmq_from_pitch_time_series(
        times,
        cms,
        amplitude_deg=amplitude_deg,
        freq_hz=freq_hz,
        speed_mps=speed_mps,
        ref_chord_m=ref_chord_m,
        discard_cycles=discard_cycles,
    )


def generate_strict_iss87_case_suite(
    stl_path: Path,
    output_root: Path,
    *,
    speed_mps: float = 8.0,
    alpha_deg: float = 6.0,
    cg_m: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ref_area_m2: float = 0.030,
    ref_chord_m: float = 0.27,
    surface_refinement_level: int = 6,
    turbulence_model: str = "kOmegaSSTLM",
    forced_pitch_amplitude_deg: float = 2.0,
    forced_pitch_freq_hz: float = 2.0,
    openfoam_flavor: str = "esi",
    unsteady_preset: str = "low-re",
) -> Dict[str, str]:
    """Generate the Issue #87 strict V&V OpenFOAM case suite (isotropic GCI, compensated 2x domain, Tu sweep,
    unsteady pimpleFoam stall polar alpha=14..24 deg, and forced-pitch dynamicMeshDict Cm_q case)."""
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    common: Dict[str, Any] = dict(
        stl_path=stl_path,
        speed_mps=speed_mps,
        cg_m=cg_m,
        ref_area_m2=ref_area_m2,
        ref_chord_m=ref_chord_m,
        turbulence_model=turbulence_model,
        surface_refinement_level=surface_refinement_level,
        openfoam_flavor=openfoam_flavor,
    )
    if unsteady_preset not in ("low-re", "wall-function"):
        raise ValueError(f"Unsupported unsteady_preset='{unsteady_preset}'. Use 'low-re' or 'wall-function'.")
    unsteady_kw: Dict[str, Any] = dict(common)
    if unsteady_preset == "wall-function":
        unsteady_kw.update(
            turbulence_model="kOmegaSST",
            n_surface_layers=0,
            surface_refinement_level=min(5, surface_refinement_level),
            max_co=4.0,
            max_delta_t=0.002,
        )
    edge_lvl = min(9, surface_refinement_level + 1)
    unsteady_edge_lvl = min(6, edge_lvl) if unsteady_preset == "wall-function" else edge_lvl
    generated: Dict[str, str] = {}

    # 1. [4-2] Isotropic GCI triplet (r ~ 1.3) with elevated thin-edge refinement
    for tag, bm_scale in (("gci_r100", 1.0), ("gci_r130", 1.3), ("gci_r170", 1.7)):
        cdir = generate_openfoam_case(
            case_dir=root / tag,
            alpha_deg=alpha_deg,
            block_mesh_scale=bm_scale,
            edge_refinement_level=edge_lvl,
            n_surface_layers=10,
            **common,
        )
        generated[tag] = str(cdir)

    # 2. [4-4] Pure domain-size sensitivity (2x domain with compensated blockMesh resolution)
    cdir = generate_openfoam_case(
        case_dir=root / "domain_2x_compensated",
        alpha_deg=alpha_deg,
        domain_scale=2.0,
        compensate_block_mesh=True,
        edge_refinement_level=edge_lvl,
        **common,
    )
    generated["domain_2x_compensated"] = str(cdir)

    # 3. [4-4] Turbulence intensity sweep
    for tag, ti_val in (("tu_0p1pct", 0.001), ("tu_0p5pct", 0.005), ("tu_1p0pct", 0.01), ("tu_3p0pct", 0.03)):
        cdir = generate_openfoam_case(
            case_dir=root / tag,
            alpha_deg=alpha_deg,
            turbulence_intensity=ti_val,
            edge_refinement_level=edge_lvl,
            **common,
        )
        generated[tag] = str(cdir)

    # 4. [2-1] Unsteady pimpleFoam high-alpha stall polar (alpha=14..24 deg)
    conv_time = ref_chord_m / max(speed_mps, 1.0)
    stall_end_time = round(max(0.30, 8.0 * conv_time), 4)
    for a_deg in (14.0, 16.0, 18.0, 20.0, 22.0, 24.0):
        tag = f"stall_pimple_a{int(a_deg):02d}"
        cdir = generate_openfoam_case(
            case_dir=root / tag,
            alpha_deg=a_deg,
            solver="pimpleFoam",
            end_time=stall_end_time,
            edge_refinement_level=unsteady_edge_lvl,
            **unsteady_kw,
        )
        generated[tag] = str(cdir)

    # 5. [2-2] Forced-pitch dynamicMeshDict Cm_q identification case (3 oscillation cycles)
    pitch_end_time = round(3.0 / max(forced_pitch_freq_hz, 0.1), 4)
    cdir = generate_openfoam_case(
        case_dir=root / "forced_pitch_cmq",
        alpha_deg=alpha_deg,
        solver="pimpleFoam",
        end_time=pitch_end_time,
        edge_refinement_level=unsteady_edge_lvl,
        forced_pitch_amplitude_deg=forced_pitch_amplitude_deg,
        forced_pitch_freq_hz=forced_pitch_freq_hz,
        **unsteady_kw,
    )
    generated["forced_pitch_cmq"] = str(cdir)
    return generated


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Issue #87 strict CFD V&V suite generator & forced-pitch Cm_q identifier.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate-suite", help="Generate strict Issue #87 OpenFOAM cases for HPC execution.")
    p_gen.add_argument("--stl", type=Path, required=True, help="Path to airframe STL.")
    p_gen.add_argument("--output-root", type=Path, required=True, help="Directory to write generated OpenFOAM cases.")
    p_gen.add_argument("--speed", type=float, default=8.0)
    p_gen.add_argument("--alpha", type=float, default=6.0)
    p_gen.add_argument("--ref-area", type=float, default=0.030)
    p_gen.add_argument("--ref-chord", type=float, default=0.27)
    p_gen.add_argument("--surface-level", type=int, default=6)
    p_gen.add_argument("--pitch-amp-deg", type=float, default=2.0)
    p_gen.add_argument("--pitch-freq-hz", type=float, default=2.0)
    p_gen.add_argument("--openfoam-flavor", choices=("esi", "foundation12"), default="esi")
    p_gen.add_argument("--unsteady-preset", choices=("low-re", "wall-function"), default="low-re")

    p_id = sub.add_parser("identify-cmq", help="Identify Cm_q + Cm_alpha_dot from a forced-pitch coefficient.dat.")
    p_id.add_argument("--coeff-dat", type=Path, required=True)
    p_id.add_argument("--pitch-amp-deg", type=float, default=2.0)
    p_id.add_argument("--pitch-freq-hz", type=float, default=2.0)
    p_id.add_argument("--speed", type=float, default=8.0)
    p_id.add_argument("--ref-chord", type=float, default=0.27)
    p_id.add_argument("--discard-cycles", type=float, default=1.0)
    p_id.add_argument("--body-frame-sign", type=float, default=1.0, help="Sign multiplier on OpenFOAM CmPitch (+1.0 for pitchAxis=(0 0 1) nose-up positive)")
    p_id.add_argument("--esi-radian-amplitude-bug", action="store_true", help="Re-interpret legacy ESI runs where radians were passed to degToRad(amplitude)")

    args = parser.parse_args(argv)
    if args.cmd == "generate-suite":
        out = generate_strict_iss87_case_suite(
            stl_path=args.stl,
            output_root=args.output_root,
            speed_mps=args.speed,
            alpha_deg=args.alpha,
            ref_area_m2=args.ref_area,
            ref_chord_m=args.ref_chord,
            surface_refinement_level=args.surface_level,
            forced_pitch_amplitude_deg=args.pitch_amp_deg,
            forced_pitch_freq_hz=args.pitch_freq_hz,
            openfoam_flavor=args.openfoam_flavor,
            unsteady_preset=args.unsteady_preset,
        )
        print(json.dumps({"generated_count": len(out), "cases": out}, indent=2))
    else:
        eff_amp_deg = float(args.pitch_amp_deg) * (math.pi / 180.0) if args.esi_radian_amplitude_bug else float(args.pitch_amp_deg)
        res = parse_forced_pitch_coefficient_dat(
            args.coeff_dat,
            amplitude_deg=eff_amp_deg,
            freq_hz=args.pitch_freq_hz,
            speed_mps=args.speed,
            ref_chord_m=args.ref_chord,
            discard_cycles=args.discard_cycles,
            body_frame_sign=float(args.body_frame_sign),
        )
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
