"""Analytical benchmark verification for 3D VLM and 6DoF RK4 integrator (Paper Review 8-2)."""

from __future__ import annotations

import json
import math
import subprocess
from datetime import datetime, timezone
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from types import SimpleNamespace
from typing import Any, Dict

from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import VLMSolver, extract_vlm_panels_from_faces
from milcy.aero.vlm import VLMPolar

REPO_ROOT = Path(__file__).resolve().parents[1]


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def run_analytical_verification() -> Dict[str, Any]:
    """Compare VLM and 6DoF RK4 outputs against closed-form analytical benchmarks."""
    # 1. High-AR flat rectangular wing (AR = 12) vs Helmbold / Prandtl lifting-line limit
    b, c = 1.2, 0.10
    s_ref = b * c
    ar = b / c
    face = SimpleNamespace(
        poly3d=[(0.0, 0.0, -0.5 * b), (0.0, 0.0, 0.5 * b), (-c, 0.0, 0.5 * b), (-c, 0.0, -0.5 * b)],
        group="wing",
    )
    panels = extract_vlm_panels_from_faces([face], n_span=24, n_chord=6)
    solver = VLMSolver()
    cg = (-0.25 * c, 0.0, 0.0)
    r0 = solver.solve_alpha(panels, None, 0.0, 10.0, cg, s_ref, c, b)
    r4 = solver.solve_alpha(panels, None, 4.0, 10.0, cg, s_ref, c, b)
    cl0_v = r0[0]
    cl4_v, cdi4_v = r4[0], r4[1]
    alpha_rad = math.radians(4.0)
    cl_alpha_vlm = (float(cl4_v) - float(cl0_v)) / alpha_rad
    cl_alpha_helmbold = (2.0 * math.pi * ar) / (2.0 + math.sqrt(4.0 + ar * ar))
    cl_alpha_rel_err_pct = 100.0 * abs(cl_alpha_vlm - cl_alpha_helmbold) / cl_alpha_helmbold
    e_vlm = (float(cl4_v) ** 2) / (math.pi * ar * max(float(cdi4_v), 1e-12))

    # 2. Steady equilibrium glide analytical solution in 6DoF RK4
    # Constant polar near trim alpha=0: CL=0.40, CD=0.05 -> L/D = 8.0, gamma* = -atan(1/8)
    cl_eq, cd_eq = 0.40, 0.05
    mass_kg = 0.005
    rho = 1.225
    g = 9.80665
    s_eq = 0.025
    c_eq, b_eq = 0.20, 0.15
    gamma_star = -math.atan2(cd_eq, cl_eq)
    v_star = math.sqrt((2.0 * mass_kg * g) / (rho * s_eq * math.hypot(cl_eq, cd_eq)))

    polar_eq = VLMPolar(
        cl0=cl_eq,
        cl_alpha=2.5,
        cd0=cd_eq,
        induced_k=0.0,
        cm0=0.0,
        cm_alpha=-0.6,
        cl_max=1.2,
        stall_alpha_deg=24.0,
        ref_area_m2=s_eq,
        ref_chord_m=c_eq,
        ref_span_m=b_eq,
        panel_count=32,
        static_margin_norm=0.24,
        polhamus_kv=0.0,
        cd0_re_exp=0.0,
        cm_q=-2.5,
    )
    sim = LightweightFlight6DoF(rho=rho, gravity=g, device="cpu", enable_added_mass=False)
    h0 = 3.0
    res_glide = sim.simulate(
        polar_eq,
        mass_kg=mass_kg,
        launch_speed_mps=v_star,
        launch_pitch_deg=math.degrees(gamma_star),
        launch_altitude_m=h0,
        dt=0.002,
        duration_s=12.0,
    )
    dist_theory = h0 * (cl_eq / cd_eq)
    time_theory = h0 / (v_star * math.sin(-gamma_star))
    dist_rel_err_pct = 100.0 * abs(res_glide.distance_m - dist_theory) / dist_theory
    time_rel_err_pct = 100.0 * abs(res_glide.flight_time_s - time_theory) / time_theory

    return {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_head(),
        "vlm_high_ar_lifting_line": {
            "aspect_ratio": ar,
            "grid": "24x6",
            "cl_alpha_vlm_per_rad": round(cl_alpha_vlm, 5),
            "cl_alpha_helmbold_per_rad": round(cl_alpha_helmbold, 5),
            "rel_error_pct": round(cl_alpha_rel_err_pct, 3),
            "oswald_e_vlm": round(e_vlm, 4),
        },
        "flight_6dof_equilibrium_glide": {
            "cl_eq": cl_eq,
            "cd_eq": cd_eq,
            "l_over_d_theory": round(cl_eq / cd_eq, 4),
            "v_star_mps": round(v_star, 4),
            "gamma_star_deg": round(math.degrees(gamma_star), 4),
            "distance_theory_m": round(dist_theory, 4),
            "distance_6dof_m": round(res_glide.distance_m, 4),
            "distance_rel_error_pct": round(dist_rel_err_pct, 3),
            "flight_time_theory_s": round(time_theory, 4),
            "flight_time_6dof_s": round(res_glide.flight_time_s, 4),
            "flight_time_rel_error_pct": round(time_rel_err_pct, 3),
        },
    }


def main() -> None:
    out_path = REPO_ROOT / "docs" / "data" / "analytical_verification.json"
    rep = run_analytical_verification()
    out_path.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
