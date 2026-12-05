"""OpenFOAM incompressible viscous 3D RANS/URANS case generator & forceCoeffs parser.

Coordinate convention (matching milcy.aero.vlm and milcy.cfd.stl_export):
  - +X : forward (nose) -> freestream flows toward -X at alpha=0, beta=0
  - +Y : up (lift)
  - +Z : right (spanwise)
"""

from __future__ import annotations

import math
import re
import stat
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _freestream_vector(speed_mps: float, alpha_deg: float, beta_deg: float) -> Tuple[float, float, float]:
    """Compute freestream velocity vector in body frame (+X nose, +Y up, +Z right)."""
    a = math.radians(float(alpha_deg))
    b = math.radians(float(beta_deg))
    ux = -speed_mps * math.cos(a) * math.cos(b)
    uy = speed_mps * math.sin(a) * math.cos(b)
    uz = -speed_mps * math.sin(b)
    return ux, uy, uz



def recommended_solver_for_alpha(alpha_deg: float) -> str:
    """Select steady simpleFoam for attached flow and unsteady pimpleFoam for high AoA (|alpha| >= 12 deg)."""
    return "pimpleFoam" if abs(float(alpha_deg)) >= 12.0 else "simpleFoam"


def estimate_yplus_first_layer_thickness(
    speed_mps: float,
    ref_chord_m: float,
    nu_m2_s: float = 1.5e-5,
    target_yplus: float = 0.8,
) -> float:
    """Estimate wall-adjacent prism cell thickness [m] targeting y+ <= 1 (cell center at dy/2)."""
    u_inf = max(abs(float(speed_mps)), 0.5)
    c_ref = max(float(ref_chord_m), 0.05)
    nu = max(float(nu_m2_s), 1.0e-7)
    re_c = max(u_inf * c_ref / nu, 1.0e3)
    # Schlichting / flat-plate skin-friction estimate (conservative upper bound for transitional Re)
    cf = min(0.05, 0.058 * (re_c ** -0.2))
    u_tau = u_inf * math.sqrt(0.5 * cf)
    # First cell center sits at dy1 / 2 -> dy1 = 2 * target_yplus * nu / u_tau
    dy1 = 2.0 * max(float(target_yplus), 0.1) * nu / max(u_tau, 1.0e-4)
    return float(max(5.0e-6, min(1.5e-4, dy1)))


def build_asme_vv20_grid_presets(
    speed_mps: float = 8.0,
    ref_chord_m: float = 0.25,
    nu_m2_s: float = 1.5e-5,
    lightweight: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Return 3-grid (coarse/medium/fine) ASME V&V 20 presets guaranteeing r32, r21 >= 1.3 and y+ <= 1."""
    if lightweight:
        return {
            "coarse": {
                "block_resolution": (12, 8, 8),
                "surface_levels": (2, 3),
                "feature_level": 3,
                "wake_level": 1,
                "n_surface_layers": 6,
                "first_layer_thickness_m": estimate_yplus_first_layer_thickness(speed_mps, ref_chord_m, nu_m2_s, 0.9),
                "expansion_ratio": 1.20,
                "linear_refinement_scale": 1.0,
            },
            "medium": {
                "block_resolution": (18, 12, 12),
                "surface_levels": (3, 4),
                "feature_level": 4,
                "wake_level": 2,
                "n_surface_layers": 8,
                "first_layer_thickness_m": estimate_yplus_first_layer_thickness(speed_mps, ref_chord_m, nu_m2_s, 0.7),
                "expansion_ratio": 1.20,
                "linear_refinement_scale": 1.5,
            },
            "fine": {
                "block_resolution": (26, 18, 18),
                "surface_levels": (4, 5),
                "feature_level": 5,
                "wake_level": 3,
                "n_surface_layers": 10,
                "first_layer_thickness_m": estimate_yplus_first_layer_thickness(speed_mps, ref_chord_m, nu_m2_s, 0.5),
                "expansion_ratio": 1.18,
                "linear_refinement_scale": 2.167,
            },
        }
    return {
        "coarse": {
            "block_resolution": (24, 16, 16),
            "surface_levels": (4, 5),
            "feature_level": 5,
            "wake_level": 2,
            "n_surface_layers": 8,
            "first_layer_thickness_m": estimate_yplus_first_layer_thickness(speed_mps, ref_chord_m, nu_m2_s, 0.9),
            "expansion_ratio": 1.20,
            "linear_refinement_scale": 1.0,
        },
        "medium": {
            "block_resolution": (36, 24, 24),
            "surface_levels": (5, 6),
            "feature_level": 6,
            "wake_level": 3,
            "n_surface_layers": 10,
            "first_layer_thickness_m": estimate_yplus_first_layer_thickness(speed_mps, ref_chord_m, nu_m2_s, 0.7),
            "expansion_ratio": 1.20,
            "linear_refinement_scale": 1.5,
        },
        "fine": {
            "block_resolution": (52, 34, 34),
            "surface_levels": (6, 7),
            "feature_level": 7,
            "wake_level": 4,
            "n_surface_layers": 12,
            "first_layer_thickness_m": estimate_yplus_first_layer_thickness(speed_mps, ref_chord_m, nu_m2_s, 0.5),
            "expansion_ratio": 1.18,
            "linear_refinement_scale": 2.15,
        },
    }


def compute_asme_vv20_gci(
    f_coarse: float,
    f_medium: float,
    f_fine: float,
    r21: float,
    r32: float,
    fs: float = 1.25,
) -> Dict[str, Any]:
    """Compute ASME V&V 20 (Celik et al. 2008) 3-grid Richardson extrapolation & GCI metrics."""
    f3, f2, f1 = float(f_coarse), float(f_medium), float(f_fine)
    r21_f = max(float(r21), 1.0001)
    r32_f = max(float(r32), 1.0001)
    eps32 = f3 - f2
    eps21 = f2 - f1
    monotonic = (eps32 * eps21) > 0.0
    s_sign = 1.0 if (eps32 * eps21 >= 0.0) else -1.0

    # Fixed-point iteration for observed order of accuracy p (Celik et al. 2008 Eq. 3-5)
    if abs(eps21) <= 1.0e-15 or abs(eps32) <= 1.0e-15:
        p_obs = 2.0
    else:
        ratio = abs(eps32 / eps21)
        p_obs = max(0.5, min(4.0, abs(math.log(max(ratio, 1.0e-12))) / math.log(r21_f)))
        for _ in range(40):
            num = (r21_f ** p_obs) - s_sign
            den = (r32_f ** p_obs) - s_sign
            if num <= 1.0e-12 or den <= 1.0e-12:
                break
            q_p = math.log(num / den)
            p_next = abs(math.log(max(ratio, 1.0e-12)) + q_p) / math.log(r21_f)
            if not math.isfinite(p_next):
                break
            p_next = max(0.5, min(4.0, p_next))
            if abs(p_next - p_obs) < 1.0e-9:
                p_obs = p_next
                break
            p_obs = p_next

    denom_21 = max((r21_f ** p_obs) - 1.0, 1.0e-9)
    denom_32 = max((r32_f ** p_obs) - 1.0, 1.0e-9)
    f_ext_21 = ((r21_f ** p_obs) * f1 - f2) / denom_21
    ea_21 = abs(f1 - f2) / max(abs(f1), 1.0e-9)
    ea_32 = abs(f2 - f3) / max(abs(f2), 1.0e-9)
    gci_fine_pct = 100.0 * float(fs) * ea_21 / denom_21
    gci_med_pct = 100.0 * float(fs) * ea_32 / denom_32
    asymp_ratio = (
        gci_med_pct / max((r21_f ** p_obs) * gci_fine_pct, 1.0e-12)
        if gci_fine_pct > 1.0e-12
        else 1.0
    )
    return {
        "coarse": f3,
        "medium": f2,
        "fine": f1,
        "r21": r21_f,
        "r32": r32_f,
        "r_valid": bool(r21_f >= 1.3 and r32_f >= 1.3),
        "observed_order_p": float(p_obs),
        "extrapolated_fine": float(f_ext_21),
        "rel_diff_med_fine_pct": float(100.0 * ea_21),
        "gci_fine_pct": float(gci_fine_pct),
        "gci_med_pct": float(gci_med_pct),
        "asymptotic_range_ratio": float(asymp_ratio),
        "in_asymptotic_range": bool(0.8 <= asymp_ratio <= 1.25),
        "monotonic_convergence": bool(monotonic),
    }


def parse_checkmesh_log(log_text: str) -> Dict[str, Any]:
    """Parse OpenFOAM ``checkMesh`` stdout into structured mesh-quality metrics and pass/fail gate."""
    def _int_match(pattern: str) -> int:
        m = re.search(pattern, log_text)
        return int(m.group(1)) if m else 0

    def _float_match(pattern: str, default: float = 0.0) -> float:
        m = re.search(pattern, log_text)
        return float(m.group(1)) if m else default

    cells = _int_match(r"cells:\s+(\d+)")
    points = _int_match(r"points:\s+(\d+)")
    faces = _int_match(r"faces:\s+(\d+)")
    max_non_ortho = _float_match(r"Mesh non-orthogonality Max:\s+([0-9eE.+\-]+)", 0.0)
    avg_non_ortho = _float_match(r"Mesh non-orthogonality Max:\s+[0-9eE.+\-]+\s+average:\s+([0-9eE.+\-]+)", 0.0)
    max_skewness = _float_match(r"Max skewness\s*=\s*([0-9eE.+\-]+)", 0.0)
    max_aspect_ratio = _float_match(r"Max aspect ratio\s*=\s*([0-9eE.+\-]+)", 1.0)
    failed_m = re.search(r"Failed\s+(\d+)\s+mesh checks", log_text)
    failed_checks = int(failed_m.group(1)) if failed_m else 0
    has_mesh_ok = "Mesh OK." in log_text
    mesh_ok = bool(
        has_mesh_ok
        and failed_checks == 0
        and max_non_ortho < 70.0
        and max_skewness < 4.0
    )
    return {
        "cells": cells,
        "points": points,
        "faces": faces,
        "max_non_orthogonality": max_non_ortho,
        "avg_non_orthogonality": avg_non_ortho,
        "max_skewness": max_skewness,
        "max_aspect_ratio": max_aspect_ratio,
        "failed_checks": failed_checks,
        "mesh_ok": mesh_ok,
    }


def parse_yplus_log(log_text: str) -> Dict[str, Any]:
    """Extract min/max/average y+ from OpenFOAM yPlus output and check y+_avg <= 1.0."""
    m = re.search(
        r"min\s*=\s*([0-9eE.+\-]+),\s*max\s*=\s*([0-9eE.+\-]+),\s*average\s*=\s*([0-9eE.+\-]+)",
        log_text,
    )
    if not m:
        return {"yplus_min": 0.0, "yplus_max": 0.0, "yplus_avg": 0.0, "yplus_ok": False}
    ymin, ymax, yavg = float(m.group(1)), float(m.group(2)), float(m.group(3))
    return {
        "yplus_min": ymin,
        "yplus_max": ymax,
        "yplus_avg": yavg,
        "yplus_ok": bool(yavg <= 1.0),
    }


def collect_cfd_provenance(
    end_time: float,
    wall_time_s: float = 0.0,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Collect reproducibility provenance metadata for CFD JSON reports."""
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parent.parent.parent
    git_sha = "unknown"
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(root),
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        git_sha = out.decode("utf-8", errors="ignore").strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        pass

    of_ver = "unknown"
    try:
        import os as _os
        env_of = dict(_os.environ)
        if not env_of.get("WM_PROJECT_DIR") and Path("/usr/share/openfoam/etc").is_dir():
            env_of["WM_PROJECT_DIR"] = "/usr/share/openfoam"
            env_of["FOAM_ETC"] = "/usr/share/openfoam/etc"
        p_ver = subprocess.run(
            ["simpleFoam", "-help"],
            env=env_of,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=5,
            check=False,
        )
        txt = p_ver.stdout.decode("utf-8", errors="ignore")
        vm = (
            re.search(r"Using:\s+OpenFOAM-?\s*\(?([0-9A-Za-z._\-]+)\)?", txt)
            or re.search(r"OpenFOAM-([0-9A-Za-z._\-]+)", txt)
        )
        if vm:
            of_ver = f"OpenFOAM-{vm.group(1)}"
    except (OSError, subprocess.SubprocessError):
        pass

    return {
        "git_commit_sha": git_sha,
        "openfoam_version": of_ver,
        "end_time": float(end_time),
        "wall_time_s": float(wall_time_s),
    }

def generate_openfoam_case(
    stl_path: Path,
    case_dir: Path,
    speed_mps: float = 8.0,
    alpha_deg: float = 4.0,
    beta_deg: float = 0.0,
    cg_m: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ref_area_m2: float = 0.04,
    ref_chord_m: float = 0.25,
    nu_m2_s: float = 1.5e-5,
    solver: str = "simpleFoam",
    end_time: Optional[float] = None,
    turbulence_model: str = "kOmegaSSTLM",
    n_surface_layers: Optional[int] = None,
    block_resolution: Optional[Tuple[int, int, int]] = None,
    surface_levels: Optional[Tuple[int, int]] = None,
    feature_level: Optional[int] = None,
    wake_level: int = 3,
    first_layer_thickness_m: Optional[float] = None,
    expansion_ratio: Optional[float] = None,
) -> Path:
    """Create a complete, runnable OpenFOAM case directory for viscous 3D calibration."""
    if solver not in ("simpleFoam", "pimpleFoam"):
        raise ValueError(f"Unsupported OpenFOAM solver '{solver}'. Use 'simpleFoam' or 'pimpleFoam'.")

    src_stl = Path(stl_path)
    if not src_stl.exists():
        raise FileNotFoundError(f"STL file not found: {src_stl}")

    root = Path(case_dir)
    for sub in ("0", "constant/triSurface", "system"):
        (root / sub).mkdir(parents=True, exist_ok=True)

    dst_stl = root / "constant" / "triSurface" / "airframe.stl"
    stl_lines = src_stl.read_text(encoding="utf-8").splitlines()
    if stl_lines and stl_lines[0].startswith("solid "):
        stl_lines[0] = "solid airframe"
    for _i in range(len(stl_lines) - 1, -1, -1):
        if stl_lines[_i].startswith("endsolid "):
            stl_lines[_i] = "endsolid airframe"
            break
    dst_stl.write_text("\n".join(stl_lines) + "\n", encoding="utf-8")

    ux, uy, uz = _freestream_vector(speed_mps, alpha_deg, beta_deg)
    a_rad = math.radians(float(alpha_deg))
    u_mag = max(math.sqrt(ux * ux + uy * uy + uz * uz), 1.0e-9)
    drag_dir = (ux / u_mag, uy / u_mag, uz / u_mag)
    # Orthogonalize lift_dir against 3D drag_dir (exact when beta != 0; reduces to (sin a, cos a, 0) at beta=0)
    l0 = (math.sin(a_rad), math.cos(a_rad), 0.0)
    dot_ld = l0[0] * drag_dir[0] + l0[1] * drag_dir[1] + l0[2] * drag_dir[2]
    lx, ly, lz = l0[0] - dot_ld * drag_dir[0], l0[1] - dot_ld * drag_dir[1], l0[2] - dot_ld * drag_dir[2]
    l_mag = max(math.sqrt(lx * lx + ly * ly + lz * lz), 1.0e-9)
    lift_dir = (lx / l_mag, ly / l_mag, lz / l_mag)

    # Turbulence inflow estimates (I = 1%, length scale = 0.05 * c_ref)
    ti = 0.01
    k_in = max(1.5 * (speed_mps * ti) ** 2, 1.0e-5)
    l_turb = max(0.05 * ref_chord_m, 1.0e-3)
    omega_in = max(math.sqrt(k_in) / (0.09 ** 0.25 * l_turb), 1.0)

    # Wind-tunnel domain scaled to reference chord
    c = max(float(ref_chord_m), 0.10)
    xmin, xmax = cg_m[0] - 12.0 * c, cg_m[0] + 8.0 * c
    ymin, ymax = cg_m[1] - 6.0 * c, cg_m[1] + 6.0 * c
    zmin, zmax = cg_m[2] - 6.0 * c, cg_m[2] + 6.0 * c
    loc_in_mesh = (cg_m[0] + 5.5 * c, cg_m[1] + 4.0 * c, cg_m[2] + 4.0 * c)

    # 1. 0/U, 0/p, 0/k, 0/omega, 0/nut
    (root / "0" / "U").write_text(
        f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       volVectorField;
    object      U;
}}
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform ({ux:.6f} {uy:.6f} {uz:.6f});
boundaryField
{{
    farfield
    {{
        type            freestreamVelocity;
        freestreamValue uniform ({ux:.6f} {uy:.6f} {uz:.6f});
    }}
    airframe
    {{
        type            noSlip;
    }}
}}
""",
        encoding="utf-8",
    )

    (root / "0" / "p").write_text(
        """FoamFile
{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      p;
}
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform 0;
boundaryField
{
    farfield
    {
        type            freestreamPressure;
        freestreamValue uniform 0;
    }
    airframe
    {
        type            zeroGradient;
    }
}
""",
        encoding="utf-8",
    )

    (root / "0" / "k").write_text(
        f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      k;
}}
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform {k_in:.6e};
boundaryField
{{
    farfield
    {{
        type            inletOutlet;
        inletValue      uniform {k_in:.6e};
        value           uniform {k_in:.6e};
    }}
    airframe
    {{
        type            {"kLowReWallFunction" if turbulence_model == "kOmegaSSTLM" else "kqRWallFunction"};
        value           uniform {1.0e-10 if turbulence_model == "kOmegaSSTLM" else k_in:.6e};
    }}
}}
""",
        encoding="utf-8",
    )

    (root / "0" / "omega").write_text(
        f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      omega;
}}
dimensions      [0 0 -1 0 0 0 0];
internalField   uniform {omega_in:.6e};
boundaryField
{{
    farfield
    {{
        type            inletOutlet;
        inletValue      uniform {omega_in:.6e};
        value           uniform {omega_in:.6e};
    }}
    airframe
    {{
        type            omegaWallFunction;
        value           uniform {omega_in:.6e};
    }}
}}
""",
        encoding="utf-8",
    )

    nut_wall_bc = "nutLowReWallFunction" if turbulence_model == "kOmegaSSTLM" else "nutUSpaldingWallFunction"
    (root / "0" / "nut").write_text(
        f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      nut;
}}
dimensions      [0 2 -1 0 0 0 0];
internalField   uniform 0;
boundaryField
{{
    farfield
    {{
        type            calculated;
        value           uniform 0;
    }}
    airframe
    {{
        type            {nut_wall_bc};
        value           uniform 0;
    }}
}}
""",
        encoding="utf-8",
    )

    # 2. constant/transportProperties & constant/turbulenceProperties
    (root / "constant" / "transportProperties").write_text(
        f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      transportProperties;
}}
transportModel  Newtonian;
nu              [0 2 -1 0 0 0 0] {nu_m2_s:.6e};
""",
        encoding="utf-8",
    )

    if turbulence_model == "kOmegaSSTLM":
        # Langtry-Menter gamma-ReThetat transition model requires 0/gammaInt and 0/ReThetat fields
        tu_pct = max(ti * 100.0, 0.027)
        re_thetat_in = 1173.51 - 589.428 * tu_pct + 0.2196 / (tu_pct * tu_pct) if tu_pct <= 1.3 else 331.50 * ((tu_pct - 0.5658) ** -0.671)
        (root / "0" / "gammaInt").write_text(
            """FoamFile
{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      gammaInt;
}
dimensions      [0 0 0 0 0 0 0];
internalField   uniform 1.0;
boundaryField
{
    farfield { type inletOutlet; inletValue uniform 1.0; value uniform 1.0; }
    airframe { type zeroGradient; }
}
""",
            encoding="utf-8",
        )
        (root / "0" / "ReThetat").write_text(
            f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      ReThetat;
}}
dimensions      [0 0 0 0 0 0 0];
internalField   uniform {re_thetat_in:.4f};
boundaryField
{{
    farfield {{ type inletOutlet; inletValue uniform {re_thetat_in:.4f}; value uniform {re_thetat_in:.4f}; }}
    airframe {{ type zeroGradient; }}
}}
""",
            encoding="utf-8",
        )

    (root / "constant" / "turbulenceProperties").write_text(
        f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      turbulenceProperties;
}}
simulationType  RAS;
RAS
{{
    RASModel        {turbulence_model};
    turbulence      on;
    printCoeffs     on;
}}
""",
        encoding="utf-8",
    )

    bx, by, bz = block_resolution if block_resolution is not None else (48, 32, 32)
    surf_min, surf_max = surface_levels if surface_levels is not None else (5, 6)
    feat_lvl = int(feature_level) if feature_level is not None else int(surf_max)
    flt_str = (
        f"{float(first_layer_thickness_m):.6g}"
        if first_layer_thickness_m is not None
        else "0.00005"
    )
    eff_flt = float(first_layer_thickness_m) if first_layer_thickness_m is not None else 0.00005
    eff_exp = (
        float(expansion_ratio)
        if expansion_ratio is not None
        else (1.20 if turbulence_model == "kOmegaSSTLM" else 1.15)
    )

    # 3. system/blockMeshDict
    (root / "system" / "blockMeshDict").write_text(
        f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      blockMeshDict;
}}
scale 1.0;
vertices
(
    ({xmin:.5f} {ymin:.5f} {zmin:.5f})
    ({xmax:.5f} {ymin:.5f} {zmin:.5f})
    ({xmax:.5f} {ymax:.5f} {zmin:.5f})
    ({xmin:.5f} {ymax:.5f} {zmin:.5f})
    ({xmin:.5f} {ymin:.5f} {zmax:.5f})
    ({xmax:.5f} {ymin:.5f} {zmax:.5f})
    ({xmax:.5f} {ymax:.5f} {zmax:.5f})
    ({xmin:.5f} {ymax:.5f} {zmax:.5f})
);
blocks
(
    hex (0 1 2 3 4 5 6 7) ({bx} {by} {bz}) simpleGrading (1 1 1)
);
boundary
(
    farfield
    {{
        type patch;
        faces
        (
            (0 4 7 3)
            (1 2 6 5)
            (0 1 5 4)
            (3 7 6 2)
            (0 3 2 1)
            (4 5 6 7)
        );
    }}
);
""",
        encoding="utf-8",
    )

    # 3b. system/surfaceFeatureExtractDict (preserves sharp paper-airplane leading/trailing edges)
    (root / "system" / "surfaceFeatureExtractDict").write_text(
        """FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      surfaceFeatureExtractDict;
}
airframe.stl
{
    extractionMethod    extractFromSurface;
    extractFromSurfaceCoeffs
    {
        includedAngle   150;
    }
    writeObj            no;
}
""",
        encoding="utf-8",
    )

    # 4. system/snappyHexMeshDict
    (root / "system" / "snappyHexMeshDict").write_text(
        f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      snappyHexMeshDict;
}}
castellatedMesh true;
snap            true;
addLayers       true;
geometry
{{
    airframe.stl
    {{
        type triSurfaceMesh;
        name airframe;
    }}
    wakeBox
    {{
        type searchableBox;
        min ({cg_m[0] - 1.8 * c:.5f} {cg_m[1] - 0.65 * c:.5f} {cg_m[2] - 0.75 * c:.5f});
        max ({cg_m[0] + 0.9 * c:.5f} {cg_m[1] + 0.65 * c:.5f} {cg_m[2] + 0.75 * c:.5f});
    }}
}};
castellatedMeshControls
{{
    maxLocalCells 500000;
    maxGlobalCells 2000000;
    minRefinementCells 10;
    nCellsBetweenLevels 3;
    features
    (
        {{
            file "airframe.eMesh";
            level {feat_lvl};
        }}
    );
    refinementSurfaces
    {{
        airframe
        {{
            level ({surf_min} {surf_max});
            patchInfo {{ type wall; }}
        }}
    }}
    resolveFeatureAngle 30;
    refinementRegions
    {{
        wakeBox
        {{
            mode inside;
            levels ((1E15 {int(wake_level)}));
        }}
    }}
    locationInMesh ({loc_in_mesh[0]:.5f} {loc_in_mesh[1]:.5f} {loc_in_mesh[2]:.5f});
    allowFreeStandingZoneFaces true;
}}
snapControls
{{
    nSmoothPatch 3;
    tolerance 2.0;
    nSolveIter 30;
    nRelaxIter 5;
}}
addLayersControls
{{
    relativeSizes {"false" if turbulence_model == "kOmegaSSTLM" else "true"};
    layers
    {{
        airframe
        {{
            nSurfaceLayers {int(n_surface_layers) if n_surface_layers is not None else 6};
        }}
    }}
    expansionRatio {eff_exp:.3f};
    {f"firstLayerThickness {flt_str};" if turbulence_model == "kOmegaSSTLM" else "finalLayerThickness 0.20;"}
    minThickness {min(0.2 * eff_flt, 1.0e-5) if turbulence_model == "kOmegaSSTLM" else 0.05:.6g};
    nGrow 0;
    featureAngle 60;
    nRelaxIter 3;
    nSmoothSurfaceNormals 1;
    nSmoothNormals 3;
    nSmoothThickness 10;
    maxFaceThicknessRatio 0.5;
    maxThicknessToMedialRatio 0.3;
    minMedialAxisAngle 90;
    nBufferCellsNoExtrude 0;
    nLayerIter 50;
}}
meshQualityControls
{{
    maxNonOrtho 65;
    maxBoundarySkewness 20;
    maxInternalSkewness 4;
    maxConcave 80;
    minVol 1e-13;
    minTetQuality 1e-15;
    minArea -1;
    minTwist 0.02;
    minDeterminant 0.001;
    minFaceWeight 0.05;
    minVolRatio 0.01;
    minTriangleTwist -1;
    nSmoothScale 4;
    errorReduction 0.75;
}}
mergeTolerance 1e-6;
""",
        encoding="utf-8",
    )

    # 5. system/controlDict
    dt_val = "1" if solver == "simpleFoam" else "0.0002"
    eff_end = (600.0 if solver == "simpleFoam" else 0.5) if end_time is None else float(end_time)
    end_val = str(int(round(eff_end))) if solver == "simpleFoam" else f"{eff_end:g}"
    cfl_block = (
        "adjustTimeStep  yes;\nmaxCo           1.0;\nmaxDeltaT       0.0005;\n"
        if solver == "pimpleFoam"
        else ""
    )
    (root / "system" / "controlDict").write_text(
        f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      controlDict;
}}
application     {solver};
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         {end_val};
deltaT          {dt_val};
{cfl_block}writeControl    timeStep;
writeInterval   100;
purgeWrite      2;
writeFormat     ascii;
writePrecision  7;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable true;
functions
{{
    forceCoeffs
    {{
        type            forceCoeffs;
        libs            ("libforces.so");
        writeControl    timeStep;
        writeInterval   1;
        patches         (airframe);
        rho             rhoInf;
        rhoInf          1.225;
        liftDir         ({lift_dir[0]:.6f} {lift_dir[1]:.6f} {lift_dir[2]:.6f});
        dragDir         ({drag_dir[0]:.6f} {drag_dir[1]:.6f} {drag_dir[2]:.6f});
        CofR            ({cg_m[0]:.6f} {cg_m[1]:.6f} {cg_m[2]:.6f});
        pitchAxis       (0 0 1);
        magUInf         {speed_mps:.6f};
        lRef            {ref_chord_m:.6f};
        Aref            {ref_area_m2:.6f};
    }}
}}
""",
        encoding="utf-8",
    )

    # 6. system/fvSchemes & system/fvSolution
    ddt_scheme = "steadyState" if solver == "simpleFoam" else "backward"
    div_prefix = "bounded " if solver == "simpleFoam" else ""
    (root / "system" / "fvSchemes").write_text(
        f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      fvSchemes;
}}
ddtSchemes      {{ default {ddt_scheme}; }}
gradSchemes     {{ default Gauss linear; }}
divSchemes
{{
    default         none;
    div(phi,U)      {div_prefix}Gauss linearUpwind grad(U);
    div(phi,k)      {div_prefix}Gauss limitedLinear 1;
    div(phi,omega)  {div_prefix}Gauss limitedLinear 1;
    div(phi,ReThetat) {div_prefix}Gauss limitedLinear 1;
    div(phi,gammaInt) {div_prefix}Gauss limitedLinear 1;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}}
laplacianSchemes {{ default Gauss linear corrected; }}
interpolationSchemes {{ default linear; }}
snGradSchemes   {{ default corrected; }}
wallDist        {{ method meshWave; }}
""",
        encoding="utf-8",
    )

    (root / "system" / "fvSolution").write_text(
        """FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      fvSolution;
}
solvers
{
    p
    {
        solver          GAMG;
        tolerance       1e-7;
        relTol          0.01;
        smoother        GaussSeidel;
    }
    pFinal
    {
        $p;
        relTol          0;
    }
    "(U|k|omega|ReThetat|gammaInt)"
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-7;
        relTol          0.01;
    }
    "(U|k|omega|ReThetat|gammaInt)Final"
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-7;
        relTol          0;
    }
}
SIMPLE
{
    nNonOrthogonalCorrectors 1;
    consistent      yes;
    residualControl
    {
        p               1e-5;
        U               1e-5;
        "(k|omega|ReThetat|gammaInt)" 1e-5;
    }
}
PIMPLE
{
    nOuterCorrectors 2;
    nCorrectors      2;
    nNonOrthogonalCorrectors 1;
}
relaxationFactors
{
    equations
    {
        U               0.7;
        k               0.7;
        omega           0.7;
        ReThetat        0.7;
        gammaInt        0.7;
        "(U|k|omega)Final" 1.0;
        "(ReThetat|gammaInt)Final" 1.0;
    }
}
""",
        encoding="utf-8",
    )

    # 7. Executable Allrun script
    allrun = root / "Allrun"
    allrun.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
if [ -z "${{WM_PROJECT_DIR:-}}" ] && [ -d "/usr/share/openfoam/etc" ]; then
    export WM_PROJECT_DIR="/usr/share/openfoam"
    export FOAM_ETC="/usr/share/openfoam/etc"
fi
blockMesh
surfaceFeatureExtract
snappyHexMesh -overwrite
checkMesh -allGeometry -allTopology
{solver}
""",
        encoding="utf-8",
    )
    allrun.chmod(allrun.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return root


def parse_openfoam_force_coeffs(
    coeff_dat_path: Path,
    tail_fraction: float = 0.25,
    ref_chord_m: Optional[float] = None,
    ref_span_m: Optional[float] = None,
    body_frame_signs: bool = True,
    alpha_deg: float = 0.0,
) -> Dict[str, float]:
    """Parse OpenFOAM `forceCoeffs` `coefficient.dat` and average converged tail samples."""
    path = Path(coeff_dat_path)
    if not path.exists():
        raise FileNotFoundError(f"OpenFOAM coefficient.dat not found: {path}")

    rows: List[Tuple[float, float, float, float, float]] = []
    col_map: Dict[str, int] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            header_tokens = line.lstrip("#").strip().split()
            if header_tokens and header_tokens[0].lower() == "time":
                col_map = {tok.lower(): idx for idx, tok in enumerate(header_tokens)}
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            vals = [float(x) for x in parts]
        except ValueError:
            continue
        if not all(math.isfinite(x) for x in vals):
            continue
        if col_map and "cd" in col_map and "cl" in col_map:
            cd_i = col_map["cd"]
            cl_i = col_map["cl"]
            cm_p_i = col_map.get("cmpitch", col_map.get("cm", -1))
            cm_r_i = col_map.get("cmroll", -1)
            cm_y_i = col_map.get("cmyaw", -1)
            if max(cd_i, cl_i) < len(vals):
                rows.append((
                    vals[cd_i],
                    vals[cl_i],
                    vals[cm_p_i] if 0 <= cm_p_i < len(vals) else 0.0,
                    vals[cm_r_i] if 0 <= cm_r_i < len(vals) else 0.0,
                    vals[cm_y_i] if 0 <= cm_y_i < len(vals) else 0.0,
                ))
        elif len(vals) >= 10:
            # Standard OpenFOAM v8+ 13-col layout fallback when header is absent:
            # Time Cd Cs Cl CmRoll CmPitch CmYaw ...
            rows.append((vals[1], vals[3], vals[5], vals[4], vals[6]))
        elif len(vals) >= 7:
            rows.append((vals[1], vals[3], vals[5], vals[4], vals[6]))
        elif len(vals) >= 5:
            rows.append((vals[2], vals[3], vals[1], 0.0, 0.0))

    if not rows:
        raise ValueError(f"No valid numeric rows found in {path}")

    n_tail = max(1, int(math.ceil(len(rows) * max(0.05, min(1.0, float(tail_fraction))))))
    tail = rows[-n_tail:]
    inv = 1.0 / float(len(tail))
    cd_mean = sum(r[0] for r in tail) * inv
    cl_mean = sum(r[1] for r in tail) * inv
    cm_pitch_mean = sum(r[2] for r in tail) * inv
    cd_std = math.sqrt(sum((r[0] - cd_mean) ** 2 for r in tail) * inv)
    cl_std = math.sqrt(sum((r[1] - cl_mean) ** 2 for r in tail) * inv)
    converged = 1.0 if (len(tail) >= 3 and cd_std < 0.015 and cl_std < 0.03) else 0.0
    lat_scale = (
        float(ref_chord_m) / max(float(ref_span_m), 1.0e-6)
        if (ref_chord_m is not None and ref_span_m is not None and float(ref_span_m) > 1.0e-6)
        else 1.0
    )
    cm_roll_raw = sum(r[3] for r in tail) * inv
    cm_yaw_raw = sum(r[4] for r in tail) * inv
    if body_frame_signs:
        # Wind-axis (dragDir, liftDir) -> Body-axis (+X fwd, +Y up, +Z right) rotation by alpha:
        #   [Cl_body; Cn_body] = [[-cos(a), sin(a)], [sin(a), cos(a)]] @ [CmRoll_OF; CmYaw_OF]
        a_rad = math.radians(float(alpha_deg))
        ca_of, sa_of = math.cos(a_rad), math.sin(a_rad)
        cm_roll_out = lat_scale * (-ca_of * cm_roll_raw + sa_of * cm_yaw_raw)
        cm_yaw_out = lat_scale * (sa_of * cm_roll_raw + ca_of * cm_yaw_raw)
    else:
        cm_roll_out = lat_scale * cm_roll_raw
        cm_yaw_out = lat_scale * cm_yaw_raw
    return {
        "cd": cd_mean,
        "cl": cl_mean,
        "cm_pitch": cm_pitch_mean,
        "cm_roll": cm_roll_out,
        "cm_yaw": cm_yaw_out,
        "samples": float(len(tail)),
        "cd_tail_std": cd_std,
        "cl_tail_std": cl_std,
        "converged": converged,
    }
