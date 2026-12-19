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
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def _freestream_vector(speed_mps: float, alpha_deg: float, beta_deg: float) -> Tuple[float, float, float]:
    """Compute freestream velocity vector in body frame (+X nose, +Y up, +Z right)."""
    a = math.radians(float(alpha_deg))
    b = math.radians(float(beta_deg))
    ux = -speed_mps * math.cos(a) * math.cos(b)
    uy = speed_mps * math.sin(a) * math.cos(b)
    uz = -speed_mps * math.sin(b)
    return ux, uy, uz


def estimate_first_layer_thickness_m(
    speed_mps: float,
    ref_chord_m: float,
    nu_m2_s: float = 1.5e-5,
    target_yplus: float = 1.0,
) -> Dict[str, float]:
    """Estimate first prism-layer cell thickness (2 * y_cell_center) for target y+."""
    u = float(speed_mps)
    c = float(ref_chord_m)
    nu = float(nu_m2_s)
    yp = float(target_yplus)
    for nm, vl in (("speed_mps", u), ("ref_chord_m", c), ("nu_m2_s", nu), ("target_yplus", yp)):
        if not (math.isfinite(vl) and vl > 0.0):
            raise ValueError(f"Invalid {nm}={vl!r}: must be finite and > 0")
    re_c = max(u * c / nu, 1.0)
    cf = max(1.328 / math.sqrt(re_c), 0.026 / (re_c ** (1.0 / 7.0)))
    u_tau = u * math.sqrt(0.5 * cf)
    first_cell_height = 2.0 * yp * nu / max(u_tau, 1.0e-12)
    return {
        "reynolds": re_c,
        "cf": cf,
        "u_tau": u_tau,
        "first_layer_thickness_m": first_cell_height,
        "min_thickness_m": 0.25 * first_cell_height,
    }


def estimate_surface_cell_size_m(
    ref_chord_m: float,
    domain_scale: float = 1.0,
    block_mesh_scale: float = 1.0,
    surface_refinement_level: int = 6,
) -> Dict[str, float]:
    """Estimate snappyHexMesh surface cell size (m) from blockMesh domain and refinement level."""
    c = float(ref_chord_m)
    ds = float(domain_scale)
    bm = float(block_mesh_scale)
    lvl = int(surface_refinement_level)
    if not (math.isfinite(c) and c > 0.0 and math.isfinite(ds) and ds > 0.0 and math.isfinite(bm) and bm > 0.0):
        raise ValueError("ref_chord_m, domain_scale, and block_mesh_scale must be finite and > 0")
    nx_bm = max(16, int(round(48.0 * bm)))
    dx_bg = (20.0 * c * ds) / float(nx_bm)
    dx_surf = dx_bg / float(2 ** lvl)
    return {
        "nx_bm": float(nx_bm),
        "dx_bg_m": dx_bg,
        "dx_surf_m": dx_surf,
        "min_resolvable_thickness_m": 2.0 * dx_surf,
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
    turbulence_model: str = "kOmegaSST",
    n_surface_layers: Optional[int] = None,
    surface_refinement_level: int = 6,
    turbulence_intensity: float = 0.01,
    domain_scale: float = 1.0,
    block_mesh_scale: float = 1.0,
    compensate_block_mesh: bool = True,
    edge_refinement_level: Optional[int] = None,
    forced_pitch_amplitude_deg: float = 0.0,
    forced_pitch_freq_hz: float = 2.0,
    openfoam_flavor: str = "esi",
    max_co: float = 1.0,
    max_delta_t: float = 0.0005,
    target_yplus: Optional[float] = None,
    enable_yplus_function_object: bool = True,
    strict_checkmesh: bool = False,
    expected_stl_thickness_m: Optional[float] = None,
    n_cells_between_levels: int = 3,
    mpi_ranks: int = 1,
) -> Path:
    """Create a complete, runnable OpenFOAM case directory for viscous 3D calibration."""
    if solver not in ("simpleFoam", "pimpleFoam"):
        raise ValueError(f"Unsupported OpenFOAM solver '{solver}'. Use 'simpleFoam' or 'pimpleFoam'.")
    for _name, _val in (("speed_mps", speed_mps), ("ref_area_m2", ref_area_m2), ("ref_chord_m", ref_chord_m), ("nu_m2_s", nu_m2_s)):
        if isinstance(_val, bool) or not (math.isfinite(float(_val)) and float(_val) > 0.0):
            raise ValueError(f"Invalid {_name}={_val!r}: must be finite and > 0")
    for _name, _val in (("alpha_deg", alpha_deg), ("beta_deg", beta_deg)):
        if isinstance(_val, bool) or not math.isfinite(float(_val)):
            raise ValueError(f"Invalid {_name}={_val!r}: must be finite")
    if len(cg_m) != 3 or any(isinstance(c, bool) or not math.isfinite(float(c)) for c in cg_m):
        raise ValueError(f"Invalid cg_m={cg_m!r}: must be 3 finite floats")
    if end_time is not None and (isinstance(end_time, bool) or not (math.isfinite(float(end_time)) and float(end_time) > 0.0)):
        raise ValueError(f"Invalid end_time={end_time!r}: must be finite and > 0")
    if n_surface_layers is not None and (isinstance(n_surface_layers, bool) or not isinstance(n_surface_layers, int) or n_surface_layers < 0):
        raise ValueError(f"Invalid n_surface_layers={n_surface_layers!r}: must be an integer >= 0")
    if isinstance(surface_refinement_level, bool) or not isinstance(surface_refinement_level, int) or not (4 <= surface_refinement_level <= 11):
        raise ValueError(f"Invalid surface_refinement_level={surface_refinement_level!r}: must be an integer in [4, 11]")
    if turbulence_model not in ("laminar", "kOmegaSST", "kOmegaSSTLM"):
        raise ValueError(f"Unsupported turbulence_model={turbulence_model!r}. Use 'laminar', 'kOmegaSST', or 'kOmegaSSTLM'.")
    if target_yplus is not None and (isinstance(target_yplus, bool) or not (math.isfinite(float(target_yplus)) and float(target_yplus) > 0.0)):
        raise ValueError(f"Invalid target_yplus={target_yplus!r}: must be finite and > 0")
    is_laminar = turbulence_model == "laminar"
    if expected_stl_thickness_m is not None:
        t_stl = float(expected_stl_thickness_m)
        if not (math.isfinite(t_stl) and t_stl > 0.0):
            raise ValueError(f"Invalid expected_stl_thickness_m={expected_stl_thickness_m!r}: must be finite and > 0")
        mesh_res = estimate_surface_cell_size_m(ref_chord_m, domain_scale, block_mesh_scale, surface_refinement_level)
        if strict_checkmesh and mesh_res["dx_surf_m"] > 0.5 * t_stl:
            raise ValueError(
                f"snappyHexMesh surface cell size ({mesh_res['dx_surf_m']*1e3:.3f} mm) exceeds 0.5 * STL thickness "
                f"({t_stl*1e3:.3f} mm; need <= {0.5*t_stl*1e3:.3f} mm). Increase block_mesh_scale/surface_refinement_level "
                "or use zero-thickness baffle meshing instead of solid-volume STL."
            )
    if openfoam_flavor not in ("esi", "foundation12"):
        raise ValueError(f"Unsupported openfoam_flavor='{openfoam_flavor}'. Use 'esi' or 'foundation12'.")
    is_of12 = openfoam_flavor == "foundation12"
    for _name, _val in (("turbulence_intensity", turbulence_intensity), ("domain_scale", domain_scale), ("block_mesh_scale", block_mesh_scale), ("forced_pitch_freq_hz", forced_pitch_freq_hz), ("max_co", max_co), ("max_delta_t", max_delta_t)):
        if isinstance(_val, bool) or not (math.isfinite(float(_val)) and float(_val) > 0.0):
            raise ValueError(f"Invalid {_name}={_val!r}: must be finite and > 0")
    if isinstance(forced_pitch_amplitude_deg, bool) or not (math.isfinite(float(forced_pitch_amplitude_deg)) and float(forced_pitch_amplitude_deg) >= 0.0):
        raise ValueError(f"Invalid forced_pitch_amplitude_deg={forced_pitch_amplitude_deg!r}: must be finite and >= 0")
    if float(forced_pitch_amplitude_deg) > 0.0 and solver != "pimpleFoam":
        raise ValueError("Forced pitch oscillation requires solver='pimpleFoam'")
    eff_edge_lvl = surface_refinement_level if edge_refinement_level is None else int(edge_refinement_level)
    if isinstance(edge_refinement_level, bool) or not (4 <= eff_edge_lvl <= 12):
        raise ValueError(f"Invalid edge_refinement_level={edge_refinement_level!r}: must be an integer in [4, 12]")
    if isinstance(n_cells_between_levels, bool) or int(n_cells_between_levels) < 1:
        raise ValueError(f"Invalid n_cells_between_levels={n_cells_between_levels!r}: must be >= 1")
    if isinstance(mpi_ranks, bool) or int(mpi_ranks) < 1:
        raise ValueError(f"Invalid mpi_ranks={mpi_ranks!r}: must be >= 1")
    mpi_ranks = int(mpi_ranks)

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

    # Turbulence inflow estimates (length scale = 0.05 * c_ref)
    ti = float(turbulence_intensity)
    k_in = max(1.5 * (speed_mps * ti) ** 2, 1.0e-5)
    l_turb = max(0.05 * ref_chord_m, 1.0e-3)
    omega_in = max(math.sqrt(k_in) / (0.09 ** 0.25 * l_turb), 1.0)

    # Wind-tunnel domain scaled to reference chord * domain_scale
    c = max(float(ref_chord_m), 0.10)
    ds = float(domain_scale)
    xmin, xmax = cg_m[0] - 12.0 * c * ds, cg_m[0] + 8.0 * c * ds
    ymin, ymax = cg_m[1] - 6.0 * c * ds, cg_m[1] + 6.0 * c * ds
    zmin, zmax = cg_m[2] - 6.0 * c * ds, cg_m[2] + 6.0 * c * ds
    loc_in_mesh = (cg_m[0] + 5.5 * c * ds, cg_m[1] + 4.0 * c * ds, cg_m[2] + 4.0 * c * ds)
    bm_mult = float(block_mesh_scale) * (ds if compensate_block_mesh else 1.0)
    nx_bm, ny_bm, nz_bm = max(16, int(round(48 * bm_mult))), max(12, int(round(32 * bm_mult))), max(12, int(round(32 * bm_mult)))
    has_dyn_pitch = float(forced_pitch_amplitude_deg) > 0.0
    airframe_u_bc = "movingWallVelocity;\n        value           uniform (0 0 0)" if has_dyn_pitch else "noSlip"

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
        type            {airframe_u_bc};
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

    if not is_laminar:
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

    # 2. constant/transportProperties (ESI) or constant/physicalProperties (Foundation OF12)
    (root / "constant" / ("physicalProperties" if is_of12 else "transportProperties")).write_text(
        f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      {"physicalProperties" if is_of12 else "transportProperties"};
}}
{"viscosityModel  constant;" if is_of12 else "transportModel  Newtonian;"}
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

    if has_dyn_pitch:
        # ESI OpenFOAM oscillatingRotatingMotion applies Foam::degToRad(amplitude_) internally (expects degrees),
        # whereas Foundation OpenFOAM-12 reads amplitude directly in radians.
        amp_val = math.radians(float(forced_pitch_amplitude_deg)) if is_of12 else float(forced_pitch_amplitude_deg)
        amp_str = f"{amp_val:.8f}" if is_of12 else f"{amp_val:.6f}"
        omega_pitch = 2.0 * math.pi * float(forced_pitch_freq_hz)
        (root / "constant" / "dynamicMeshDict").write_text(
            f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      dynamicMeshDict;
}}
dynamicFvMesh   dynamicMotionSolverFvMesh;
motionSolverLibs ("libfvMotionSolvers.so");
motionSolver    solidBody;
solidBodyMotionFunction oscillatingRotatingMotion;
oscillatingRotatingMotionCoeffs
{{
    origin      ({cg_m[0]:.6f} {cg_m[1]:.6f} {cg_m[2]:.6f});
    // OpenFOAM ESI interprets amplitude in degrees; Foundation OF-12 reads radians
    amplitude   (0 0 {amp_str});
    omega       {omega_pitch:.8f};
}}
""",
            encoding="utf-8",
        )

    turb_body = (
        "simulationType  laminar;\n"
        if is_laminar
        else f"""simulationType  RAS;
RAS
{{
    {"model" if is_of12 else "RASModel"}        {turbulence_model};
    turbulence      on;
    printCoeffs     on;
}}
"""
    )
    (root / "constant" / ("momentumTransport" if is_of12 else "turbulenceProperties")).write_text(
        f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      {"momentumTransport" if is_of12 else "turbulenceProperties"};
}}
{turb_body}""",
        encoding="utf-8",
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
    hex (0 1 2 3 4 5 6 7) ({nx_bm} {ny_bm} {nz_bm}) simpleGrading (1 1 1)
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

    # 3b. system/surfaceFeatureExtractDict (ESI) or system/surfaceFeaturesDict (Foundation OF12)
    (root / "system" / ("surfaceFeaturesDict" if is_of12 else "surfaceFeatureExtractDict")).write_text(
        """FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      surfaceFeaturesDict;
}
surfaces        ("airframe.stl");
includedAngle   150;
subsetFeatures
{
    nonManifoldEdges no;
    openEdges       yes;
}
""" if is_of12 else """FoamFile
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
    airframe_geom_line = 'file "airframe.stl";' if is_of12 else "name airframe;"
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
addLayers       {"false" if n_surface_layers == 0 else "true"};
geometry
{{
    {"airframe" if is_of12 else "airframe.stl"}
    {{
        type triSurfaceMesh;
        {airframe_geom_line}
    }}
    wakeBox
    {{
        type {"box" if is_of12 else "searchableBox"};
        min ({cg_m[0] - 1.8 * c:.5f} {cg_m[1] - 0.65 * c:.5f} {cg_m[2] - 0.75 * c:.5f});
        max ({cg_m[0] + 0.9 * c:.5f} {cg_m[1] + 0.65 * c:.5f} {cg_m[2] + 0.75 * c:.5f});
    }}
}};
castellatedMeshControls
{{
    maxLocalCells 500000;
    maxGlobalCells 2000000;
    minRefinementCells 10;
    nCellsBetweenLevels {int(n_cells_between_levels)};
    features
    (
        {{
            file "airframe.eMesh";
            level {eff_edge_lvl};
        }}
    );
    refinementSurfaces
    {{
        airframe
        {{
            level ({surface_refinement_level - 1} {surface_refinement_level});
            patchInfo {{ type wall; }}
        }}
    }}
    resolveFeatureAngle 30;
    refinementRegions
    {{
        wakeBox
        {{
            mode inside;
            levels ((1E15 3));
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
    relativeSizes {"false" if (target_yplus is not None or turbulence_model == "kOmegaSSTLM") else "true"};
    layers
    {{
        airframe
        {{
            nSurfaceLayers {int(n_surface_layers) if n_surface_layers is not None else (8 if (target_yplus is not None or turbulence_model == "kOmegaSSTLM") else 6)};
        }}
    }}
    expansionRatio {1.25 if (target_yplus is not None or turbulence_model == "kOmegaSSTLM") else 1.15};
    {(f"firstLayerThickness {estimate_first_layer_thickness_m(speed_mps, ref_chord_m, nu_m2_s, float(target_yplus))['first_layer_thickness_m']:.8f};") if target_yplus is not None else (("firstLayerThickness 0.000015;" if surface_refinement_level >= 7 else "firstLayerThickness 0.000020;") if turbulence_model == "kOmegaSSTLM" else "finalLayerThickness 0.20;")}
    minThickness {(f"{estimate_first_layer_thickness_m(speed_mps, ref_chord_m, nu_m2_s, float(target_yplus))['min_thickness_m']:.8f}") if target_yplus is not None else ((0.000003 if surface_refinement_level >= 7 else 0.000005) if turbulence_model == "kOmegaSSTLM" else 0.05)};
    nGrow 0;
    featureAngle 130;
    nRelaxIter 3;
    nSmoothSurfaceNormals 1;
    nSmoothNormals 3;
    nSmoothThickness 10;
    maxFaceThicknessRatio 0.8;
    maxThicknessToMedialRatio 0.5;
    minMedialAxisAngle 90;
    nBufferCellsNoExtrude 0;
    nLayerIter 50;
}}
meshQualityControls
{{
    maxNonOrtho 65;
    maxBoundarySkewness 3.8;
    maxInternalSkewness 3.8;
    maxConcave 80;
    minVol 1e-15;
    minTetQuality 1e-9;
    minArea -1;
    minTwist 0.02;
    minDeterminant 0.002;
    minFaceWeight 0.06;
    minVolRatio 0.01;
    minTriangleTwist 0.02;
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
        f"adjustTimeStep  yes;\nmaxCo           {float(max_co)};\nmaxDeltaT       {float(max_delta_t):g};\n"
        if solver == "pimpleFoam"
        else ""
    )
    app_block = "application     foamRun;\nsolver          incompressibleFluid;" if is_of12 else f"application     {solver};"
    (root / "system" / "controlDict").write_text(
        f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      controlDict;
}}
{app_block}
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
    }}{"" if (is_laminar or not enable_yplus_function_object) else '''
    yPlus
    {
        type            yPlus;
        libs            ("libfieldFunctionObjects.so");
        writeControl    writeTime;
        patches         (airframe);
    }'''}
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
__PCORR_SOLVER__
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
    nNonOrthogonalCorrectors __NONORTHO__;
    consistent      yes;
    residualControl
    {
        p               1e-5;
        U               1e-5;
__TURB_RESID__    }
}
PIMPLE
{
    nOuterCorrectors 2;
    nCorrectors      2;
    nNonOrthogonalCorrectors 1;
__DYN_PIMPLE__}
relaxationFactors
{
    fields { p __RELAX_P__; }
    equations
    {
        U               __RELAX_EQ__;
__TURB_RELAX__    }
}
""".replace(
            "__PCORR_SOLVER__",
            (
                "\n    pcorr\n    {\n        $p;\n        tolerance       1e-6;\n        relTol          0.01;\n    }"
                "\n    pcorrFinal\n    {\n        $pcorr;\n        relTol          0;\n    }"
                if has_dyn_pitch
                else ""
            ),
        ).replace("__DYN_PIMPLE__", "    correctPhi       yes;\n    moveMeshOuterCorrectors yes;\n" if has_dyn_pitch else "").replace("__NONORTHO__", "2" if is_of12 else "1").replace("__RELAX_P__", "0.2" if is_of12 else "0.3").replace("__RELAX_EQ__", "0.5" if is_of12 else "0.7").replace("__TURB_RESID__", "" if is_laminar else '        "(k|omega|ReThetat|gammaInt)" 1e-5;\n').replace("__TURB_RELAX__", '        "UFinal"        1.0;\n' if is_laminar else ('        k               __RELAX_EQ__;\n        omega           __RELAX_EQ__;\n        ReThetat        __RELAX_EQ__;\n        gammaInt        __RELAX_EQ__;\n        "(U|k|omega)Final" 1.0;\n        "(ReThetat|gammaInt)Final" 1.0;\n').replace("__RELAX_EQ__", "0.5" if is_of12 else "0.7")),
        encoding="utf-8",
    )

    # 7. Executable Allrun script (optional Scotch MPI parallel + polyMesh reuse)
    surf_cmd = "surfaceFeatures" if is_of12 else "surfaceFeatureExtract"
    solve_cmd = "foamRun -solver incompressibleFluid" if is_of12 else solver
    checkmesh_gate = (
        'grep -q "Mesh OK." log.checkMesh || { echo "checkMesh failed quality gate"; exit 1; }\n'
        if strict_checkmesh
        else ""
    )
    yplus_post = ""
    if not is_laminar and enable_yplus_function_object:
        yplus_post = (
            "foamPostProcess -solver incompressibleFluid -func yPlus -latestTime || true\n"
            if is_of12
            else f"{solver} -postProcess -func yPlus -latestTime || true\n"
        )
    if mpi_ranks > 1:
        (root / "system" / "decomposeParDict").write_text(
            f"FoamFile {{ version 2.0; format ascii; class dictionary; object decomposeParDict; }}\nnumberOfSubdomains {mpi_ranks};\nmethod scotch;\n",
            encoding="utf-8",
        )
        mesh_cmds = (
            'MPI_ENV=""\n'
            'if [ -n "${CONDA_PREFIX:-}" ] && [ -f "${CONDA_PREFIX}/lib/mpich-3.3/libPstream.so" ]; then\n'
            '    MPI_ENV="env LD_LIBRARY_PATH=${CONDA_PREFIX}/lib/mpich-3.3:${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-} LD_PRELOAD=${CONDA_PREFIX}/lib/mpich-3.3/libPstream.so"\n'
            'fi\n'
            f"if [ ! -f constant/polyMesh/faces ]; then\n    blockMesh\n    {surf_cmd}\n    decomposePar -force\n    mpirun -np {mpi_ranks} $MPI_ENV snappyHexMesh -parallel -overwrite\n    reconstructParMesh -constant\nfi"
        )
        run_cmds = f"decomposePar -force\nmpirun -np {mpi_ranks} $MPI_ENV {solve_cmd} -parallel"
        if yplus_post:
            yplus_post = f"find postProcessing/yPlus -name 'yPlus.dat' -size +0c 2>/dev/null | grep -q . || (reconstructPar -latestTime && {yplus_post.strip()})\n"
    else:
        mesh_cmds = f"if [ ! -f constant/polyMesh/faces ]; then\n    blockMesh\n    {surf_cmd}\n    snappyHexMesh -overwrite\nfi"
        run_cmds = solve_cmd
    allrun = root / "Allrun"
    allrun.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
if [ -z "${{WM_PROJECT_DIR:-}}" ] && [ -d "/usr/share/openfoam/etc" ]; then
    export WM_PROJECT_DIR="/usr/share/openfoam"
    export FOAM_ETC="/usr/share/openfoam/etc"
fi
{mesh_cmds}
checkMesh | tee log.checkMesh
{checkmesh_gate}{run_cmds}
{yplus_post}""",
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
) -> Dict[str, float]:
    """Parse OpenFOAM `forceCoeffs` `coefficient.dat` and average converged tail samples."""
    path = Path(coeff_dat_path)
    if not path.exists():
        raise FileNotFoundError(f"OpenFOAM coefficient.dat not found: {path}")

    rows: List[Tuple[float, float, float, float, float, float]] = []
    nonfinite_rows = 0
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
            nonfinite_rows += 1
            continue
        if col_map and "cd" in col_map and "cl" in col_map:
            cd_i = col_map["cd"]
            cl_i = col_map["cl"]
            cm_p_i = col_map.get("cmpitch", col_map.get("cm", -1))
            cm_r_i = col_map.get("cmroll", -1)
            cm_y_i = col_map.get("cmyaw", -1)
            if max(cd_i, cl_i) < len(vals):
                t_val = vals[col_map.get("time", 0)]
                rows.append((
                    t_val,
                    vals[cd_i],
                    vals[cl_i],
                    vals[cm_p_i] if 0 <= cm_p_i < len(vals) else 0.0,
                    vals[cm_r_i] if 0 <= cm_r_i < len(vals) else 0.0,
                    vals[cm_y_i] if 0 <= cm_y_i < len(vals) else 0.0,
                ))
        elif len(vals) >= 10:
            # Standard OpenFOAM v8+ 13-col layout fallback when header is absent:
            # Time Cd Cs Cl CmRoll CmPitch CmYaw ...
            rows.append((vals[0], vals[1], vals[3], vals[5], vals[4], vals[6]))
        elif len(vals) >= 7:
            rows.append((vals[0], vals[1], vals[3], vals[5], vals[4], vals[6]))
        elif len(vals) >= 5:
            rows.append((vals[0], vals[2], vals[3], vals[1], 0.0, 0.0))

    if not rows:
        raise ValueError(f"No valid numeric rows found in {path}")

    n_tail = max(1, int(math.ceil(len(rows) * max(0.05, min(1.0, float(tail_fraction))))))
    tail = rows[-n_tail:]
    def _time_weighted_mean(col_idx: int) -> float:
        if len(tail) < 2:
            return float(tail[0][col_idx])
        dts = [tail[i + 1][0] - tail[i][0] for i in range(len(tail) - 1)]
        pos_dts = [dt for dt in dts if math.isfinite(dt) and dt > 0.0]
        total_dt = sum(pos_dts)
        if not pos_dts or total_dt <= 0.0 or len(pos_dts) != len(dts):
            return sum(r[col_idx] for r in tail) / float(len(tail))
        mean_dt = total_dt / float(len(dts))
        if (max(dts) - min(dts)) <= 1.0e-9 * max(abs(mean_dt), 1.0):
            return sum(r[col_idx] for r in tail) / float(len(tail))
        trap = sum(0.5 * (tail[i][col_idx] + tail[i + 1][col_idx]) * dts[i] for i in range(len(dts)))
        return trap / total_dt

    def _tail_drift_slope(col_idx: int) -> float:
        if len(tail) < 2:
            return 0.0
        ts = [r[0] for r in tail]
        ys = [r[col_idx] for r in tail]
        t_mean = sum(ts) / float(len(ts))
        y_mean = sum(ys) / float(len(ys))
        denom = sum((t - t_mean) ** 2 for t in ts)
        if denom <= 1.0e-18:
            return 0.0
        numer = sum((t - t_mean) * (y - y_mean) for t, y in zip(ts, ys))
        return numer / denom

    inv = 1.0 / float(len(tail))
    cd_mean = _time_weighted_mean(1)
    cl_mean = _time_weighted_mean(2)
    cm_pitch_mean = _time_weighted_mean(3)
    cm_roll_mean = _time_weighted_mean(4)
    cm_yaw_mean = _time_weighted_mean(5)
    cd_std = math.sqrt(sum((r[1] - cd_mean) ** 2 for r in tail) * inv)
    cl_std = math.sqrt(sum((r[2] - cl_mean) ** 2 for r in tail) * inv)
    cm_pitch_std = math.sqrt(sum((r[3] - cm_pitch_mean) ** 2 for r in tail) * inv)
    cd_drift_slope = _tail_drift_slope(1)
    cl_drift_slope = _tail_drift_slope(2)
    cm_drift_slope = _tail_drift_slope(3)
    converged = (
        1.0
        if (
            nonfinite_rows == 0
            and len(tail) >= 3
            and cd_mean > 0.0
            and abs(cl_mean) <= 5.0
            and cd_std < 0.005
            and cl_std < 0.02
            and cm_pitch_std < 0.015
        )
        else 0.0
    )
    roll_sign = -1.0 if body_frame_signs else 1.0
    lat_scale = (
        float(ref_chord_m) / max(float(ref_span_m), 1.0e-6)
        if (ref_chord_m is not None and ref_span_m is not None and float(ref_span_m) > 1.0e-6)
        else 1.0
    )
    return {
        "cd": cd_mean,
        "cl": cl_mean,
        "cm_pitch": cm_pitch_mean,
        "cm_roll": roll_sign * lat_scale * (cm_roll_mean),
        "cm_yaw": lat_scale * (cm_yaw_mean),
        "samples": float(len(tail)),
        "cd_tail_std": cd_std,
        "cl_tail_std": cl_std,
        "cm_tail_std": cm_pitch_std,
        "cd_drift_slope": cd_drift_slope,
        "cl_drift_slope": cl_drift_slope,
        "cm_drift_slope": cm_drift_slope,
        "converged": converged,
    }


def parse_openfoam_checkmesh_log(
    log_path: Path,
    max_non_ortho_deg: float = 70.0,
    max_skewness: float = 4.0,
) -> Dict[str, object]:
    """Parse OpenFOAM checkMesh output and enforce mesh-quality thresholds."""
    txt = Path(log_path).read_text(encoding="utf-8", errors="replace")
    mesh_ok = "Mesh OK." in txt
    m_no = re.search(r"Mesh non-orthogonality Max:\s*([0-9.eE+-]+)", txt)
    m_sk = re.search(r"Max skewness\s*=\s*([0-9.eE+-]+)", txt)
    max_no = float(m_no.group(1)) if m_no else float("nan")
    max_sk = float(m_sk.group(1)) if m_sk else float("nan")
    reasons: List[str] = []
    if not mesh_ok:
        reasons.append("checkMesh did not report 'Mesh OK.'")
    if math.isfinite(max_no) and max_no > float(max_non_ortho_deg):
        reasons.append(f"max non-orthogonality {max_no:.2f} deg > {max_non_ortho_deg:.1f} deg")
    if math.isfinite(max_sk) and max_sk > float(max_skewness):
        reasons.append(f"max skewness {max_sk:.2f} > {max_skewness:.1f}")
    return {
        "valid": len(reasons) == 0,
        "mesh_ok": mesh_ok,
        "max_non_orthogonality_deg": max_no,
        "max_skewness": max_sk,
        "reasons": reasons,
    }


def parse_openfoam_yplus(
    yplus_dat_path: Path,
    target_max_yplus: float = 5.0,
    target_avg_yplus: float = 1.5,
) -> Dict[str, float]:
    """Parse OpenFOAM yPlus.dat functionObject output and verify wall-resolved y+ targets."""
    rows: List[Tuple[float, float, float]] = []
    for raw in Path(yplus_dat_path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 5:
            try:
                rows.append((float(parts[2]), float(parts[3]), float(parts[4])))
            except ValueError:
                continue
    if not rows:
        raise ValueError(f"No valid yPlus rows found in {yplus_dat_path}")
    ymin, ymax, yavg = rows[-1]
    passed = 1.0 if (ymax <= float(target_max_yplus) and yavg <= float(target_avg_yplus)) else 0.0
    return {
        "min_yplus": ymin,
        "max_yplus": ymax,
        "avg_yplus": yavg,
        "valid": passed,
    }
