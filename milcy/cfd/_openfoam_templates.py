"""OpenFOAM dictionary and Allrun script template builders for milcy.cfd.openfoam_case."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple


def render_field_u(ux: float, uy: float, uz: float, has_dyn_pitch: bool) -> str:
    airframe_u_bc = "movingWallVelocity;\n        value           uniform (0 0 0)" if has_dyn_pitch else "noSlip"
    return f"""FoamFile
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
"""


def render_field_p() -> str:
    return """FoamFile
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
"""


def render_turbulence_fields(
    k_in: float,
    omega_in: float,
    turbulence_model: str,
) -> Dict[str, str]:
    nut_wall_bc = "nutLowReWallFunction" if turbulence_model == "kOmegaSSTLM" else "nutUSpaldingWallFunction"
    return {
        "k": f"""FoamFile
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
        "omega": f"""FoamFile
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
        "nut": f"""FoamFile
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
    }


def render_transition_fields(turbulence_intensity: float) -> Dict[str, str]:
    tu_pct = max(turbulence_intensity * 100.0, 0.027)
    re_thetat_in = (
        1173.51 - 589.428 * tu_pct + 0.2196 / (tu_pct * tu_pct)
        if tu_pct <= 1.3
        else 331.50 * ((tu_pct - 0.5658) ** -0.671)
    )
    return {
        "gammaInt": """FoamFile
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
        "ReThetat": f"""FoamFile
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
    }


def render_transport_properties(nu_m2_s: float, is_of12: bool) -> Tuple[str, str]:
    filename = "physicalProperties" if is_of12 else "transportProperties"
    content = f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      {filename};
}}
{"viscosityModel  constant;" if is_of12 else "transportModel  Newtonian;"}
nu              [0 2 -1 0 0 0 0] {nu_m2_s:.6e};
"""
    return filename, content


def render_dynamic_mesh_dict(
    cg_m: Tuple[float, float, float],
    forced_pitch_amplitude_deg: float,
    forced_pitch_freq_hz: float,
    is_of12: bool,
) -> str:
    amp_val = math.radians(float(forced_pitch_amplitude_deg)) if is_of12 else float(forced_pitch_amplitude_deg)
    amp_str = f"{amp_val:.8f}" if is_of12 else f"{amp_val:.6f}"
    omega_pitch = 2.0 * math.pi * float(forced_pitch_freq_hz)
    return f"""FoamFile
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
"""


def render_turbulence_properties(turbulence_model: str, is_laminar: bool, is_of12: bool) -> Tuple[str, str]:
    filename = "momentumTransport" if is_of12 else "turbulenceProperties"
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
    content = f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      {filename};
}}
{turb_body}"""
    return filename, content


def render_block_mesh_dict(
    bounds: Tuple[float, float, float, float, float, float],
    cells: Tuple[int, int, int],
) -> str:
    xmin, xmax, ymin, ymax, zmin, zmax = bounds
    nx_bm, ny_bm, nz_bm = cells
    return f"""FoamFile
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
"""


def render_surface_feature_dict(is_of12: bool) -> Tuple[str, str]:
    filename = "surfaceFeaturesDict" if is_of12 else "surfaceFeatureExtractDict"
    content = (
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
"""
        if is_of12
        else """FoamFile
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
"""
    )
    return filename, content


def render_snappy_hex_mesh_dict(
    cg_m: Tuple[float, float, float],
    c: float,
    loc_in_mesh: Tuple[float, float, float],
    is_of12: bool,
    n_surface_layers: Optional[int],
    surface_refinement_level: int,
    eff_edge_lvl: int,
    turbulence_model: str,
    target_yplus: Optional[float],
    yplus_layer_est: Optional[Dict[str, float]],
    n_cells_between_levels: int = 3,
) -> str:
    airframe_geom_line = 'file "airframe.stl";' if is_of12 else "name airframe;"
    abs_layers = (target_yplus is not None) or (turbulence_model == "kOmegaSSTLM")
    eff_n_layers = int(n_surface_layers) if n_surface_layers is not None else (8 if abs_layers else 6)
    if target_yplus is not None and yplus_layer_est is not None:
        layer_thickness_line = f"firstLayerThickness {yplus_layer_est['first_layer_thickness_m']:.8f};"
        min_thickness_str = f"{yplus_layer_est['min_thickness_m']:.8f}"
    elif turbulence_model == "kOmegaSSTLM":
        layer_thickness_line = "firstLayerThickness 0.000015;" if surface_refinement_level >= 7 else "firstLayerThickness 0.000020;"
        min_thickness_str = str(0.000003 if surface_refinement_level >= 7 else 0.000005)
    else:
        layer_thickness_line = "finalLayerThickness 0.20;"
        min_thickness_str = str(0.05)

    return f"""FoamFile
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
    relativeSizes {"false" if abs_layers else "true"};
    layers
    {{
        airframe
        {{
            nSurfaceLayers {eff_n_layers};
        }}
    }}
    expansionRatio {1.25 if abs_layers else 1.15};
    {layer_thickness_line}
    minThickness {min_thickness_str};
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
"""


def render_control_dict(
    solver: str,
    end_time: Optional[float],
    max_co: float,
    max_delta_t: float,
    is_of12: bool,
    is_laminar: bool,
    enable_yplus_function_object: bool,
    lift_dir: Tuple[float, float, float],
    drag_dir: Tuple[float, float, float],
    cg_m: Tuple[float, float, float],
    speed_mps: float,
    ref_chord_m: float,
    ref_area_m2: float,
) -> str:
    dt_val = "1" if solver == "simpleFoam" else "0.0002"
    eff_end = (600.0 if solver == "simpleFoam" else 0.5) if end_time is None else float(end_time)
    end_val = str(int(round(eff_end))) if solver == "simpleFoam" else f"{eff_end:g}"
    cfl_block = (
        f"adjustTimeStep  yes;\nmaxCo           {float(max_co)};\nmaxDeltaT       {float(max_delta_t):g};\n"
        if solver == "pimpleFoam"
        else ""
    )
    app_block = "application     foamRun;\nsolver          incompressibleFluid;" if is_of12 else f"application     {solver};"
    yplus_block = (
        ""
        if (is_laminar or not enable_yplus_function_object)
        else """
    yPlus
    {
        type            yPlus;
        libs            ("libfieldFunctionObjects.so");
        writeControl    writeTime;
        patches         (airframe);
    }"""
    )
    return f"""FoamFile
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
    }}{yplus_block}
}}
"""


def render_fv_schemes(solver: str) -> str:
    ddt_scheme = "steadyState" if solver == "simpleFoam" else "backward"
    div_prefix = "bounded " if solver == "simpleFoam" else ""
    return f"""FoamFile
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
"""


def render_fv_solution(has_dyn_pitch: bool, is_of12: bool, is_laminar: bool) -> str:
    relax_eq = "0.5" if is_of12 else "0.7"
    pcorr_block = (
        "\n    pcorr\n    {\n        $p;\n        tolerance       1e-6;\n        relTol          0.01;\n    }"
        "\n    pcorrFinal\n    {\n        $pcorr;\n        relTol          0;\n    }"
        if has_dyn_pitch
        else ""
    )
    dyn_pimple = "    correctPhi       yes;\n    moveMeshOuterCorrectors yes;\n" if has_dyn_pitch else ""
    turb_resid = "" if is_laminar else '        "(k|omega|ReThetat|gammaInt)" 1e-5;\n'
    turb_relax = (
        '        "UFinal"        1.0;\n'
        if is_laminar
        else (
            f"        k               {relax_eq};\n"
            f"        omega           {relax_eq};\n"
            f"        ReThetat        {relax_eq};\n"
            f"        gammaInt        {relax_eq};\n"
            '        "(U|k|omega)Final" 1.0;\n'
            '        "(ReThetat|gammaInt)Final" 1.0;\n'
        )
    )
    return (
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
"""
        .replace("__PCORR_SOLVER__", pcorr_block)
        .replace("__DYN_PIMPLE__", dyn_pimple)
        .replace("__NONORTHO__", "2" if is_of12 else "1")
        .replace("__RELAX_P__", "0.2" if is_of12 else "0.3")
        .replace("__RELAX_EQ__", relax_eq)
        .replace("__TURB_RESID__", turb_resid)
        .replace("__TURB_RELAX__", turb_relax)
    )


def render_allrun_script(
    solver: str,
    is_of12: bool,
    strict_checkmesh: bool,
    is_laminar: bool = False,
    enable_yplus_function_object: bool = True,
    mpi_ranks: int = 1,
) -> str:
    surf_cmd = "surfaceFeatures" if is_of12 else "surfaceFeatureExtract"
    solve_cmd = "foamRun -solver incompressibleFluid" if is_of12 else solver
    reconstruct_mesh_cmd = "reconstructPar -constant -noFields" if is_of12 else "reconstructParMesh -constant"
    checkmesh_gate = (
        'grep -q "Mesh OK." log.checkMesh || { echo "checkMesh failed quality gate"; exit 1; }\n'
        if strict_checkmesh
        else ""
    )
    yplus_post = ""
    if not is_laminar and enable_yplus_function_object:
        yplus_post = (
            "foamPostProcess -solver incompressibleFluid -func yPlus -latestTime"
            if is_of12
            else f"{solver} -postProcess -func yPlus -latestTime"
        )
    if mpi_ranks > 1:
        mesh_cmds = (
            'MPI_ENV=""\n'
            'if [ -n "${CONDA_PREFIX:-}" ] && [ -f "${CONDA_PREFIX}/lib/mpich-3.3/libPstream.so" ]; then\n'
            '    MPI_ENV="env LD_LIBRARY_PATH=${CONDA_PREFIX}/lib/mpich-3.3:${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-} LD_PRELOAD=${CONDA_PREFIX}/lib/mpich-3.3/libPstream.so"\n'
            'fi\n'
            "if [ ! -f constant/polyMesh/.milcy_mesh_complete ]; then\n"
            "    blockMesh\n"
            f"    {surf_cmd}\n"
            "    decomposePar -force\n"
            f"    mpirun -np {mpi_ranks} $MPI_ENV snappyHexMesh -parallel -overwrite\n"
            f"    {reconstruct_mesh_cmd}\n"
            "    touch constant/polyMesh/.milcy_mesh_complete\n"
            "fi"
        )
        run_cmds = f"decomposePar -force\nmpirun -np {mpi_ranks} $MPI_ENV {solve_cmd} -parallel"
        if yplus_post:
            yplus_post = f"find postProcessing/yPlus -name 'yPlus.dat' -size +0c 2>/dev/null | grep -q . || (reconstructPar -latestTime && {yplus_post})\n"
    else:
        mesh_cmds = (
            "if [ ! -f constant/polyMesh/.milcy_mesh_complete ]; then\n"
            "    blockMesh\n"
            f"    {surf_cmd}\n"
            "    snappyHexMesh -overwrite\n"
            "    touch constant/polyMesh/.milcy_mesh_complete\n"
            "fi"
        )
        run_cmds = solve_cmd
        if yplus_post:
            yplus_post = f"{yplus_post}\n"
    return f"""#!/usr/bin/env bash
set -euo pipefail
if [ -z "${{WM_PROJECT_DIR:-}}" ] && [ -d "/usr/share/openfoam/etc" ]; then
    export WM_PROJECT_DIR="/usr/share/openfoam"
    export FOAM_ETC="/usr/share/openfoam/etc"
fi
rm -f .milcy_run_complete
{mesh_cmds}
checkMesh | tee log.checkMesh
{checkmesh_gate}{run_cmds}
{yplus_post}touch .milcy_run_complete
"""
