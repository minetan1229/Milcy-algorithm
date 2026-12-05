"""Offline 3D viscous CFD export, OpenFOAM case generation, and multi-fidelity calibration."""

from milcy.cfd.calibration import (
    DEFAULT_CALIBRATION_PATH,
    CFDCalibrationPoint,
    CFDCalibrationProfile,
    evaluate_calibration_holdout,
    evaluate_calibration_nested_loocv,
    fit_calibration_from_cfd_dataset,
    load_calibration_profile,
    save_calibration_profile,
)
from milcy.cfd.openfoam_case import (
    build_asme_vv20_grid_presets,
    collect_cfd_provenance,
    compute_asme_vv20_gci,
    estimate_yplus_first_layer_thickness,
    generate_openfoam_case,
    parse_checkmesh_log,
    parse_openfoam_force_coeffs,
    parse_yplus_log,
    recommended_solver_for_alpha,
)
from milcy.cfd.stl_export import (
    export_candidate_to_stl,
    export_faces_to_stl,
)

__all__ = [
    "CFDCalibrationPoint",
    "CFDCalibrationProfile",
    "DEFAULT_CALIBRATION_PATH",
    "build_asme_vv20_grid_presets",
    "collect_cfd_provenance",
    "compute_asme_vv20_gci",
    "estimate_yplus_first_layer_thickness",
    "evaluate_calibration_holdout",
    "evaluate_calibration_nested_loocv",
    "export_candidate_to_stl",
    "export_faces_to_stl",
    "fit_calibration_from_cfd_dataset",
    "generate_openfoam_case",
    "load_calibration_profile",
    "parse_checkmesh_log",
    "parse_openfoam_force_coeffs",
    "parse_yplus_log",
    "recommended_solver_for_alpha",
    "save_calibration_profile",
]
