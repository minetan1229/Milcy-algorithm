"""Regression tests for T008: CFD callers pass ref_chord_m/ref_span_m, csg_union=True, and collision-free case names."""
from __future__ import annotations

import ast
from pathlib import Path

from tools.calibrate_from_openfoam import _format_sweep_case_name as cal_case_name
from tools.run_openfoam_vv_suite import _format_sweep_case_name as vv_case_name
from tools.verify_elites_with_cfd import _format_sweep_case_name as verify_case_name

CFD_TOOL_PATHS = [
    Path("tools/verify_elites_with_cfd.py"),
    Path("tools/calibrate_from_openfoam.py"),
    Path("tools/run_openfoam_vv_suite.py"),
]


def _find_calls(path: Path, func_name: str) -> list[ast.Call]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    calls: list[ast.Call] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == func_name:
                calls.append(node)
            elif isinstance(node.func, ast.Attribute) and node.func.attr == func_name:
                calls.append(node)
    return calls


def test_t008_all_parse_openfoam_force_coeffs_pass_chord_and_span() -> None:
    total = 0
    for path in CFD_TOOL_PATHS:
        calls = _find_calls(path, "parse_openfoam_force_coeffs")
        assert len(calls) >= 1, f"Expected at least one parse_openfoam_force_coeffs call in {path}"
        for call in calls:
            total += 1
            kw_names = {kw.arg for kw in call.keywords}
            assert "ref_chord_m" in kw_names, f"{path}:{call.lineno} missing ref_chord_m"
            assert "ref_span_m" in kw_names, f"{path}:{call.lineno} missing ref_span_m"
    assert total == 7


def test_t008_all_cfd_tools_export_stl_with_csg_union_true() -> None:
    total = 0
    for path in CFD_TOOL_PATHS:
        calls = _find_calls(path, "export_candidate_to_stl")
        assert len(calls) == 1, f"Expected 1 export_candidate_to_stl call in {path}, got {len(calls)}"
        for call in calls:
            total += 1
            kw_map = {kw.arg: kw.value for kw in call.keywords}
            assert "csg_union" in kw_map, f"{path}:{call.lineno} missing csg_union=True"
            assert isinstance(kw_map["csg_union"], ast.Constant) and kw_map["csg_union"].value is True
    assert total == 3


def test_t008_sweep_case_names_preserve_integers_and_avoid_fractional_collisions() -> None:
    for fn in (cal_case_name, vv_case_name, verify_case_name):
        assert fn(6.0, 4.0) == "u6_a+4"
        assert fn(8.0, 8.0) == "u8_a+8"
        assert fn(10.0, 4.0) == "u10_a+4"
        assert fn(8.0, -4.0) == "u8_a-4"
        assert fn(8.0, 0.0) == "u8_a+0"

        # Fractional speeds/angles must not collide with integer case names
        assert fn(6.5, 4.5) == "u6.5_a+4.5"
        assert fn(8.5, 4.5) == "u8.5_a+4.5"
        assert fn(8.5, 4.5) != fn(8.0, 4.0)
        assert fn(6.5, 4.5) != fn(6.0, 4.0)

    assert verify_case_name(6.0, 4.0, suffix="simpleFoam") == "u6_a+4_simpleFoam"
    assert verify_case_name(6.5, 4.5, suffix="simpleFoam") == "u6.5_a+4.5_simpleFoam"
