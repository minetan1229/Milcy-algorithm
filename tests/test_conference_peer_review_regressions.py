"""Regression tests for non-tradeoff P0/P1 defects identified in conference peer review."""

from __future__ import annotations

from pathlib import Path



def test_qa01_stl_export_separates_axis_aligned_coplanar_faces(tmp_path: Path) -> None:
    """[QA-01 / P-01] Axis-aligned coplanar faces (e.g., horizontal dihedral=0 wings) must be offset-separated."""
    from milcy.cfd.stl_export import export_faces_to_stl

    class _DummyFace:
        def __init__(self, poly3d: list[list[float]], group: str) -> None:
            self.poly3d = poly3d
            self.group = group

    f1 = _DummyFace([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.1, 0.0, 0.1], [0.0, 0.0, 0.1]], "wing_l")
    f2 = _DummyFace([[0.02, 0.0, 0.02], [0.08, 0.0, 0.02], [0.08, 0.0, 0.08], [0.02, 0.0, 0.08]], "flap_l")
    out = tmp_path / "coplanar.stl"
    export_faces_to_stl([f1, f2], out, thickness_m=0.0008, nose_thickness_m=None)
    ys = sorted(
        {
            round(float(line.split()[2]) * 1000.0, 4)
            for line in out.read_text(encoding="utf-8").splitlines()
            if line.strip().startswith("vertex ")
        }
    )
    # Two separated layers of thickness 0.8 mm must yield 4 distinct y planes, not 2 overlapping planes.
    assert len(ys) == 4, f"Coplanar faces overlapped without separation: unique y (mm) = {ys}"
