"""Regression tests for T-08 (PRA-04): physical nose ply count and symmetric rear keel STL."""

import numpy as np

from milcy.cfd.stl_export import export_faces_to_stl
from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.compiler import folded_nose_thickness_m, paper_thickness_m
from milcy.origami.genome import fold_genome


def test_t08_folded_nose_thickness_uses_actual_plies_for_fc5_and_fc6() -> None:
    """PRA-04: fc=5 uses 20 plies and fc=6 uses 22 plies, not 2^5=32 or 2^6=64."""
    t_sheet = paper_thickness_m(80.0)
    t4 = folded_nose_thickness_m(80.0, 4, springback_factor=1.8)
    t5 = folded_nose_thickness_m(80.0, 5, springback_factor=1.8)
    t6 = folded_nose_thickness_m(80.0, 6, springback_factor=1.8)

    assert np.isclose(t4, 1.8 * t_sheet * 16.0, rtol=1e-6)
    assert np.isclose(t5, 1.8 * t_sheet * 20.0, rtol=1e-6)
    assert np.isclose(t6, 1.8 * t_sheet * 22.0, rtol=1e-6)
    assert t6 < 0.0045  # ~3.96mm, not 8.00mm


def test_t08_stl_rear_keel_is_symmetric_and_thin(tmp_path) -> None:
    """PRA-04: Rear keel (x < -0.05m) must remain thin and z-symmetric around z=0."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=6), paper_gsm=80.0)
    cand = adapter.compile_candidate(cfg, candidate_id="t08_fc6")
    fg = fold_genome(cand.raw_genome, paper_gsm=80.0)
    stl_path = tmp_path / "t08_fc6.stl"
    nose_t = folded_nose_thickness_m(80.0, 6)
    export_faces_to_stl(fg.faces, stl_path, thickness_m=0.0008, nose_thickness_m=nose_t)

    # Parse vertices in rear keel (x < -0.05, |z| < 0.005)
    rear_z = []
    for line in stl_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("vertex "):
            _, xs, ys, zs = s.split()
            x, z = float(xs), float(zs)
            if x < -0.05 and abs(z) < 0.005:
                rear_z.append(z)

    assert len(rear_z) > 0
    z_min, z_max = min(rear_z), max(rear_z)
    z_center = 0.5 * (z_min + z_max)
    z_width = z_max - z_min
    assert abs(z_center) < 0.0002, f"Rear keel off-center: z=[{z_min:.5f}, {z_max:.5f}]"
    assert z_width < 0.0030, f"Rear keel over-inflated: width={z_width:.5f}m"
