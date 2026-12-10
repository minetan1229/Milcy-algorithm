"""Regression tests for T002: CSG STL keel bucketing, multi-layer connectivity, and zero-normal facets."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from milcy.cfd.stl_export import export_candidate_to_stl
from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter
from tools.run_paper_benchmarks import reference_hand_designs

m3d = pytest.importorskip("manifold3d")


def _count_zero_normal_facets(stl_path: Path) -> int:
    return sum(
        1
        for line in stl_path.read_text(encoding="utf-8").splitlines()
        if "facet normal 0.00000000e+00 0.00000000e+00 0.00000000e+00" in line
    )


@pytest.mark.parametrize("ku", [0.48, 0.50, 0.52])
def test_t002_asymmetric_keel_single_component_and_nonzero_normals(tmp_path: Path, ku: float) -> None:
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4),
        keel=ParametricKeelSpec(keel_depth_ratio=0.08, crease_offset_u=ku),
        wing=ParametricWingSpec(
            wingspan_ratio=0.60,
            dihedral_deg=4.0,
            elevon_left_deg=5.0,
            elevon_right_deg=5.0,
            has_winglet=True,
        ),
    )
    cand = adapter.compile_candidate(cfg, candidate_id=f"t002-ku-{ku}")
    stl_p, meta_p = export_candidate_to_stl(cand, tmp_path / f"ku_{ku}", csg_union=True)
    stl = json.loads(meta_p.read_text(encoding="utf-8"))["stl"]
    assert stl["watertight_2manifold"] is True
    assert stl["component_count"] == 1
    assert _count_zero_normal_facets(stl_p) == 0


def test_t002_extreme_fold6_anhedral_asymmetric_elevon_thin_shell(tmp_path: Path) -> None:
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=6),
        keel=ParametricKeelSpec(keel_depth_ratio=0.08, crease_offset_u=0.50),
        wing=ParametricWingSpec(
            wingspan_ratio=0.60,
            dihedral_deg=-5.0,
            elevon_left_deg=-15.0,
            elevon_right_deg=15.0,
            has_winglet=True,
        ),
    )
    cand = adapter.compile_candidate(cfg, candidate_id="t002-fold6-ext")
    stl_p, meta_p = export_candidate_to_stl(cand, tmp_path / "ext", thickness_m=0.0005, csg_union=True)
    stl = json.loads(meta_p.read_text(encoding="utf-8"))["stl"]
    assert stl["watertight_2manifold"] is True
    assert stl["component_count"] == 1
    assert _count_zero_normal_facets(stl_p) == 0


def test_t002_ref_classic_dart_zero_normal_facets_eliminated_and_non_csg_compat(tmp_path: Path) -> None:
    adapter = OrigamiAdapter()
    cfg = reference_hand_designs()["ref_classic_dart"]
    cand = adapter.compile_candidate(cfg, candidate_id="t002-dart")

    stl_csg, meta_csg_p = export_candidate_to_stl(cand, tmp_path / "csg", csg_union=True)
    stl_csg_meta = json.loads(meta_csg_p.read_text(encoding="utf-8"))["stl"]
    assert stl_csg_meta["watertight_2manifold"] is True
    assert stl_csg_meta["component_count"] == 1
    assert _count_zero_normal_facets(stl_csg) == 0

    stl_raw, meta_raw_p = export_candidate_to_stl(cand, tmp_path / "raw")
    stl_raw_meta = json.loads(meta_raw_p.read_text(encoding="utf-8"))["stl"]
    assert stl_raw.exists()
    assert stl_raw_meta["csg_union_used"] is False
    assert stl_raw_meta["watertight_2manifold"] is False


def test_t002_adversarial_24_extreme_ku048_configs(tmp_path: Path) -> None:
    adapter = OrigamiAdapter()
    idx = 0
    for fc in (3, 6):
        for dih in (-5.0, 15.0):
            for el_l, el_r in ((-15.0, -15.0), (-15.0, 15.0), (15.0, 15.0)):
                for wl in (True, False):
                    idx += 1
                    cfg = ParametricOrigamiConfig(
                        nose=ParametricNoseSpec(fold_count=fc),
                        keel=ParametricKeelSpec(keel_depth_ratio=0.08, crease_offset_u=0.48),
                        wing=ParametricWingSpec(
                            wingspan_ratio=0.60,
                            dihedral_deg=dih,
                            elevon_left_deg=el_l,
                            elevon_right_deg=el_r,
                            has_winglet=wl,
                        ),
                    )
                    cand = adapter.compile_candidate(cfg, candidate_id=f"t002-adv-{idx}")
                    stl_p, meta_p = export_candidate_to_stl(
                        cand, tmp_path / f"adv_{idx}", thickness_m=0.0005, csg_union=True
                    )
                    stl = json.loads(meta_p.read_text(encoding="utf-8"))["stl"]
                    assert stl["watertight_2manifold"] is True
                    assert stl["component_count"] == 1
                    assert _count_zero_normal_facets(stl_p) == 0
