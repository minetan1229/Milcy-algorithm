"""Tests for optional watertight CSG 2-manifold STL backend (Issue #82)."""

from __future__ import annotations

import builtins
import json
from pathlib import Path
from typing import Any

import pytest

from milcy.cfd.stl_export import export_candidate_to_stl
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter
from tools.run_paper_benchmarks import reference_hand_designs


def test_iss82_csg_watertight_2manifold_stl_export_and_metrics(tmp_path: Path) -> None:
    """When manifold3d is installed, csg_union=True must produce a single-component watertight 2-manifold STL."""
    adapter = OrigamiAdapter()
    cfg = reference_hand_designs()["ref_balanced_glider"]
    cand = adapter.compile_candidate(cfg, candidate_id="iss82-balanced")

    stl_prism, meta_prism_p = export_candidate_to_stl(cand, tmp_path / "prism", thickness_m=0.0008, csg_union=False)
    meta_prism = json.loads(meta_prism_p.read_text(encoding="utf-8"))
    assert stl_prism.exists()
    assert meta_prism["stl"]["csg_union_used"] is False
    assert meta_prism["stl"]["watertight_2manifold"] is False

    try:
        import manifold3d  # type: ignore[import-not-found]  # noqa: F401
        has_m3d = True
    except ImportError:
        has_m3d = False

    stl_csg, meta_csg_p = export_candidate_to_stl(cand, tmp_path / "csg", thickness_m=0.0008, csg_union=True)
    meta_csg = json.loads(meta_csg_p.read_text(encoding="utf-8"))
    assert stl_csg.exists()
    if has_m3d:
        assert meta_csg["stl"]["csg_union_used"] is True
        assert meta_csg["stl"]["watertight_2manifold"] is True
        assert meta_csg["stl"]["component_count"] == 1
        assert meta_csg["stl"]["volume_m3"] > 0.0
        assert meta_csg["stl"]["surface_area_m2"] > 0.0
        assert meta_csg["stl"]["triangle_count"] > 100
    else:
        assert meta_csg["stl"]["csg_union_used"] is False


def test_iss82_csg_union_graceful_fallback_and_strict_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """When manifold3d is absent, csg_union=True falls back gracefully while strict_csg=True raises RuntimeError."""
    real_import = builtins.__import__

    def _block_manifold3d(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "manifold3d":
            raise ImportError("simulated missing manifold3d")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_manifold3d)
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss82-fallback")

    stl_fb, meta_fb_p = export_candidate_to_stl(cand, tmp_path / "fb", thickness_m=0.0008, csg_union=True, strict_csg=False)
    meta_fb = json.loads(meta_fb_p.read_text(encoding="utf-8"))
    assert stl_fb.exists()
    assert meta_fb["stl"]["csg_union_used"] is False
    assert meta_fb["stl"]["watertight_2manifold"] is False

    with pytest.raises(RuntimeError, match="strict_csg"):
        export_candidate_to_stl(cand, tmp_path / "strict", thickness_m=0.0008, csg_union=True, strict_csg=True)
