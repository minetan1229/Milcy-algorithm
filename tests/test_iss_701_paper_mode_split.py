"""Regression tests for ISS-701 (TD-01):
- pure_a4_80gsm vs clip_ballast 2-mode split across interfaces, Tier 0, mutation, MCTS, MAP-Elites, CLI, and A4 PDF
- panels_intersect_3d & _coplanar_polys_strict_overlap len(poly) < 3 empty/degenerate guards
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.cli import run_pipeline
from milcy.interfaces import (
    PAPER_MODE_CLIP_BALLAST,
    PAPER_MODE_PURE_A4_80GSM,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from milcy.origami.geometry_utils import _coplanar_polys_strict_overlap, panels_intersect_3d
from milcy.search.engine import MAPElitesEngine
from milcy.search.grid import MAPElitesGridArchive
from milcy.search.mutation import crossover_parametric_config, mutate_parametric_config
from tools.generate_printable_a4 import build_folding_instructions


def test_pure_a4_80gsm_tier0_rejects_ballast_and_wrong_gsm() -> None:
    adapter = OrigamiAdapter()

    # Valid pure_a4_80gsm config passes Tier 0
    cfg_ok = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, nose_ballast_g=0.0),
        paper_gsm=80.0,
        paper_mode=PAPER_MODE_PURE_A4_80GSM,
    )
    cand_ok = adapter.compile_candidate(cfg_ok, candidate_id="iss701-pure-ok")
    ok, reasons = validate_tier0(cand_ok)
    assert ok is True, f"Valid pure_a4_80gsm failed: {reasons}"
    assert cand_ok.metadata["paper_mode"] == PAPER_MODE_PURE_A4_80GSM
    assert "delta_cd0_clip" not in cand_ok.metadata

    # Non-zero ballast in pure_a4_80gsm mode must fail Tier 0
    cfg_bal = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, nose_ballast_g=0.5),
        paper_gsm=80.0,
        paper_mode=PAPER_MODE_PURE_A4_80GSM,
    )
    cand_bal = adapter.compile_candidate(cfg_bal, candidate_id="iss701-pure-bal")
    ok_b, reasons_b = validate_tier0(cand_bal)
    assert ok_b is False
    assert any("pure_a4_80gsm" in r and "ballast" in r for r in reasons_b)

    # 100 gsm in pure_a4_80gsm mode must fail Tier 0
    cfg_100 = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, nose_ballast_g=0.0),
        paper_gsm=100.0,
        paper_mode=PAPER_MODE_PURE_A4_80GSM,
    )
    cand_100 = adapter.compile_candidate(cfg_100, candidate_id="iss701-pure-100")
    ok_100, reasons_100 = validate_tier0(cand_100)
    assert ok_100 is False
    assert any("pure_a4_80gsm" in r and "paper_gsm" in r for r in reasons_100)


def test_pure_a4_80gsm_mutation_and_map_elites_preserve_unballasted_80gsm() -> None:
    rng = random.Random(701)
    parent = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, nose_ballast_g=0.0),
        paper_gsm=80.0,
        paper_mode=PAPER_MODE_PURE_A4_80GSM,
    )
    for _ in range(30):
        child = mutate_parametric_config(parent, mutation_rate=0.9, rng=rng)
        assert child.paper_mode == PAPER_MODE_PURE_A4_80GSM
        assert child.nose.nose_ballast_g == 0.0
        assert 70.0 <= child.paper_gsm <= 90.0

    other = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, nose_ballast_g=1.2),
        paper_gsm=100.0,
        paper_mode=PAPER_MODE_CLIP_BALLAST,
    )
    xo = crossover_parametric_config(parent, other, rng=rng)
    assert xo.paper_mode == PAPER_MODE_PURE_A4_80GSM
    assert xo.nose.nose_ballast_g == 0.0
    assert 70.0 <= xo.paper_gsm <= 90.0

    # Small MAP-Elites search in pure_a4_80gsm mode discovers valid unballasted 80gsm elites
    bench = DeterministicFlightBenchmark(duration_s=3.0, dt=0.002, device="cpu")
    engine = MAPElitesEngine(
        archive=MAPElitesGridArchive(),
        adapter=OrigamiAdapter(),
        benchmark=bench,
        seed=42,
        paper_mode=PAPER_MODE_PURE_A4_80GSM,
    )
    engine.bootstrap_population(count=2, mcts_iterations=4)
    engine.run_iterations(4)
    elites = engine.archive.get_elites()
    assert len(elites) >= 1
    for e in elites:
        assert e.config.paper_mode == PAPER_MODE_PURE_A4_80GSM
        assert e.config.nose.nose_ballast_g == 0.0
        assert 70.0 <= e.config.paper_gsm <= 90.0


def test_clip_ballast_compatibility_cli_and_a4_instructions(tmp_path: Path) -> None:
    adapter = OrigamiAdapter()
    cfg_clip = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.65, nose_length_ratio=0.35, nose_ballast_g=1.3),
        wing=ParametricWingSpec(wingspan_ratio=0.78, dihedral_deg=3.5, elevon_left_deg=3.0, elevon_right_deg=3.0),
        paper_gsm=100.0,
    )
    assert cfg_clip.paper_mode == PAPER_MODE_CLIP_BALLAST
    cand_clip = adapter.compile_candidate(cfg_clip, candidate_id="iss701-clip", include_macro=True)
    ok, reasons = validate_tier0(cand_clip)
    assert ok is True, f"Default clip_ballast seed failed: {reasons}"
    assert cand_clip.metadata.get("delta_cd0_clip", 0.0) > 0.0

    # Serialization round-trip preserves paper_mode
    rt = ParametricOrigamiConfig.from_dict(cfg_clip.to_dict())
    assert rt == cfg_clip

    # A4 printable instructions reflect mode accurately
    ins_clip = build_folding_instructions(
        {"config": cfg_clip.to_dict(), "geometry": cand_clip.geometry.to_dict() if cand_clip.geometry else {}, "metadata": cand_clip.metadata}
    )
    assert any("± 0.10g" in st["title"] for st in ins_clip)

    cfg_pure = ParametricOrigamiConfig(paper_gsm=80.0, paper_mode=PAPER_MODE_PURE_A4_80GSM)
    cand_pure = adapter.compile_candidate(cfg_pure, candidate_id="iss701-pure-a4", include_macro=True)
    ins_pure = build_folding_instructions(
        {"config": cfg_pure.to_dict(), "geometry": cand_pure.geometry.to_dict() if cand_pure.geometry else {}, "metadata": cand_pure.metadata}
    )
    assert any("無切断・無バラスト標準A4コピー用紙（80 g/m²）" in st["title"] for st in ins_pure)
    assert not any(st["step"] == "重り" for st in ins_pure)

    # CLI run_pipeline with paper_mode="pure_a4_80gsm" records mode in summary.json
    summary = run_pipeline(
        iterations=2,
        seed=42,
        output_dir=str(tmp_path / "pure_run"),
        top_k=1,
        trim_iterations=1,
        bootstrap_count=2,
        mcts_iterations=4,
        batch_size=2,
        device="cpu",
        paper_mode=PAPER_MODE_PURE_A4_80GSM,
    )
    assert summary["paper_mode"] == PAPER_MODE_PURE_A4_80GSM
    disk_summary = json.loads((tmp_path / "pure_run" / "summary.json").read_text(encoding="utf-8"))
    assert disk_summary["paper_mode"] == PAPER_MODE_PURE_A4_80GSM
    for entry in disk_summary["top_results"]:
        assert entry["config"]["paper_mode"] == PAPER_MODE_PURE_A4_80GSM
        assert entry["config"]["nose"]["nose_ballast_g"] == 0.0


def test_panels_intersect_3d_handles_empty_and_degenerate_polygons_safely() -> None:
    tri = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)]
    up = (0.0, 1.0, 0.0)
    side = (1.0, 0.0, 0.0)
    for bad in ([], [(0.0, 0.0, 0.0)], [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]):
        assert panels_intersect_3d(bad, up, tri, up) is False
        assert panels_intersect_3d(tri, up, bad, up) is False
        assert panels_intersect_3d(bad, up, tri, side) is False
        assert _coplanar_polys_strict_overlap(bad, tri, up) is False
        assert _coplanar_polys_strict_overlap(tri, bad, up) is False
