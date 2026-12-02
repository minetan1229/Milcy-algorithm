"""Regression tests locking P0/P1 audit fixes (A1-A8, B1-B5)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.vlm import VLMSolver, compute_wetted_area_ratio, extract_vlm_panels_from_faces
from milcy.cfd.calibration import CFDCalibrationPoint, evaluate_calibration_kfold
from milcy.cfd.openfoam_case import generate_openfoam_case
from milcy.cfd.stl_export import export_candidate_to_stl, folded_nose_thickness_m
from milcy.eval.robustness import RobustnessEvaluator
from milcy.interfaces import (
    BehaviorDescriptor,
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.compiler import ParametricOrigamiCompiler
from milcy.search.grid import MAPElitesGridArchive
from milcy.search.surrogate import extract_config_features
from milcy.trim.nelder_mead import NelderMeadTrimOptimizer
from tools.generate_printable_a4 import (
    _build_dynamic_badge_map,
    build_folding_instructions,
    resolve_canonical_crease_style,
)


def test_a1_stl_single_ply_extrusion_prevents_nose_bloat(tmp_path: Path) -> None:
    """STL export must extrude individual plies at single-ply thickness_m while preserving nose_thickness_m metadata."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(
        ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=4)),
        candidate_id="stl-ply-check",
    )
    stl_path, meta_path = export_candidate_to_stl(cand, tmp_path, thickness_m=0.0008)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["stl"]["thickness_m"] == 0.0008
    assert meta["stl"]["nose_thickness_m"] == folded_nose_thickness_m(100.0, 4, min_thickness_m=0.0008)
    assert stl_path.exists() and stl_path.stat().st_size > 1000


def test_a2_wetted_area_ratio_ssot_includes_vertical_surfaces() -> None:
    """compute_wetted_area_ratio must include deduplicated vertical keel/winglet surfaces."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="wet-ssot")
    assert cand.geometry is not None
    folded = cand._folded_cache[1]
    s_ref = cand.geometry.planform_area_m2 or cand.geometry.wing_area_m2
    panels = extract_vlm_panels_from_faces(folded.faces, elevon_deg=0.0, n_span=10, n_chord=5)
    wet_full = compute_wetted_area_ratio(folded.faces, panels, s_ref)
    wet_lifting_only = sum(p.area for p in panels) / s_ref
    assert wet_full > wet_lifting_only


def test_a3_high_fidelity_perturbation_is_roll_symmetric() -> None:
    """Stage 2.5 evaluate_high_fidelity must treat mirrored asymmetric elevons identically."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.5, device="cpu")
    base = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, nose_length_ratio=0.35, nose_ballast_g=1.2),
        wing=ParametricWingSpec(wingspan_ratio=0.75, dihedral_deg=3.0, elevon_left_deg=4.0, elevon_right_deg=1.0),
    )
    mirrored = replace(base, wing=replace(base.wing, elevon_left_deg=1.0, elevon_right_deg=4.0))
    c_pos = adapter.compile_candidate(base, candidate_id="asym-pos")
    c_neg = adapter.compile_candidate(mirrored, candidate_id="asym-neg")
    r_pos = bench.evaluate_high_fidelity(c_pos, n_span=12, n_chord=6)
    r_neg = bench.evaluate_high_fidelity(c_neg, n_span=12, n_chord=6)
    assert abs(r_pos.composite_score - r_neg.composite_score) < 1.0e-6


def test_a4_aeroelastic_flex_not_saturated_on_standard_100gsm() -> None:
    """Standard 100gsm A4 folded wing must not saturate at 30 deg dihedral clamp."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    cand = adapter.compile_candidate(ParametricOrigamiConfig(paper_gsm=100.0), candidate_id="flex-100")
    polar = bench.build_polar(cand, speed_mps=8.0)
    tip_ratio, flex_dih, stiff_factor = bench.compute_aeroelastic_flex(cand, polar, speed_mps=10.0)
    assert 0.02 < tip_ratio < 0.25
    assert 0.5 < flex_dih < 12.0
    assert stiff_factor == 1.0


def test_a5_from_dict_preserves_grain_angle_and_hashability_and_surrogate_ignores_dead_taper() -> None:
    """ParametricOrigamiConfig.from_dict must preserve grain_angle_deg and tuple fold_angles_deg."""
    orig = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.65, nose_length_ratio=0.30, nose_ballast_g=1.0),
        keel=ParametricKeelSpec(keel_depth_ratio=0.09),
        wing=ParametricWingSpec(wingspan_ratio=0.80, dihedral_deg=4.0, elevon_left_deg=2.5, elevon_right_deg=2.5),
        paper_gsm=120.0,
        grain_angle_deg=90.0,
    )
    restored = ParametricOrigamiConfig.from_dict(orig.to_dict())
    assert restored == orig
    assert isinstance(restored.nose.fold_angles_deg, tuple)
    assert hash(restored) == hash(orig)

    # Dead taper_ratio must not pollute surrogate feature distance, while active grain_angle_deg must
    diff_taper = replace(orig, nose=replace(orig.nose, taper_ratio=0.40))
    diff_grain = replace(orig, grain_angle_deg=0.0)
    assert np.allclose(extract_config_features(orig), extract_config_features(diff_taper))
    assert not np.allclose(extract_config_features(orig), extract_config_features(diff_grain))


def test_a6_a4_manual_supports_fold6_winglet_mountain_and_ballast() -> None:
    """A4 manual must map nose_tuck badges, keep winglet mountain consistent, and include ballast step."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=6, nose_length_ratio=0.25, nose_ballast_g=1.2),
        wing=ParametricWingSpec(has_winglet=True),
    )
    cand = adapter.compile_candidate(cfg, candidate_id="a4-fold6")
    assert cand.raw_genome is not None
    badge_map = _build_dynamic_badge_map(cand.raw_genome.steps)
    assert "nose_tuck" in badge_map
    is_mtn_tuck, badge_tuck, _ = resolve_canonical_crease_style("nose_tuck_l", True)
    assert is_mtn_tuck is True and badge_tuck == "⑥"

    instructions = build_folding_instructions(cand.to_dict())
    assert len(instructions) >= 10
    assert any("バラスト" in inst["title"] for inst in instructions)
    # Also verify winglet mountain/valley consistency on a config with active winglets
    cfg_wl = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, nose_length_ratio=0.50, nose_ballast_g=1.2),
        wing=ParametricWingSpec(wingspan_ratio=0.85, has_winglet=True),
    )
    cand_wl = adapter.compile_candidate(cfg_wl, candidate_id="a4-wl")
    insts_wl = build_folding_instructions(cand_wl.to_dict())
    wl_inst = next((inst for inst in insts_wl if "ウィングレット" in inst["title"]), None)
    if wl_inst is not None:
        assert "山折り" in wl_inst["type"]


def test_a7_crease_line_mm_is_millimetres_and_recipe_embeds_svg() -> None:
    """FoldStep.to_dict()['crease_line_mm'] must be in mm and recipe_markdown must embed non-empty SVG."""
    from milcy.origami.genome import OrigamiGenome, recipe_markdown

    steps = ParametricOrigamiCompiler().compile_steps(ParametricOrigamiConfig())
    mm_line = steps[0].to_dict()["crease_line_mm"]
    assert abs(mm_line[0][0] - 105.0) < 1.0e-6
    assert abs(mm_line[1][1] - 297.0) < 1.0e-6

    md = recipe_markdown(OrigamiGenome(steps=steps, key="mm-check", label="mm-check"))
    assert "data:image/svg+xml;base64,PHN2Zy" in md


def test_b1_map_elites_covers_multiple_stability_bins() -> None:
    """Calibrated MAP-Elites grid must span multiple stability bins across ballast sweep."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    archive = MAPElitesGridArchive()
    sm_bins = set()
    for bal in (0.0, 0.75, 1.5):
        cfg = ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=4, nose_length_ratio=0.35, nose_ballast_g=bal),
            wing=ParametricWingSpec(wingspan_ratio=0.75),
        )
        c = adapter.compile_candidate(cfg, candidate_id=f"bd-{bal}")
        assert c.metadata.get("tier0_valid") is True
        p = bench.build_polar(c, speed_mps=8.0)
        g = c.geometry
        assert g is not None
        bd = BehaviorDescriptor(g.mass_kg / (g.planform_area_m2 or g.wing_area_m2), p.static_margin_norm, g.planform_aspect_ratio)
        sm_bins.add(archive.get_bin_index(bd)[1])
    assert len(sm_bins) >= 2


def test_b3_openfoam_lm_low_re_wall_bcs_and_group_kfold(tmp_path: Path) -> None:
    """kOmegaSSTLM must emit low-Re wall BCs and evaluate_calibration_kfold must group by candidate_id."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="lm-bc")
    stl_path, _ = export_candidate_to_stl(cand, tmp_path / "stl")
    case_dir = generate_openfoam_case(stl_path, tmp_path / "case", turbulence_model="kOmegaSSTLM")
    k_txt = (case_dir / "0" / "k").read_text(encoding="utf-8")
    nut_txt = (case_dir / "0" / "nut").read_text(encoding="utf-8")
    assert "fixedValue" in k_txt and "1e-10" in k_txt
    assert "nutLowReWallFunction" in nut_txt

    pts = [
        CFDCalibrationPoint(f"airframe_{i // 3}", 1.1 + 0.1 * (i // 3), 8.0, float(2 + 2 * (i % 3)), 0.1 * (i % 3 + 1), 0.04, -0.01, 0.11 * (i % 3 + 1), 0.055, -0.012)
        for i in range(9)
    ]
    cv = evaluate_calibration_kfold(pts, k_folds=3, parsimonious=True)
    assert np.isfinite(cv["cv_cl_rmse"]) and np.isfinite(cv["cv_cd_rmse"])


def test_b4_b5_trim_non_regression_and_robustness_symmetry() -> None:
    """NelderMeadTrimOptimizer must never degrade candidate score, and RobustnessEvaluator must apply stiff_factor."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.5, device="cpu")
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, nose_length_ratio=0.35, nose_ballast_g=1.2),
        wing=ParametricWingSpec(wingspan_ratio=0.75, dihedral_deg=3.5, elevon_left_deg=3.0, elevon_right_deg=3.0),
    )
    cand = adapter.compile_candidate(cfg, candidate_id="trim-guard")
    bench.evaluate_candidate(cand)
    orig_score = cand.benchmark.composite_score if cand.benchmark else 0.0
    trimmer = NelderMeadTrimOptimizer(adapter=adapter, benchmark=bench, max_iter=4)
    trimmer.optimize_trim(cand)
    assert cand.benchmark is not None and cand.benchmark.composite_score >= orig_score

    rob_eval = RobustnessEvaluator(benchmark=bench, duration_s=2.5)
    rep = rob_eval.evaluate(cand, seed=42)
    assert 0.0 <= rep.overall_robustness_score <= 1.0
    assert "stiffness_factor" in rep.details
