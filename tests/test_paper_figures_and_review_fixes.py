"""Regression tests for AIAA/ASME paper-review roadmap fixes (fig2/fig6/fig9, analytical & failure boundary)."""

from __future__ import annotations

from pathlib import Path

from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.genome import fold_genome
from tools._crease_style import resolve_canonical_crease_style
from tools.generate_paper_figures import (
    _configure_style,
    generate_fig2_reference_geometry,
    generate_fig6_benchmark_boxplots,
    generate_fig9_archive_illumination,
)
from tools.run_paper_benchmarks import reference_hand_designs


def test_fig2_canonical_creases_are_left_right_symmetric() -> None:
    """Active creases on symmetric reference airframes must have matching M/V styles across left/right pairs."""
    adapter = OrigamiAdapter()
    cfg = reference_hand_designs()["ref_balanced_glider"]
    cand = adapter.compile_candidate(cfg, candidate_id="ref_balanced_glider")
    folded = fold_genome(cand.raw_genome, paper_gsm=float(cfg.paper_gsm))

    styles_by_base: dict[str, set[bool]] = {}
    step_labels = [str(getattr(st, "label", "")) for st in (getattr(cand.raw_genome, "steps", ()) or ())]
    for idx_cr, cr in enumerate(folded.pattern.creases):
        if abs(float(getattr(cr, "angle_deg", 1.0))) <= 1.0e-3:
            continue
        lbl = step_labels[idx_cr] if idx_cr < len(step_labels) else str(getattr(cr, "set_group", "") or getattr(cr, "key", ""))
        raw_mountain = not bool(getattr(cr, "up", True))
        is_mtn, _, _ = resolve_canonical_crease_style(lbl, raw_mountain)
        if lbl.endswith("_l") or lbl.endswith("_r"):
            base = lbl[:-2]
            styles_by_base.setdefault(base, set()).add(is_mtn)

    assert len(styles_by_base) >= 3
    for base, style_set in styles_by_base.items():
        assert len(style_set) == 1, f"Asymmetric M/V style detected for {base}: {style_set}"


def test_fig2_fig6_fig9_generation_smoke(tmp_path: Path) -> None:
    """fig2, fig6, and fig9 must render cleanly to PNG and SVG."""
    _configure_style()
    for fn in (generate_fig2_reference_geometry, generate_fig6_benchmark_boxplots, generate_fig9_archive_illumination):
        png_p, svg_p = fn(tmp_path)
        assert png_p.exists() and png_p.stat().st_size > 10_000
        assert svg_p.exists() and svg_p.stat().st_size > 5_000


def test_analytical_verification_matches_closed_form_limits() -> None:
    from tools.eval_analytical_verification import run_analytical_verification

    rep = run_analytical_verification()
    vlm = rep["vlm_high_ar_lifting_line"]
    glide = rep["flight_6dof_equilibrium_glide"]
    assert vlm["rel_error_pct"] < 5.0
    assert 0.80 <= vlm["oswald_e_vlm"] <= 1.0
    assert glide["distance_rel_error_pct"] < 0.2
    assert glide["flight_time_rel_error_pct"] < 0.2


def test_failure_boundary_analysis_monotonic_degradation() -> None:
    from tools.eval_failure_boundary import run_failure_boundary_analysis

    rep = run_failure_boundary_analysis(n_samples=3, seed=42)
    sweep = rep["hand_fold_tolerance_sweep"]
    assert sweep[0]["elevon_sigma_deg"] == 0.0
    assert sweep[0]["crash_free_rate"] == 1.0
    assert sweep[-1]["crash_free_rate"] <= sweep[0]["crash_free_rate"]
    assert rep["moisture_stiffness_sweep"][0]["buckling_gate_pass_rate"] == 1.0
