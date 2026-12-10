"""Regression tests for Milcy-algorithm physics consistency, VLM convergence, and pipeline integrity."""

from __future__ import annotations

from pathlib import Path

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.cfd.stl_export import export_candidate_to_stl
from milcy.cli import run_pipeline
from milcy.eval.robustness import RobustnessEvaluator
from milcy.interfaces import (
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter
from milcy.trim.nelder_mead import NelderMeadTrimOptimizer, estimate_analytical_trim_elevon_deg


def test_vlm_coarse_and_fine_cm0_polarity_agree() -> None:
    """Eliminating the hardcoded -15 deg trailing-edge flap must keep 8x4 and 12x6 cm0 aligned."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(nose_ballast_g=1.2),
        wing=ParametricWingSpec(elevon_left_deg=2.0, elevon_right_deg=2.0),
    )
    cand = adapter.compile_candidate(cfg, candidate_id="grid-conv-01")
    p_coarse = bench.build_polar(cand, speed_mps=8.0, n_span=8, n_chord=4)
    p_fine = bench.build_polar(cand, speed_mps=8.0, n_span=12, n_chord=6)
    assert p_coarse.valid and p_fine.valid
    assert (p_coarse.cm0 >= 0.0) == (p_fine.cm0 >= 0.0)
    assert abs(p_fine.cm0 - p_coarse.cm0) < 0.008


def test_aeroelastic_flex_updates_cl_beta_and_hf_syncs_descriptor() -> None:
    """High-fidelity evaluation must sync candidate.descriptor and preserve valid metadata."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(nose_ballast_g=0.0),
        wing=ParametricWingSpec(wingspan_ratio=0.58, elevon_left_deg=1.0, elevon_right_deg=1.0),
    )
    cand = adapter.compile_candidate(cfg, candidate_id="hf-sync-01")
    bench.evaluate(cand)
    hf_res = bench.evaluate_high_fidelity(cand, n_span=12, n_chord=6)
    assert hf_res.valid
    assert cand.descriptor is not None
    assert cand.metadata["vlm_polar"]["high_fidelity_lattice"] == "12x6"
    assert cand.metadata["vlm_polar"]["cd0_low"] > cand.metadata["vlm_polar"]["cd0_mid"]


def test_robustness_penalizes_statically_unstable_designs() -> None:
    """Statically unstable (cm_alpha > 0) pure-paper designs must not score high robustness."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=3.0, device="cpu")
    ev = RobustnessEvaluator(benchmark=bench, n_span=12, n_chord=6)

    from dataclasses import replace as dc_replace

    unstable = adapter.compile_candidate(
        ParametricOrigamiConfig(nose=ParametricNoseSpec(nose_ballast_g=0.0)),
        candidate_id="unstable-01",
    )
    assert unstable.geometry is not None
    unstable.geometry = dc_replace(
        unstable.geometry,
        cg_m=(unstable.geometry.cg_m[0] - 0.08, unstable.geometry.cg_m[1], unstable.geometry.cg_m[2]),
    )
    stable = adapter.compile_candidate(
        ParametricOrigamiConfig(
            nose=ParametricNoseSpec(nose_ballast_g=0.0),
            wing=ParametricWingSpec(wingspan_ratio=0.58, elevon_left_deg=1.0, elevon_right_deg=1.0),
        ),
        candidate_id="stable-01",
    )
    rob_u = ev.evaluate(unstable, seed=42)
    rob_s = ev.evaluate(stable, seed=42)
    assert rob_u.details["static_stability_factor"] < 0.60
    assert rob_s.details["cm_alpha"] < -0.02
    assert rob_s.details["static_stability_factor"] == 1.0
    assert rob_s.overall_robustness_score > rob_u.overall_robustness_score


def test_analytical_trim_elevon_seed_uses_realistic_sensitivity() -> None:
    """Analytical elevon trim seed must produce a meaningful reflex shift for nose-heavy gliders."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    cand = adapter.compile_candidate(
        ParametricOrigamiConfig(
            nose=ParametricNoseSpec(nose_ballast_g=1.5),
            wing=ParametricWingSpec(elevon_left_deg=0.0, elevon_right_deg=0.0),
        ),
        candidate_id="trim-seed-01",
    )
    polar = bench.build_polar(cand, speed_mps=8.0, n_span=12, n_chord=6)
    e_seed = estimate_analytical_trim_elevon_deg(polar, cand.geometry.mass_kg, current_elevon_deg=0.0)  # type: ignore[union-attr]
    assert e_seed > 0.35


def test_stl_export_preserves_folded_cache_tuple_contract(tmp_path: Path) -> None:
    """STL export must keep (config, folded) tuple format in _folded_cache."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="stl-cache-01")
    if hasattr(cand, "_folded_cache"):
        delattr(cand, "_folded_cache")
    stl_path, _ = export_candidate_to_stl(cand, tmp_path)
    assert stl_path.exists()
    cache = getattr(cand, "_folded_cache", None)
    assert isinstance(cache, tuple) and len(cache) == 2 and cache[0] == cand.config


def test_high_fidelity_trim_and_pipeline_stage_consistency(tmp_path: Path) -> None:
    """Stage 3 high-fidelity trim and Stage 4 robustness must share the 12x6 VLM lattice."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    trimmer = NelderMeadTrimOptimizer(
        adapter=adapter,
        benchmark=bench,
        max_iter=3,
        high_fidelity=True,
        n_span=12,
        n_chord=6,
    )
    cand = adapter.compile_candidate(
        ParametricOrigamiConfig(nose=ParametricNoseSpec(nose_ballast_g=1.4)),
        candidate_id="hf-trim-01",
    )
    res = trimmer.optimize_trim(cand)
    assert res.optimized_score >= 0.0

    summary = run_pipeline(
        iterations=4,
        seed=7,
        output_dir=str(tmp_path / "pipe"),
        top_k=1,
        trim_iterations=2,
        bootstrap_count=2,
        mcts_iterations=6,
        batch_size=4,
    )
    assert summary["top_results"]
    top0 = summary["top_results"][0]
    assert top0["vlm_polar"].get("high_fidelity_lattice") == "12x6"
    assert top0["metadata"]["robustness_report"]["details"].get("lattice") == "12x6"


def test_vlm_10x5_and_12x6_cm_alpha_agree() -> None:
    """Default 10x5 search lattice must agree with 12x6 high-fidelity cm_alpha without sign flip."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(nose_ballast_g=1.2),
        wing=ParametricWingSpec(elevon_left_deg=2.0, elevon_right_deg=2.0),
    )
    cand = adapter.compile_candidate(cfg, candidate_id="cma-conv-01")
    p_search = bench.build_polar(cand, speed_mps=8.0)
    p_fine = bench.build_polar(cand, speed_mps=8.0, n_span=12, n_chord=6)
    assert p_search.cm_alpha < 0.0 and p_fine.cm_alpha < 0.0
    assert abs(p_search.cm_alpha - p_fine.cm_alpha) < max(0.015, 0.15 * abs(p_fine.cm_alpha))


def test_crossover_parametric_config_produces_valid_child() -> None:
    """Two-parent crossover must preserve valid bounds and compile cleanly."""
    import random
    from milcy.search.mutation import crossover_parametric_config

    pa = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=3, nose_length_ratio=0.45, nose_ballast_g=1.4),
        wing=ParametricWingSpec(wingspan_ratio=0.80, dihedral_deg=4.0, elevon_left_deg=2.0, elevon_right_deg=2.0),
    )
    pb = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=5, nose_length_ratio=0.30, nose_ballast_g=0.6),
        wing=ParametricWingSpec(wingspan_ratio=0.65, dihedral_deg=2.0, elevon_left_deg=4.0, elevon_right_deg=4.0),
    )
    child = crossover_parametric_config(pa, pb, rng=random.Random(42))
    assert child.nose.nose_ballast_g == 0.0 and child.paper_gsm == 80.0
    assert 0.65 <= child.wing.wingspan_ratio <= 0.80
    cand = OrigamiAdapter().compile_candidate(child, candidate_id="xover-01")
    assert cand.metadata["tier0_valid"] is True


def test_printable_a4_unwraps_summary_json_and_viewer_reads_vlm_polar(tmp_path: Path) -> None:
    """generate_printable_a4.py must unwrap summary.json top_results and viewer must read data.vlm_polar."""
    import importlib.util
    from milcy.cli import run_pipeline

    out_dir = tmp_path / "run"
    summary = run_pipeline(
        iterations=4, seed=42, output_dir=str(out_dir), top_k=1,
        trim_iterations=2, bootstrap_count=2, mcts_iterations=4, device="cpu",
    )
    assert summary["top_results"]
    assert isinstance(summary["top_results"][0]["metadata"].get("macro_steps"), list)
    spec = importlib.util.spec_from_file_location(
        "gen_a4_mod", Path(__file__).resolve().parent.parent / "tools" / "generate_printable_a4.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    png_path = tmp_path / "sheet.png"
    mod.render_a4_printable_sheet(summary, png_path, include_manual_page=True, dpi=72)
    assert png_path.exists()

    viewer_src = (Path(__file__).resolve().parent.parent / "tools" / "templates" / "elite_viewer.html").read_text(encoding="utf-8")
    assert "elite.vlm_polar" not in viewer_src
    assert "data.vlm_polar" in viewer_src


def test_corner_and_collar_creases_reach_a4_top_edge_without_tear() -> None:
    """Corner and collar folds must always hit the A4 top edge (v=1.0) so real paper folds cleanly without tearing."""
    adapter = OrigamiAdapter()
    for nose_len in (0.22, 0.28, 0.40, 0.55):
        cfg = ParametricOrigamiConfig(nose=ParametricNoseSpec(nose_length_ratio=nose_len))
        cand = adapter.compile_candidate(cfg, candidate_id=f"fold-top-{nose_len:.2f}")
        assert cand.metadata["tier0_valid"] is True
        assert cand.raw_genome is not None
        for st in cand.raw_genome.steps:
            lbl = str(st.label).lower()
            if "corner_" in lbl or "collar_" in lbl:
                v_max = max(st.crease_line[0][1], st.crease_line[1][1])
                assert v_max >= 0.999, f"{lbl} at nose_len={nose_len} stops below top edge: v_max={v_max}"


def test_parametric_origami_config_from_dict_roundtrip() -> None:
    orig = ParametricOrigamiConfig(
        paper_gsm=120.0,
        grain_angle_deg=15.0,
    )
    payload = orig.to_dict()
    restored = ParametricOrigamiConfig.from_dict(payload)
    assert restored == orig
    assert isinstance(restored.nose.fold_angles_deg, tuple)


def test_benchmark_clamps_fold_count_to_layout_ssot_preventing_stiffness_reward_hacking() -> None:
    """Out-of-range fold_count (>6 or <3) must match canonical layout SSOT [3, 6] in polar, flex, and HF."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")

    # Upper bound: fold_count=50 must not inflate aeroelastic stiffness beyond fold_count=6
    c6 = adapter.compile_candidate(
        ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=6), paper_gsm=80.0),
        candidate_id="ssot-fc6",
    )
    c50 = adapter.compile_candidate(
        ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=50), paper_gsm=80.0),
        candidate_id="ssot-fc50",
    )
    r6 = bench.evaluate(c6)
    r50 = bench.evaluate(c50)
    assert r50.composite_score == r6.composite_score
    assert c50.metadata["vlm_polar"]["stiffness_factor"] == c6.metadata["vlm_polar"]["stiffness_factor"]
    assert c50.metadata["vlm_polar"]["cd0"] == c6.metadata["vlm_polar"]["cd0"]

    hf6 = bench.evaluate_high_fidelity(c6, n_span=12, n_chord=6)
    hf50 = bench.evaluate_high_fidelity(c50, n_span=12, n_chord=6)
    assert hf50.composite_score == hf6.composite_score
    assert c50.metadata["vlm_polar"]["stiffness_factor"] == c6.metadata["vlm_polar"]["stiffness_factor"]

    # Lower bound: fold_count=1 must match canonical fold_count=3 (no underestimated nose thickness drag)
    c3 = adapter.compile_candidate(
        ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=3), paper_gsm=80.0),
        candidate_id="ssot-fc3",
    )
    c1 = adapter.compile_candidate(
        ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=1), paper_gsm=80.0),
        candidate_id="ssot-fc1",
    )
    r3 = bench.evaluate(c3)
    r1 = bench.evaluate(c1)
    assert r1.composite_score == r3.composite_score
    assert c1.metadata["vlm_polar"]["cd0"] == c3.metadata["vlm_polar"]["cd0"]
    assert c1.metadata["vlm_polar"]["stiffness_factor"] == c3.metadata["vlm_polar"]["stiffness_factor"]

    # Non-buckling valid 80g/m^2 lower-bound parity check (avoids hollow 0.0 == 0.0 comparison)
    c3_ok = adapter.compile_candidate(
        ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=3),
            wing=ParametricWingSpec(wingspan_ratio=0.55, dihedral_deg=12.0, has_winglet=True),
            paper_gsm=80.0,
        ),
        candidate_id="ssot-fc3-ok",
    )
    c1_ok = adapter.compile_candidate(
        ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=1),
            wing=ParametricWingSpec(wingspan_ratio=0.55, dihedral_deg=12.0, has_winglet=True),
            paper_gsm=80.0,
        ),
        candidate_id="ssot-fc1-ok",
    )
    r3_ok = bench.evaluate(c3_ok)
    r1_ok = bench.evaluate(c1_ok)
    assert r3_ok.valid and r1_ok.valid and r3_ok.composite_score > 0.0
    assert r1_ok.composite_score == r3_ok.composite_score
    assert c1_ok.metadata["vlm_polar"]["cd0"] == c3_ok.metadata["vlm_polar"]["cd0"]


def test_benchmark_clamps_dihedral_to_layout_ssot_in_polar_and_hf() -> None:
    """Out-of-range dihedral_deg (>15 or <-5) must match canonical layout SSOT [-5, 15] in VLM Cl_beta."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")

    for clamped_deg, raw_deg in ((15.0, 45.0), (-5.0, -20.0)):
        c_ref = adapter.compile_candidate(
            ParametricOrigamiConfig(wing=ParametricWingSpec(dihedral_deg=clamped_deg, has_winglet=False)),
            candidate_id=f"ssot-dih-ref-{clamped_deg}",
        )
        c_raw = adapter.compile_candidate(
            ParametricOrigamiConfig(wing=ParametricWingSpec(dihedral_deg=raw_deg, has_winglet=False)),
            candidate_id=f"ssot-dih-raw-{raw_deg}",
        )
        p_ref = bench.build_polar(c_ref, speed_mps=8.0)
        p_raw = bench.build_polar(c_raw, speed_mps=8.0)
        assert p_raw.dihedral_deg == clamped_deg
        assert p_raw.cl_beta == p_ref.cl_beta

        hf_ref = bench.evaluate_high_fidelity(c_ref, n_span=12, n_chord=6)
        hf_raw = bench.evaluate_high_fidelity(c_raw, n_span=12, n_chord=6)
        assert hf_raw.composite_score == hf_ref.composite_score

        # Non-buckling valid 80g/m^2 HF parity check (unconditional polar & positive score assertions)
        c_ref_ok = adapter.compile_candidate(
            ParametricOrigamiConfig(
                nose=ParametricNoseSpec(fold_count=5),
                wing=ParametricWingSpec(wingspan_ratio=0.45, dihedral_deg=clamped_deg, has_winglet=False),
                paper_gsm=80.0,
            ),
            candidate_id=f"ssot-dih-ref-ok-{clamped_deg}",
        )
        c_raw_ok = adapter.compile_candidate(
            ParametricOrigamiConfig(
                nose=ParametricNoseSpec(fold_count=5),
                wing=ParametricWingSpec(wingspan_ratio=0.45, dihedral_deg=raw_deg, has_winglet=False),
                paper_gsm=80.0,
            ),
            candidate_id=f"ssot-dih-raw-ok-{raw_deg}",
        )
        hf_ref_ok = bench.evaluate_high_fidelity(c_ref_ok, n_span=12, n_chord=6)
        hf_raw_ok = bench.evaluate_high_fidelity(c_raw_ok, n_span=12, n_chord=6)
        assert hf_ref_ok.valid and hf_raw_ok.valid and hf_ref_ok.composite_score > 0.0
        assert hf_raw_ok.composite_score == hf_ref_ok.composite_score
        assert "vlm_polar" in c_ref_ok.metadata and "vlm_polar" in c_raw_ok.metadata
        assert c_raw_ok.metadata["vlm_polar"]["cl_beta"] == c_ref_ok.metadata["vlm_polar"]["cl_beta"]


def test_elastica_follower_load_high_load_never_returns_nan_and_preserves_inextensibility() -> None:
    """ISS-202: follower-load elastica must remain finite, inextensible, and buckled across extreme loads."""
    import math
    from milcy.aero.aeroelastic import elastica_cantilever_tip

    L, ei = 0.1, 1.0e-3
    for n_st in (40, 80):
        for exp_i in range(10, 101, 5):
            lam = 10.0 ** (exp_i / 10.0)
            z, y, th = elastica_cantilever_tip(L, lam * ei / (L ** 3), ei, n_steps=n_st, follower_load=True)
            assert math.isfinite(z) and math.isfinite(y) and math.isfinite(th)
            assert math.hypot(z, y) <= L + 1.0e-9

    # Extreme loads that previously overflowed RK4 to NaN must report a buckled state
    for w_ext in (10.0, 1.0e6, float("inf")):
        z, y, th = elastica_cantilever_tip(0.15, w_ext, 1.0e-7, n_steps=40, follower_load=True)
        assert math.isfinite(z) and math.isfinite(y) and math.isfinite(th)
        assert (z <= 0.0) or (abs(th) > 0.5 * math.pi)
        assert math.hypot(z, y) <= 0.15 + 1.0e-9


def test_compute_aeroelastic_flex_treats_nonfinite_elastica_as_buckled(monkeypatch) -> None:
    """ISS-202: benchmark.py must treat non-finite elastica output as buckled (never stiffness_factor=1.0)."""

    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="nan-buckle-01")
    polar = bench.build_polar(cand, speed_mps=8.0)

    monkeypatch.setattr(
        "milcy.aero.benchmark.elastica_cantilever_tip",
        lambda *args, **kwargs: (float("nan"), float("nan"), float("nan")),
    )
    tip_ratio, dih_shift, stiff = bench.compute_aeroelastic_flex(cand, polar, speed_mps=10.0)
    assert tip_ratio == 1.0
    assert dih_shift == 30.0
    assert stiff == 0.0
    assert stiff < 0.2
