"""Tests for physical hand-foldability constraints under strict_v2=True (Issue #145)."""

from __future__ import annotations

from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import (
    MIN_HAND_FOLD_CREASE_LENGTH_MM,
    MIN_HAND_FOLD_FACE_WIDTH_MM,
    MIN_HOLDABLE_ELEVON_DEG,
    OrigamiAdapter,
    validate_tier0,
)
from tools.run_paper_benchmarks import reference_hand_designs


def test_strict_v2_rejects_submillimeter_4valent_gusset_and_tiny_elevon() -> None:
    """Simultaneous winglet + tiny elevon creates a ~0.63 mm 4-valent gusset and unholdable 1 deg trim."""
    cfg_unfoldable = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.55, nose_length_ratio=0.28, nose_ballast_g=0.0),
        keel=ParametricKeelSpec(keel_depth_ratio=0.09),
        wing=ParametricWingSpec(
            wingspan_ratio=0.55,
            dihedral_deg=4.0,
            elevon_left_deg=1.0,
            elevon_right_deg=1.0,
            winglet_angle_deg=45.0,
            has_winglet=True,
        ),
        paper_gsm=80.0,
    )
    adapter_v1 = OrigamiAdapter(strict_v2=False)
    cand_v1 = adapter_v1.compile_candidate(cfg_unfoldable, candidate_id="legacy-gusset-v1")
    ok_v1, _ = validate_tier0(cand_v1, strict_v2=False)
    assert ok_v1 is True

    ok_v2, reasons_v2 = validate_tier0(cand_v1, strict_v2=True)
    assert ok_v2 is False
    assert any("paper springback floor" in r for r in reasons_v2)
    assert any("minimum panel/gusset width" in r for r in reasons_v2)


def test_strict_v2_rejects_tiny_multilayer_nose_crease() -> None:
    """fold_count=5 produces a ~5.6 mm oblique nose crease below the 7.0 mm hand-fold floor."""
    cfg_fc5 = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=5, taper_ratio=0.65, nose_length_ratio=0.30, nose_ballast_g=0.0),
        keel=ParametricKeelSpec(keel_depth_ratio=0.08),
        wing=ParametricWingSpec(
            wingspan_ratio=0.58,
            dihedral_deg=3.5,
            elevon_left_deg=0.0,
            elevon_right_deg=0.0,
            winglet_angle_deg=45.0,
            has_winglet=True,
        ),
        paper_gsm=80.0,
    )
    adapter = OrigamiAdapter(strict_v2=True)
    cand = adapter.compile_candidate(cfg_fc5, candidate_id="fc5-tiny-nose")
    ok_v2, reasons_v2 = validate_tier0(cand, strict_v2=True)
    assert ok_v2 is False
    assert any(f"< min {MIN_HAND_FOLD_CREASE_LENGTH_MM:.1f} mm" in r for r in reasons_v2)


def test_strict_v2_rejects_narrow_gusset_even_with_holdable_elevon() -> None:
    """Winglet + 5 deg elevon still produces a ~2.42 mm gusset (< 3.0 mm floor) and is rejected under strict_v2."""
    cfg_narrow = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.62, nose_length_ratio=0.30, nose_ballast_g=0.0),
        keel=ParametricKeelSpec(keel_depth_ratio=0.08),
        wing=ParametricWingSpec(
            wingspan_ratio=0.60,
            dihedral_deg=3.5,
            elevon_left_deg=5.0,
            elevon_right_deg=5.0,
            winglet_angle_deg=45.0,
            has_winglet=True,
        ),
        paper_gsm=80.0,
    )
    adapter = OrigamiAdapter(strict_v2=True)
    cand = adapter.compile_candidate(cfg_narrow, candidate_id="narrow-gusset-5deg")
    ok_v2, reasons_v2 = validate_tier0(cand, strict_v2=True)
    assert ok_v2 is False
    assert any(f"< min {MIN_HAND_FOLD_FACE_WIDTH_MM:.1f} mm" in r for r in reasons_v2)


def test_reference_hand_designs_all_pass_strict_v2_hand_foldability() -> None:
    """All canonical reference_hand_designs must pass strict_v2 physical hand-foldability."""
    assert MIN_HAND_FOLD_CREASE_LENGTH_MM == 7.0
    assert MIN_HAND_FOLD_FACE_WIDTH_MM == 3.0
    assert MIN_HOLDABLE_ELEVON_DEG == 2.0

    adapter = OrigamiAdapter(strict_v2=True)
    refs = reference_hand_designs()
    assert len(refs) == 3
    for name, cfg in refs.items():
        cand = adapter.compile_candidate(cfg, candidate_id=name)
        ok_v2, reasons_v2 = validate_tier0(cand, strict_v2=True)
        assert ok_v2 is True, f"{name} failed strict_v2 hand-foldability: {reasons_v2}"


def test_strict_v2_mutation_and_crossover_respect_hand_foldability_bounds() -> None:
    """strict_v2=True mutation/crossover cap fold_count<=4, avoid springback dead-band, and separate winglet+elevon."""
    import random

    from milcy.search.mutation import crossover_parametric_config, mutate_parametric_config

    rng = random.Random(42)
    adapter = OrigamiAdapter(strict_v2=True)
    base = ParametricOrigamiConfig()

    passed = 0
    for _ in range(40):
        child = mutate_parametric_config(base, mutation_rate=0.6, rng=rng, strict_v2=True)
        assert 3 <= child.nose.fold_count <= 4
        if child.wing.has_winglet:
            assert child.wing.elevon_left_deg == 0.0
            assert child.wing.elevon_right_deg == 0.0
        else:
            for e in (child.wing.elevon_left_deg, child.wing.elevon_right_deg):
                assert e == 0.0 or abs(e) >= MIN_HOLDABLE_ELEVON_DEG
        ok, _ = validate_tier0(adapter.compile_candidate(child), strict_v2=True)
        if ok:
            passed += 1
    assert passed >= 30, f"Expected high strict_v2 pass rate, got {passed}/40"

    # Zero-mutation fallback must also stay hand-foldable
    same_wl = mutate_parametric_config(
        ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=3, taper_ratio=0.70, nose_length_ratio=0.34),
            wing=ParametricWingSpec(has_winglet=True, elevon_left_deg=0.0, elevon_right_deg=0.0),
        ),
        mutation_rate=0.0,
        rng=random.Random(1),
        strict_v2=True,
    )
    assert same_wl.wing.elevon_left_deg == 0.0
    assert same_wl.wing.elevon_right_deg == 0.0

    # Crossover between opposite elevons and fold_count=5 parents must stay compliant
    pa = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=5),
        wing=ParametricWingSpec(elevon_left_deg=2.0, elevon_right_deg=2.0, has_winglet=False),
    )
    pb = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=5),
        wing=ParametricWingSpec(elevon_left_deg=-2.0, elevon_right_deg=-2.0, has_winglet=False),
    )
    for seed in range(10):
        x = crossover_parametric_config(pa, pb, rng=random.Random(seed), strict_v2=True)
        assert x.nose.fold_count <= 4
        for e in (x.wing.elevon_left_deg, x.wing.elevon_right_deg):
            assert e == 0.0 or abs(e) >= MIN_HOLDABLE_ELEVON_DEG


def test_nose_lock_valley_polarity_full_collar_span_and_zero_elevon_hidden() -> None:
    """nose_lock_fold must be valley (mountain=False), span collar-to-collar, and 0-deg elevon must be omitted."""
    from milcy.origami.kernel_25d import compile_macro_origami
    from tools._crease_style import build_dynamic_badge_map, resolve_canonical_crease_style

    cfg = reference_hand_designs()["ref_classic_dart"]
    macros, _ = compile_macro_origami(cfg)
    nl = [m for m in macros if m.name == "nose_lock_fold"]
    assert len(nl) == 1
    assert nl[0].mountain is False
    span_mm = abs(nl[0].line_p1[0] - nl[0].line_p0[0]) * 210.0
    assert span_mm > 20.0, f"nose_lock_fold should span collar-to-collar (>20mm), got {span_mm:.2f}mm"

    is_mtn, _, _ = resolve_canonical_crease_style("nose_lock_l", raw_mountain=False)
    assert is_mtn is False

    # Zero-degree elevon must not emit elevon_reflex_trim macro step or badge
    assert all(m.name != "elevon_reflex_trim" for m in macros)
    cand = OrigamiAdapter(strict_v2=True).compile_candidate(cfg, candidate_id="dart-zero-elevon")
    bmap = build_dynamic_badge_map(cand.raw_genome.steps)
    assert "elevon" not in bmap


def test_generate_printable_a4_warns_on_strict_v2_violation(tmp_path) -> None:
    """generate_printable_a4 must warn when asked to print an airframe violating strict_v2."""
    import warnings

    from tools.generate_printable_a4 import render_a4_printable_sheet

    bad_cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=5, taper_ratio=0.65, nose_length_ratio=0.30, nose_ballast_g=0.0),
        wing=ParametricWingSpec(elevon_left_deg=1.0, elevon_right_deg=1.0, has_winglet=True),
    )
    cand = OrigamiAdapter(strict_v2=False).compile_candidate(bad_cfg, candidate_id="bad-print")
    out_png = tmp_path / "bad_preview.png"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        render_a4_printable_sheet(cand.to_dict(), out_png, dpi=72)
    assert any("strict_v2" in str(w.message) for w in caught)


def test_engine_fallback_and_cli_summary_record_strict_v2(tmp_path) -> None:
    """MAPElitesEngine fallback under strict_v2 must return a valid elite, and CLI summary.json must record strict_v2."""
    from milcy.aero.benchmark import DeterministicFlightBenchmark
    from milcy.cli import run_pipeline
    from milcy.search import MAPElitesGridArchive
    from milcy.search.engine import MAPElitesEngine

    # Empty archive + 0 iterations triggers global_best is None fallback path
    engine = MAPElitesEngine(
        archive=MAPElitesGridArchive(),
        adapter=OrigamiAdapter(strict_v2=True),
        benchmark=DeterministicFlightBenchmark(duration_s=1.0, dt=0.002, device="cpu"),
        seed=42,
    )
    best = engine.run_iterations(0)
    assert best is not None
    ok_v2, reasons_v2 = validate_tier0(best, strict_v2=True)
    assert ok_v2 is True, f"strict_v2 engine fallback failed Tier-0: {reasons_v2}"

    summary = run_pipeline(
        iterations=1,
        seed=42,
        output_dir=str(tmp_path / "cli_v2"),
        top_k=1,
        trim_iterations=0,
        use_mcts=False,
        bootstrap_count=1,
        strict_v2=True,
    )
    assert summary["config_snapshot"]["strict_v2"] is True


def test_strict_v2_rejects_large_elevon_4valent_winglet_gusset() -> None:
    """Even when elevon=10 deg makes the gusset wider than 3 mm, the ~82 deg 4-valent vertex must be rejected under strict_v2."""
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=3, taper_ratio=0.72, nose_length_ratio=0.35),
        keel=ParametricKeelSpec(keel_depth_ratio=0.10),
        wing=ParametricWingSpec(
            wingspan_ratio=0.75,
            dihedral_deg=4.0,
            elevon_left_deg=10.0,
            elevon_right_deg=10.0,
            has_winglet=True,
        ),
    )
    cand = OrigamiAdapter(strict_v2=True).compile_candidate(cfg, candidate_id="wl-10deg-gusset")
    ok_v2, reasons_v2 = validate_tier0(cand, strict_v2=True)
    assert ok_v2 is False
    assert any("4-valent winglet-elevon gusset" in r for r in reasons_v2)
