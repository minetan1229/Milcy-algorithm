"""Regression tests for Issue #175: 4-valent gusset spherical closure audit & strict_v2 C1 profile."""

from __future__ import annotations

from milcy.interfaces import ParametricKeelSpec, ParametricNoseSpec, ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from milcy.origami.layout import compute_origami_layout_params, validate_4valent_gusset_vertex


def test_iss175_4valent_gusset_vertex_spherical_closure_and_sliver_rejection() -> None:
    cfg_sliver = ParametricOrigamiConfig(
        wing=ParametricWingSpec(has_winglet=True, winglet_angle_deg=45.0, elevon_left_deg=4.0, elevon_right_deg=4.0)
    )
    lp_s = compute_origami_layout_params(cfg_sliver)
    audit_s = validate_4valent_gusset_vertex(
        lp_s.winglet_u, lp_s.elevon_v, lp_s.wing_u, lp_s.winglet_angle, lp_s.elevon_left, on_keel=False, u_limit=lp_s.wing_u
    )
    assert float(audit_s["closure_residual"]) < 1.0e-6
    assert abs(float(audit_s["sector_sum_deg"]) - 360.0) < 1.0e-4
    assert audit_s["valid"] is False
    assert any("sliver sector" in str(r) for r in audit_s["reasons"])

    cfg_ok = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=3, taper_ratio=0.72, nose_length_ratio=0.35),
        keel=ParametricKeelSpec(keel_depth_ratio=0.10),
        wing=ParametricWingSpec(wingspan_ratio=0.75, dihedral_deg=4.0, has_winglet=True, winglet_angle_deg=45.0, elevon_left_deg=10.0, elevon_right_deg=10.0),
    )
    lp_ok = compute_origami_layout_params(cfg_ok)
    audit_ok = validate_4valent_gusset_vertex(
        lp_ok.winglet_u, lp_ok.elevon_v, lp_ok.wing_u, lp_ok.winglet_angle, lp_ok.elevon_left, on_keel=False, u_limit=lp_ok.wing_u
    )
    assert audit_ok["valid"] is True
    assert float(audit_ok["closure_residual"]) < 1.0e-6
    assert abs(float(audit_ok["sector_sum_deg"]) - 360.0) < 1.0e-4
    assert float(audit_ok["min_sector_deg"]) >= 5.0


def test_iss175_strict_v2_c1_profile_admits_geometrically_valid_4valent_gusset() -> None:
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=3, taper_ratio=0.72, nose_length_ratio=0.35),
        keel=ParametricKeelSpec(keel_depth_ratio=0.10),
        wing=ParametricWingSpec(wingspan_ratio=0.75, dihedral_deg=4.0, has_winglet=True, winglet_angle_deg=45.0, elevon_left_deg=10.0, elevon_right_deg=10.0),
    )
    ad_hand = OrigamiAdapter(strict_v2=True, allow_4valent_gusset=False)
    c_hand = ad_hand.compile_candidate(cfg, candidate_id="iss175_hand", include_macro=False)
    ok_hand, reasons_hand = validate_tier0(c_hand)
    assert not ok_hand
    assert any("4-valent winglet-elevon gusset" in r for r in reasons_hand)

    ad_c1 = OrigamiAdapter(strict_v2=True, allow_4valent_gusset=True)
    c_c1 = ad_c1.compile_candidate(cfg, candidate_id="iss175_c1", include_macro=False)
    ok_c1, reasons_c1 = validate_tier0(c_c1)
    assert not any("not hand-foldable" in r for r in reasons_c1)
    audits = c_c1.metadata.get("gusset_audit")
    assert isinstance(audits, list) and len(audits) == 2
    assert all(a["valid"] and float(a["closure_residual"]) < 1.0e-6 for a in audits)
    assert ok_c1 is True


def test_iss175_negative_elevon_on_keel_and_asymmetric_mirror_parity() -> None:
    # Negative elevon uses on_keel=True with wing_angle & keel_offset_u; -10 deg is a sliver (< 5 deg) and must fail
    cfg_neg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=3, taper_ratio=0.72, nose_length_ratio=0.35),
        keel=ParametricKeelSpec(keel_depth_ratio=0.10),
        wing=ParametricWingSpec(wingspan_ratio=0.75, dihedral_deg=4.0, has_winglet=True, winglet_angle_deg=45.0, elevon_left_deg=-10.0, elevon_right_deg=-10.0),
    )
    ad = OrigamiAdapter(strict_v2=True, allow_4valent_gusset=True)
    c_neg = ad.compile_candidate(cfg_neg, candidate_id="iss175_neg", include_macro=False)
    ok_neg, reasons_neg = validate_tier0(c_neg)
    assert not ok_neg
    assert any("sliver sector" in r for r in reasons_neg)

    # Asymmetric keel crease_offset_u=0.52 must audit distinct left/right gusset angles matching layout.py
    cfg_asym = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=3, taper_ratio=0.72, nose_length_ratio=0.35),
        keel=ParametricKeelSpec(keel_depth_ratio=0.10, crease_offset_u=0.52),
        wing=ParametricWingSpec(wingspan_ratio=0.75, dihedral_deg=4.0, has_winglet=True, winglet_angle_deg=45.0, elevon_left_deg=10.0, elevon_right_deg=10.0),
    )
    lp = compute_origami_layout_params(cfg_asym)
    c_asym = ad.compile_candidate(cfg_asym, candidate_id="iss175_asym", include_macro=False)
    audits = c_asym.metadata["gusset_audit"]
    assert abs(float(audits[0]["gusset_angle_deg"]) - lp.elevon_gusset_l_angle_deg) < 1.0e-9
    assert abs(float(audits[1]["gusset_angle_deg"]) - lp.elevon_gusset_r_angle_deg) < 1.0e-9
    assert abs(float(audits[0]["gusset_angle_deg"]) - float(audits[1]["gusset_angle_deg"])) > 0.1


def test_iss175_full_so3_closure_fold_limit_and_3d_area_conservation() -> None:
    from milcy.origami.domain import SHEET_LENGTH_M, SHEET_WIDTH_M
    from milcy.origami.genome import fold_genome

    res = validate_4valent_gusset_vertex(0.18, 0.12, 0.35, 60.0, 15.0)
    assert res["valid"] is True
    assert float(res["so3_closure_residual"]) < 1.0e-12
    assert abs(float(res["induced_seam_fold_deg"]) + 60.0) < 1.0e-6

    # Reject near-180 deg self-penetrating gusset fold (e.g. steep winglet + shallow elevon)
    res_extreme = validate_4valent_gusset_vertex(0.18, 0.12, 0.35, 90.0, 3.0, max_gusset_fold_deg=175.0)
    assert res_extreme["valid"] is False
    assert any("self-penetration" in str(r) for r in res_extreme["reasons"])

    # Verify actual 3D folded mesh conserves total A4 sheet area (zero stretching) with active gusset
    adapter = OrigamiAdapter(strict_v2=True, allow_4valent_gusset=True)
    cfg = ParametricOrigamiConfig(
        wing=ParametricWingSpec(winglet_angle_deg=60.0, has_winglet=True, elevon_left_deg=12.0, elevon_right_deg=12.0)
    )
    cand = adapter.compile_candidate(cfg, candidate_id="iss175-area-check", include_macro=False)
    folded = fold_genome(cand.raw_genome)
    total_area = sum(float(f.area_m2) for f in folded.faces)
    expected_area = SHEET_WIDTH_M * SHEET_LENGTH_M
    assert abs(total_area - expected_area) < 1.0e-6


def test_iss175_hinge_penetrations_always_checked_even_when_strict_v2_false() -> None:
    """Topological self-penetration check must run unconditionally even under legacy strict_v2=False."""
    cfg = ParametricOrigamiConfig()
    ad = OrigamiAdapter(strict_v2=False)
    cand = ad.compile_candidate(cfg, candidate_id="iss175_hinge_always_on", include_macro=False)
    assert "hinge_penetrations" in cand.metadata
    assert isinstance(cand.metadata["hinge_penetrations"], int)
    assert cand.metadata["hinge_penetrations"] >= 0


def test_iss175_c1_3d_mesh_isometry_and_adapter_validate_tier0_forwarding() -> None:
    """C1 4-valent gusset must satisfy SO(3) rigid isometry, A4 area conservation, and adapter.validate_tier0 forwarding."""
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=3, taper_ratio=0.72, nose_length_ratio=0.35),
        keel=ParametricKeelSpec(keel_depth_ratio=0.10),
        wing=ParametricWingSpec(
            wingspan_ratio=0.75,
            dihedral_deg=4.0,
            has_winglet=True,
            winglet_angle_deg=45.0,
            elevon_left_deg=10.0,
            elevon_right_deg=10.0,
        ),
    )
    ad = OrigamiAdapter(strict_v2=True, allow_4valent_gusset=True)
    cand = ad.compile_candidate(cfg, candidate_id="iss175_iso", include_macro=False)
    ok, reasons = ad.validate_tier0(cand)
    assert ok is True, f"Expected valid C1 gusset, got reasons={reasons}"
    iso = cand.metadata.get("gusset_isometry")
    assert isinstance(iso, dict) and iso["valid"] is True
    assert float(iso["max_orth_err"]) < 1.0e-6
    assert float(iso["max_det_err"]) < 1.0e-6
    assert float(iso["area_rel_err"]) < 1.0e-3
    assert float(iso["elevon_slit_gap_mm"]) <= 1.0e-3


def test_iss175_mutation_and_crossover_explore_valid_c1_gussets_under_strict_v2() -> None:
    """With strict_v2=True and allow_4valent_gusset=True, mutation/crossover generate valid hand-foldable C1 gussets."""
    import random
    from milcy.search.mutation import crossover_parametric_config, mutate_parametric_config

    seed_a = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=3, taper_ratio=0.72, nose_length_ratio=0.35),
        keel=ParametricKeelSpec(keel_depth_ratio=0.10),
        wing=ParametricWingSpec(
            wingspan_ratio=0.72,
            dihedral_deg=4.0,
            has_winglet=True,
            winglet_angle_deg=30.0,
            elevon_left_deg=8.0,
            elevon_right_deg=8.0,
        ),
    )
    seed_b = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=3, taper_ratio=0.68, nose_length_ratio=0.32),
        keel=ParametricKeelSpec(keel_depth_ratio=0.10),
        wing=ParametricWingSpec(
            wingspan_ratio=0.75,
            dihedral_deg=3.0,
            has_winglet=True,
            winglet_angle_deg=45.0,
            elevon_left_deg=10.0,
            elevon_right_deg=10.0,
        ),
    )
    ad = OrigamiAdapter(strict_v2=True, allow_4valent_gusset=True)
    rng = random.Random(175)
    valid_count = 0
    gusset_valid_count = 0
    for idx in range(25):
        base = crossover_parametric_config(seed_a, seed_b, rng=rng, strict_v2=True, allow_4valent_gusset=True) if idx % 2 == 0 else seed_a
        child = mutate_parametric_config(base, mutation_rate=0.6, rng=rng, strict_v2=True, allow_4valent_gusset=True)
        cand = ad.compile_candidate(child, candidate_id=f"iss175_mut_{idx}", include_macro=False)
        ok, _ = ad.validate_tier0(cand)
        if ok:
            valid_count += 1
            if child.wing.has_winglet and (abs(child.wing.elevon_left_deg) > 1.0e-3 or abs(child.wing.elevon_right_deg) > 1.0e-3):
                gusset_valid_count += 1
    assert valid_count >= 22, f"Expected high strict_v2 C1 pass rate, got {valid_count}/25"
    assert gusset_valid_count >= 5, f"Expected active valid C1 gussets to be explored, got {gusset_valid_count}"


def test_iss175_cli_run_pipeline_records_allow_4valent_gusset(tmp_path) -> None:
    """run_pipeline with strict_v2=True and allow_4valent_gusset=True records the C1 profile flag in summary.json."""
    from milcy.cli import run_pipeline

    summary = run_pipeline(
        iterations=2,
        seed=42,
        output_dir=str(tmp_path / "iss175_c1_cli"),
        top_k=1,
        trim_iterations=0,
        bootstrap_count=2,
        mcts_iterations=4,
        use_mcts=False,
        use_trim=False,
        strict_v2=True,
        allow_4valent_gusset=True,
    )
    assert summary["config_snapshot"]["strict_v2"] is True
    assert summary["config_snapshot"]["allow_4valent_gusset"] is True

def test_iss175_cli_run_pipeline_defaults_to_strict_v2_c1_profile(tmp_path) -> None:
    """run_pipeline defaults to strict_v2=True and allow_4valent_gusset=True (Plan A C1 profile)."""
    from milcy.cli import run_pipeline

    out_dir = tmp_path / "iss175_default_c1"
    summary = run_pipeline(
        iterations=2,
        seed=7,
        output_dir=str(out_dir),
        device="cpu",
        top_k=1,
        mcts_iterations=0,
        trim_iterations=0,
        use_mcts=False,
        use_trim=False,
    )
    assert summary["config_snapshot"]["strict_v2"] is True
    assert summary["config_snapshot"]["allow_4valent_gusset"] is True
def test_iss175_strict_v2_default_config_passes_tier0_both_profiles() -> None:
    """ParametricOrigamiConfig.strict_v2_default() must pass Tier 0 under both strict_v2 profiles."""
    cfg = ParametricOrigamiConfig.strict_v2_default()
    for allow_gusset in (False, True):
        ad = OrigamiAdapter(strict_v2=True, allow_4valent_gusset=allow_gusset)
        cand = ad.compile_candidate(cfg, candidate_id=f"strict_v2_default_{allow_gusset}", include_macro=False)
        ok, reasons = ad.validate_tier0(cand)
        assert ok is True, f"strict_v2_default failed for allow_4valent_gusset={allow_gusset}: {reasons}"
