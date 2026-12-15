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
