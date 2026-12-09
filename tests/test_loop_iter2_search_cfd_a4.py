"""Regression tests for Loop Iteration 2: Search/QD, OpenFOAM CFD, STL, and A4 manual fixes."""

from __future__ import annotations

from pathlib import Path

from milcy.cfd.openfoam_case import generate_openfoam_case, parse_openfoam_force_coeffs
from milcy.cfd.stl_export import export_candidate_to_stl
from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.kernel_25d import compile_macro_origami
from milcy.search.grid import MAPElitesGridArchive
from milcy.search.surrogate import extract_config_features


def test_surrogate_features_distinguish_winglet_and_elevon_asymmetry() -> None:
    """Surrogate feature extractor must capture has_winglet and elevon asymmetry."""
    c_wl = ParametricOrigamiConfig(wing=ParametricWingSpec(has_winglet=True, elevon_left_deg=2.0, elevon_right_deg=2.0))
    c_no = ParametricOrigamiConfig(wing=ParametricWingSpec(has_winglet=False, elevon_left_deg=2.0, elevon_right_deg=2.0))
    c_as = ParametricOrigamiConfig(wing=ParametricWingSpec(has_winglet=True, elevon_left_deg=4.0, elevon_right_deg=0.0))
    f_wl = extract_config_features(c_wl)
    f_no = extract_config_features(c_no)
    f_as = extract_config_features(c_as)
    assert f_wl.shape == (12,)
    assert not (f_wl == f_no).all()
    assert not (f_wl == f_as).all()


def test_curiosity_is_bounded_and_decays_immediately() -> None:
    """Curiosity must stay capped at +5.0 so a hot bin decays immediately on failure."""
    archive = MAPElitesGridArchive()
    b = (1, 1, 1)
    for _ in range(20):
        archive.record_parent_outcome(b, True)
    assert archive.curiosity[b] == 5.0
    archive.record_parent_outcome(b, False)
    assert archive.curiosity[b] == 4.5


def test_openfoam_pimple_solvers_and_13col_parser(tmp_path: Path) -> None:
    """pimpleFoam case must define pFinal/(U|k|omega)Final, STL solid airframe, and parse v2212+ 13-col dat."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="cfd-iter2")
    stl_path, _ = export_candidate_to_stl(cand, tmp_path / "stl")
    case_dir = generate_openfoam_case(stl_path, tmp_path / "case", solver="pimpleFoam")
    case_stl = (case_dir / "constant" / "triSurface" / "airframe.stl").read_text(encoding="utf-8").splitlines()
    assert case_stl[0] == "solid airframe"
    fv_sol = (case_dir / "system" / "fvSolution").read_text(encoding="utf-8")
    fv_sch = (case_dir / "system" / "fvSchemes").read_text(encoding="utf-8")
    assert "pFinal" in fv_sol
    assert '"(U|k|omega|ReThetat|gammaInt)Final"' in fv_sol
    assert "bounded Gauss" not in fv_sch

    # OpenFOAM v2212+ 13-column layout: Time Cd Cd(f) Cd(r) Cl Cl(f) Cl(r) CmPitch CmRoll CmYaw Cs Cs(f) Cs(r)
    dat = tmp_path / "coefficient.dat"
    dat.write_text(
        "# Force coefficients\n"
        "# Time Cd Cd(f) Cd(r) Cl Cl(f) Cl(r) CmPitch CmRoll CmYaw Cs Cs(f) Cs(r)\n"
        "100 0.045 0.020 0.025 0.310 0.160 0.150 -0.025 0.001 0.002 0.0 0.0 0.0\n",
        encoding="utf-8",
    )
    parsed = parse_openfoam_force_coeffs(dat)
    assert abs(parsed["cd"] - 0.045) < 1e-6
    assert abs(parsed["cl"] - 0.310) < 1e-6
    assert abs(parsed["cm_pitch"] - (-0.025)) < 1e-6


def test_kernel_25d_respects_has_winglet_and_omits_trailing_flap() -> None:
    """Macro origami manual must not emit winglet_folds when has_winglet=False and must omit trailing_l/r."""
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4),
        wing=ParametricWingSpec(has_winglet=False),
    )
    macro_steps, fold_steps = compile_macro_origami(cfg)
    macro_names = [s.name for s in macro_steps]
    assert "winglet_folds" not in macro_names
    step_names = [getattr(s, "name", "") for s in fold_steps]
    assert "trailing_l" not in step_names
    assert "trailing_r" not in step_names


def test_iss106_kernel25d_macro_order_matches_3d_compiler_and_a4_badges_all_fold_counts() -> None:
    """ISS-106: 2.5D macro step order and Page 2 manual numbers must match Page 1 A4 badges 1-to-1 for fc=3..6."""
    from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig, ParametricWingSpec
    from milcy.origami.adapter import OrigamiAdapter
    from tools._crease_style import build_dynamic_badge_map
    from tools.generate_printable_a4 import build_folding_instructions

    title_keywords = {
        "body": "センターライン",
        "corner": "機首斜め三角",
        "collar": "機首サイド襟",
        "nose_lock": "先端ロック",
        "nose_reinforce": "機首内側襟補強",
        "nose_tuck": "機首内側タック",
        "wing": "主翼",
        "winglet": "ウィングレット",
        "elevon": "エレボン",
        "elevon_gusset": "ガセット",
    }

    adapter = OrigamiAdapter()
    for has_wl in (True, False):
        for fc in (3, 4, 5, 6):
            cfg = ParametricOrigamiConfig(
                nose=ParametricNoseSpec(fold_count=fc),
                wing=ParametricWingSpec(has_winglet=has_wl),
            )
            cand = adapter.compile_candidate(cfg, candidate_id=f"iss106-fc{fc}-wl{int(has_wl)}")
            assert cand.raw_genome is not None
            macro_names = [m["name"] for m in cand.metadata["macro_steps"]]
            keel_idx = macro_names.index("body_keel_fold")
            wing_idx = macro_names.index("wing_folds")
            assert keel_idx < wing_idx
            if fc >= 5:
                assert macro_names.index("nose_reinforce_fold") < keel_idx
            if fc >= 6:
                assert macro_names.index("nose_tuck_fold") < keel_idx
                assert macro_names.index("nose_reinforce_fold") < macro_names.index("nose_tuck_fold")

            badge_map = build_dynamic_badge_map(cand.raw_genome.steps)
            manual_by_step = {inst["step"]: inst["title"] for inst in build_folding_instructions(cand.to_dict())}
            for key, badge in badge_map.items():
                assert badge in manual_by_step, f"fc={fc} wl={has_wl}: missing badge {badge} for {key}"
                assert (title_keywords[key] in manual_by_step[badge] or (key == "elevon" and "リフレックス" in manual_by_step[badge])), (
                    f"fc={fc} wl={has_wl}: badge {badge} ({key}) mapped to '{manual_by_step[badge]}'"
                )
