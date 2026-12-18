"""Regression and geometry tests for refactored A4 sheet pipeline and duplex printing."""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

import pytest

from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter
from tools._a4_geometry import (
    A4_HEIGHT_IN,
    A4_WIDTH_IN,
    back_keel_offset_u,
    prepare_a4_sheet,
    transform_creases_for_back_side,
    transform_point_for_back_side,
)
from tools.generate_a4_paper_figures import representative_strict_v2_config
from tools.generate_printable_a4 import (
    main as cli_main,
    render_a4_duplex_pdf,
    render_a4_max_fullsize_back_sheet,
    render_a4_max_fullsize_sheet,
    render_a4_printable_sheet,
)


def _asymmetric_test_config() -> ParametricOrigamiConfig:
    return ParametricOrigamiConfig(
        nose=ParametricNoseSpec(
            fold_count=6,
            taper_ratio=0.62,
            nose_length_ratio=0.32,
            nose_ballast_g=0.0,
            fold_angles_deg=(180.0, -180.0, 180.0, -180.0, 180.0, -180.0),
        ),
        keel=ParametricKeelSpec(
            keel_depth_ratio=0.08,
            has_lock_fold=True,
            lock_fold_angle_deg=180.0,
            keel_layers=4,
            crease_offset_u=0.54,
        ),
        wing=ParametricWingSpec(
            wingspan_ratio=0.60,
            dihedral_deg=4.0,
            elevon_left_deg=4.0,
            elevon_right_deg=-4.0,
            winglet_angle_deg=45.0,
            has_winglet=True,
        ),
        paper_gsm=80.0,
        grain_angle_deg=0.0,
    )


def _inspect_pdf_pages_and_mediabox(pdf_path: Path) -> tuple[int, list[tuple[float, float]]]:
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(pdf_path))
        sizes = [(float(p.mediabox.width), float(p.mediabox.height)) for p in reader.pages]
        return len(reader.pages), sizes
    except ImportError:
        raw = pdf_path.read_bytes()
        page_count = len(re.findall(rb"/Type\s*/Page\b", raw))
        boxes = [
            (float(m.group(3)) - float(m.group(1)), float(m.group(4)) - float(m.group(2)))
            for m in re.finditer(
                rb"/MediaBox\s*\[\s*([0-9.+-]+)\s+([0-9.+-]+)\s+([0-9.+-]+)\s+([0-9.+-]+)\s*\]",
                raw,
            )
        ]
        return page_count, boxes


def test_back_side_point_and_crease_transforms_are_exact_involutions() -> None:
    pt = (0.37, 0.81)
    long_pt = transform_point_for_back_side(pt, flip_edge="long")
    assert long_pt == pytest.approx((0.63, 0.81))
    assert transform_point_for_back_side(long_pt, flip_edge="long") == pytest.approx(pt)

    short_pt = transform_point_for_back_side(pt, flip_edge="short")
    assert short_pt == pytest.approx((0.37, 0.19))
    assert transform_point_for_back_side(short_pt, flip_edge="short") == pytest.approx(pt)

    with pytest.raises(ValueError, match="Unsupported flip_edge"):
        transform_point_for_back_side(pt, flip_edge="diagonal")


def test_asymmetric_keel_clip_and_duplex_polarity_inversion() -> None:
    cfg = _asymmetric_test_config()
    sheet = prepare_a4_sheet({"candidate_id": "asym_duplex", "config": cfg.to_dict()}, warn_strict_v2=False)

    assert sheet.keel_offset_u == pytest.approx(0.54)
    assert back_keel_offset_u(sheet.keel_offset_u, flip_edge="long") == pytest.approx(0.46)
    assert back_keel_offset_u(sheet.keel_offset_u, flip_edge="short") == pytest.approx(0.54)

    for seg in sheet.creases:
        lbl = seg.label.lower()
        if any(tok in lbl for tok in ("nose_reinforce", "nose_tuck", "nose_lock")):
            if lbl.endswith("_l"):
                assert seg.p0[0] <= 0.54 + 1.0e-9 and seg.p1[0] <= 0.54 + 1.0e-9
            elif lbl.endswith("_r"):
                assert seg.p0[0] >= 0.54 - 1.0e-9 and seg.p1[0] >= 0.54 - 1.0e-9

    for flip in ("long", "short"):
        back_creases = transform_creases_for_back_side(sheet.creases, flip_edge=flip)
        assert len(back_creases) == len(sheet.creases)
        for front, back in zip(sheet.creases, back_creases):
            assert back.label == front.label
            assert back.badge == front.badge
            assert back.is_mountain is (not front.is_mountain)
            assert back.p0 == pytest.approx(transform_point_for_back_side(front.p0, flip_edge=flip))
            assert back.p1 == pytest.approx(transform_point_for_back_side(front.p1, flip_edge=flip))

        roundtrip = transform_creases_for_back_side(back_creases, flip_edge=flip)
        for front, rt in zip(sheet.creases, roundtrip):
            assert rt.is_mountain is front.is_mountain
            assert rt.p0 == pytest.approx(front.p0)
            assert rt.p1 == pytest.approx(front.p1)


def test_single_strict_v2_warning_and_summary_unwrapping(tmp_path: Path) -> None:
    bad_cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.64, nose_length_ratio=0.28, nose_ballast_g=1.5),
        keel=ParametricKeelSpec(keel_depth_ratio=0.08),
        wing=ParametricWingSpec(wingspan_ratio=0.58, dihedral_deg=4.0, has_winglet=False),
        paper_gsm=80.0,
    )
    cand = OrigamiAdapter().compile_candidate(bad_cfg, candidate_id="warn_once_plane")
    summary_payload = {"top_results": [cand.to_dict()]}

    out_png = tmp_path / "sheet.png"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        render_a4_printable_sheet(summary_payload, out_png, include_manual_page=True, dpi=72, duplex=True)

    strict_warnings = [w for w in caught if "strict_v2" in str(w.message)]
    assert len(strict_warnings) == 1

    direct_full = tmp_path / "direct_full.png"
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        render_a4_max_fullsize_sheet(summary_payload, direct_full, dpi=72)
    assert direct_full.is_file() and direct_full.stat().st_size > 1_000


def test_duplex_pdf_has_two_exact_a4_pages_and_preserves_single_sided_default(tmp_path: Path) -> None:
    cfg = representative_strict_v2_config()
    cand = OrigamiAdapter().compile_candidate(cfg, candidate_id="rep_duplex_test")
    payload = cand.to_dict()

    single_out = tmp_path / "single.png"
    render_a4_printable_sheet(payload, single_out, include_manual_page=False, dpi=72)
    assert single_out.is_file()
    assert (tmp_path / "single_max_fullsize.png").is_file()
    assert not (tmp_path / "single_max_fullsize_back.png").exists()
    assert not (tmp_path / "single_duplex_a4.pdf").exists()

    pdf_out = tmp_path / "duplex.pdf"
    render_a4_duplex_pdf(payload, pdf_out, flip_edge="long", dpi=72)
    assert pdf_out.is_file() and pdf_out.read_bytes().startswith(b"%PDF-")

    n_pages, boxes = _inspect_pdf_pages_and_mediabox(pdf_out)
    assert n_pages == 2
    expected_w_pt = A4_WIDTH_IN * 72.0
    expected_h_pt = A4_HEIGHT_IN * 72.0
    for w_pt, h_pt in boxes:
        assert w_pt == pytest.approx(expected_w_pt, abs=0.2)
        assert h_pt == pytest.approx(expected_h_pt, abs=0.2)

    back_short = tmp_path / "back_short.png"
    render_a4_max_fullsize_back_sheet(payload, back_short, flip_edge="short", dpi=72)
    assert back_short.is_file() and back_short.stat().st_size > 1_000


def test_cli_duplex_flags_and_representative_no_winglet_manual(tmp_path: Path) -> None:
    cfg = representative_strict_v2_config()
    cand = OrigamiAdapter().compile_candidate(cfg, candidate_id="cli_duplex_plane")
    sheet = prepare_a4_sheet(cand.to_dict(), warn_strict_v2=False, compiled_candidate=cand)
    assert all("ウィングレット" not in step["title"] for step in sheet.instructions)

    json_path = tmp_path / "candidate.json"
    json_path.write_text(json.dumps(cand.to_dict(), ensure_ascii=False), encoding="utf-8")
    out_png = tmp_path / "cli_sheet.png"

    rc = cli_main(["--json", str(json_path), "--out", str(out_png), "--dpi", "72", "--duplex", "--flip-edge", "short"])
    assert rc == 0
    assert out_png.is_file()
    assert (tmp_path / "cli_sheet_max_fullsize.png").is_file()
    assert (tmp_path / "cli_sheet_max_fullsize_back.png").is_file()
    assert (tmp_path / "cli_sheet_duplex_a4.pdf").is_file()
    assert (tmp_path / "cli_sheet_manual.png").is_file()
