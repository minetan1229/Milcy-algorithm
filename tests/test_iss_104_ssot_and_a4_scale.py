"""Regression tests for ISS-104: 3D/2.5D SSOT crease alignment, A4 1:1 scale, and center_u propagation."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from typing import Any, List, Tuple

import pytest

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.domain import SHEET_LENGTH_M, SHEET_WIDTH_M
from milcy.origami.kernel_25d import compile_macro_origami, make_reflection_matrix, matvec3
from milcy.origami.layout import compute_origami_layout_params


@pytest.mark.parametrize("fold_count", [3, 4, 5, 6])
def test_ssot_macro_and_3d_compiler_creases_match_exactly(fold_count: int) -> None:
    """compile_macro_origami and ParametricOrigamiCompiler must share exact crease coordinates and angles."""
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=fold_count, taper_ratio=0.62, nose_length_ratio=0.35, nose_ballast_g=0.0),
        wing=ParametricWingSpec(wingspan_ratio=0.76, dihedral_deg=6.5, elevon_left_deg=1.2, elevon_right_deg=1.2),
    )
    macros, steps = compile_macro_origami(cfg)
    step_by_label = {s.label: s for s in steps}

    # Exact endpoint-to-endpoint match for bilateral left creases
    for macro_name, step_label in (
        ("nose_corner_folds", "corner_l"),
        ("nose_collar_folds", "collar_l"),
        ("nose_reinforce_fold", "nose_reinforce_l"),
        ("nose_tuck_fold", "nose_tuck_l"),
    ):
        matched = [m for m in macros if m.name == macro_name]
        if not matched:
            continue
        m = matched[0]
        st = step_by_label[step_label]
        assert math.isclose(m.line_p0[0], st.crease_line[0][0], abs_tol=1.0e-12)
        assert math.isclose(m.line_p0[1], st.crease_line[0][1], abs_tol=1.0e-12)
        assert math.isclose(m.line_p1[0], st.crease_line[1][0], abs_tol=1.0e-12)
        assert math.isclose(m.line_p1[1], st.crease_line[1][1], abs_tol=1.0e-12)

    # nose_lock_fold spans nose_lock_l[0] -> nose_lock_r[0] at exact tip_v
    lock_macros = [m for m in macros if m.name == "nose_lock_fold"]
    if fold_count >= 4:
        assert len(lock_macros) == 1
        m_lock = lock_macros[0]
        st_l = step_by_label["nose_lock_l"]
        st_r = step_by_label["nose_lock_r"]
        assert math.isclose(m_lock.line_p0[0], st_l.crease_line[0][0], abs_tol=1.0e-12)
        assert math.isclose(m_lock.line_p0[1], st_l.crease_line[0][1], abs_tol=1.0e-12)
        assert math.isclose(m_lock.line_p1[0], st_r.crease_line[0][0], abs_tol=1.0e-12)
        assert math.isclose(m_lock.line_p1[1], st_r.crease_line[0][1], abs_tol=1.0e-12)


def test_a4_page1_template_renders_at_true_1_to_1_scale(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Page 1 printable A4 sheet must map [0,1]x[0,1] 1:1 onto the full 210mm x 297mm A4 canvas."""
    mod_path = Path(__file__).resolve().parents[1] / "tools" / "generate_printable_a4.py"
    spec = importlib.util.spec_from_file_location("gen_a4_iss104", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    captured_page1: List[Tuple[Tuple[float, float], Tuple[float, float, float, float], Tuple[float, float], Tuple[float, float]]] = []
    orig_savefig = mod.plt.Figure.savefig

    def _spy_savefig(self: Any, fname: Any, *args: Any, **kwargs: Any) -> Any:
        if Path(str(fname)).name == "page1.png":
            ax = self.axes[0]
            captured_page1.append(
                (
                    (float(self.get_figwidth()), float(self.get_figheight())),
                    tuple(float(v) for v in ax.get_position().bounds),  # type: ignore[arg-type]
                    tuple(float(v) for v in ax.get_xlim()),  # type: ignore[arg-type]
                    tuple(float(v) for v in ax.get_ylim()),  # type: ignore[arg-type]
                )
            )
        return orig_savefig(self, fname, *args, **kwargs)

    monkeypatch.setattr(mod.plt.Figure, "savefig", _spy_savefig)

    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.62, nose_length_ratio=0.28),
        wing=ParametricWingSpec(wingspan_ratio=0.76, dihedral_deg=6.5),
    )
    cand = OrigamiAdapter().compile_candidate(cfg, candidate_id="iss104-a4")
    out_png = tmp_path / "page1.png"
    payload = {**cand.to_dict(), "benchmark": {}}
    mod.render_a4_printable_sheet(payload, out_png, include_manual_page=False, dpi=72)

    assert out_png.exists()
    assert len(captured_page1) == 1
    (fig_w, fig_h), bounds, xlim, ylim = captured_page1[0]
    assert math.isclose(fig_w * 25.4, 210.0, abs_tol=0.1)
    assert math.isclose(fig_h * 25.4, 297.0, abs_tol=0.1)
    assert bounds == pytest.approx((0.0, 0.0, 1.0, 1.0), abs=1.0e-9)
    assert xlim == pytest.approx((0.0, 1.0), abs=1.0e-9)
    assert ylim == pytest.approx((0.0, 1.0), abs=1.0e-9)


def test_asymmetric_keel_center_u_propagates_cleanly_to_corners_and_aero() -> None:
    """When keel_offset_u != 0.5, both upper corners must fold onto (keel_offset_u, eff_nose_v) and stay Tier-0 valid."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    polars = {}

    for u_off in (0.48, 0.50, 0.52):
        cfg = ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.62, nose_length_ratio=0.28, nose_ballast_g=0.0),
            keel=ParametricKeelSpec(keel_depth_ratio=0.10, crease_offset_u=u_off),
            wing=ParametricWingSpec(wingspan_ratio=0.76, dihedral_deg=6.5, elevon_left_deg=2.0, elevon_right_deg=2.0),
        )
        p = compute_origami_layout_params(cfg)
        m_l = make_reflection_matrix(
            p.crease_l[0],
            (p.crease_l[1][0] - p.crease_l[0][0], p.crease_l[1][1] - p.crease_l[0][1]),
            SHEET_WIDTH_M,
            SHEET_LENGTH_M,
        )
        m_r = make_reflection_matrix(
            p.crease_r[0],
            (p.crease_r[1][0] - p.crease_r[0][0], p.crease_r[1][1] - p.crease_r[0][1]),
            SHEET_WIDTH_M,
            SHEET_LENGTH_M,
        )
        land_l = matvec3(m_l, (0.0, 1.0, 1.0))[:2]
        land_r = matvec3(m_r, (1.0, 1.0, 1.0))[:2]
        assert math.isclose(land_l[0], u_off, abs_tol=1.0e-6)
        assert math.isclose(land_l[1], p.eff_nose_v, abs_tol=1.0e-6)
        assert math.isclose(land_r[0], u_off, abs_tol=1.0e-6)
        assert math.isclose(land_r[1], p.eff_nose_v, abs_tol=1.0e-6)

        cand = adapter.compile_candidate(cfg, candidate_id=f"iss104-u-{u_off}")
        assert cand.metadata["tier0_valid"] is True, f"u={u_off} failed: {cand.metadata['tier0_reasons']}"
        polars[u_off] = bench.build_polar(cand, speed_mps=8.0, n_span=10, n_chord=5)

    # Asymmetric keel produces exact mirror-opposite lateral moments for 0.48 vs 0.52 and zero at 0.50
    assert abs(polars[0.50].cl_roll0) < 1.0e-12
    assert abs(polars[0.50].cn_yaw0) < 1.0e-12
    assert math.isclose(polars[0.48].cl_roll0, -polars[0.52].cl_roll0, rel_tol=1.0e-6)
    assert math.isclose(polars[0.48].cn_yaw0, -polars[0.52].cn_yaw0, rel_tol=1.0e-6)
    assert polars[0.48].cl_roll0 * polars[0.52].cl_roll0 < 0.0
    assert polars[0.48].cn_yaw0 * polars[0.52].cn_yaw0 < 0.0
