"""Regression & performance tests for Cluster 04 (T-10, T-11, T-12)."""

from __future__ import annotations

import time

import numpy as np

from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.mcts import MCTSOrigamiGenerator, _config_key
from milcy.search.mutation import mutate_parametric_config
from milcy.search.surrogate import RBFSurrogateModel, extract_config_features


def test_t10_mcts_leaf_memoization_avoids_duplicate_compiles() -> None:
    """T-10: MCTS must not recompile identical leaf configs on repeated visits."""
    adapter = OrigamiAdapter()
    compile_keys: list[tuple] = []
    orig_compile = adapter.compile_candidate

    def counting_compile(cfg: ParametricOrigamiConfig, *args, **kwargs):
        compile_keys.append(_config_key(cfg))
        return orig_compile(cfg, *args, **kwargs)

    adapter.compile_candidate = counting_compile  # type: ignore[method-assign]
    gen = MCTSOrigamiGenerator(adapter=adapter, seed=42)
    results = gen.search_valid_candidates(iterations=50, top_k=5)

    assert len(results) >= 1
    assert len(compile_keys) == len(set(compile_keys)), (
        f"Duplicate MCTS leaf compilations detected: total={len(compile_keys)}, unique={len(set(compile_keys))}"
    )

    # Determinism & exact parity across fresh runs
    gen2 = MCTSOrigamiGenerator(seed=42)
    results2 = gen2.search_valid_candidates(iterations=50, top_k=5)
    assert [_config_key(c.config) for c in results] == [_config_key(c.config) for c in results2]


def test_t10_surrogate_feasibility_caches_arrays_and_matches_exact() -> None:
    """T-10: predict_feasibility must cache _Xf_fit/_yf_fit and match exact NW formula."""
    import random

    rng = random.Random(42)
    model = RBFSurrogateModel(length_scale=0.65, noise_var=0.05, min_samples=12, max_samples=256)
    base = ParametricOrigamiConfig()
    for i in range(256):
        cfg = mutate_parametric_config(base, mutation_rate=0.7, rng=rng)
        model.observe(cfg, score=0.2 + 0.002 * i, feasible=(i % 4 != 0))

    pool = [mutate_parametric_config(base, mutation_rate=0.8, rng=rng) for _ in range(12)]
    p1 = model.predict_feasibility(pool)

    # Verify cached arrays exist and are reused without rebuilding on repeated calls
    assert hasattr(model, "_Xf_fit") and hasattr(model, "_yf_fit")
    assert model._Xf_fit.shape == (256, 14)
    assert model._yf_fit.shape == (256,)
    xf_ref = model._Xf_fit
    yf_ref = model._yf_fit

    t0 = time.perf_counter()
    for _ in range(200):
        p2 = model.predict_feasibility(pool)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert model._Xf_fit is xf_ref
    assert model._yf_fit is yf_ref
    assert np.array_equal(p1, p2)

    # Exact parity against direct Nadaraya-Watson computation
    xq = np.stack([extract_config_features(c, include_extended=True) for c in pool], axis=0)
    xf = np.stack(model._feas_xs, axis=0)
    yf = np.asarray(model._feas_ys, dtype=np.float64)
    w = model._kernel(xq, xf)
    expected = np.clip((0.4 + w @ yf) / np.maximum(0.6 + np.sum(w, axis=1), 1.0e-9), 0.0, 1.0)
    assert np.allclose(p1, expected, rtol=0.0, atol=1.0e-15)
    assert elapsed_ms < 2000.0

    # Verify observe() invalidates cache
    model.observe(pool[0], score=0.9, feasible=True)
    p3 = model.predict_feasibility(pool)
    assert model._Xf_fit is not xf_ref
    assert np.all(np.isfinite(p3))


def test_t11_openfoam_converged_rejects_monotonic_and_v_drift(tmp_path) -> None:
    """T-11: parse_openfoam_force_coeffs must reject tail peak-to-peak drift in Cd/Cl/Cm."""
    from milcy.cfd.openfoam_case import parse_openfoam_force_coeffs

    # 1) Monotonic Cd drift (0.050 -> 0.020, tail 0.0275 -> 0.0200, ptp=0.0075 > max(0.002, 0.05*0.0237))
    f_cd = tmp_path / "cd_drift.dat"
    lines = ["# Time Cd Cs Cl CmRoll CmPitch CmYaw\n"]
    for i in range(200):
        cd = 0.050 - 0.030 * (i / 199.0)
        lines.append(f"{i} {cd:.6f} 0.0 0.250000 0.0 -0.010000 0.0\n")
    f_cd.write_text("".join(lines), encoding="utf-8")
    res_cd = parse_openfoam_force_coeffs(f_cd, tail_fraction=0.25)
    assert res_cd["converged"] == 0.0

    # 2) Symmetric V-rebound in Cd (0.036 -> 0.024 -> 0.036)
    f_v = tmp_path / "cd_v.dat"
    lines_v = ["# Time Cd Cs Cl CmRoll CmPitch CmYaw\n"]
    for i in range(200):
        cd = 0.036 if i < 150 else (0.024 + 0.012 * abs(2.0 * ((i - 150) / 49.0) - 1.0))
        lines_v.append(f"{i} {cd:.6f} 0.0 0.250000 0.0 -0.010000 0.0\n")
    f_v.write_text("".join(lines_v), encoding="utf-8")
    res_v = parse_openfoam_force_coeffs(f_v, tail_fraction=0.25)
    assert res_v["converged"] == 0.0

    # 3) Monotonic Cm drift (+0.020 -> -0.045, tail ptp > 0.015)
    f_cm = tmp_path / "cm_drift.dat"
    lines_cm = ["# Time Cd Cs Cl CmRoll CmPitch CmYaw\n"]
    for i in range(200):
        cm = 0.020 - 0.065 * (i / 199.0)
        lines_cm.append(f"{i} 0.030000 0.0 0.250000 0.0 {cm:.6f} 0.0\n")
    f_cm.write_text("".join(lines_cm), encoding="utf-8")
    res_cm = parse_openfoam_force_coeffs(f_cm, tail_fraction=0.25)
    assert res_cm["converged"] == 0.0

    # 4) Truly converged case must still pass
    f_ok = tmp_path / "ok.dat"
    lines_ok = ["# Time Cd Cs Cl CmRoll CmPitch CmYaw\n"]
    for i in range(200):
        lines_ok.append(f"{i} {0.030 + 1e-5 * (i % 3):.6f} 0.0 {0.250 + 1e-4 * (i % 2):.6f} 0.0 -0.010000 0.0\n")
    f_ok.write_text("".join(lines_ok), encoding="utf-8")
    res_ok = parse_openfoam_force_coeffs(f_ok, tail_fraction=0.25)
    assert res_ok["converged"] == 1.0


def test_t11_fit_calibration_from_cfd_dataset_rejects_nonfinite() -> None:
    """T-11: fit_calibration_from_cfd_dataset must validate points like fit_parsimonious_cfd_calibration."""
    import pytest
    from milcy.cfd.calibration import CFDCalibrationPoint, fit_calibration_from_cfd_dataset

    pt_nan = CFDCalibrationPoint(
        alpha_deg=4.0,
        ar=1.0,
        vlm_cl=float("nan"),
        vlm_cd=0.025,
        vlm_cm=-0.01,
        cfd_cl=0.25,
        cfd_cd=0.030,
        cfd_cm=-0.012,
        candidate_id="bad", speed_mps=8.0,
    )
    pt_ok = CFDCalibrationPoint(
        alpha_deg=6.0,
        ar=1.0,
        vlm_cl=0.35,
        vlm_cd=0.030,
        vlm_cm=-0.015,
        cfd_cl=0.36,
        cfd_cd=0.034,
        cfd_cm=-0.018,
        candidate_id="ok", speed_mps=8.0,
    )
    with pytest.raises(ValueError, match="Non-finite calibration point field"):
        fit_calibration_from_cfd_dataset([pt_nan, pt_ok])


def test_t12_no_mcts_budget_parity_and_markdown_holm_cliffs_power_warning(tmp_path) -> None:
    """T-12 (S-01, S-03): no_mcts must not exceed total eval budget; Markdown must include Holm p, Cliff's delta, and power warning."""
    import tools.run_paper_benchmarks as rpb

    rep = rpb.run_paper_benchmarks(
        seeds=(42, 43),
        iterations=4,
        bootstrap_count=2,
        mcts_iterations=4,
        batch_size=2,
        duration_s=1.0,
        variants=("full_milcy", "no_mcts"),
        output_dir=tmp_path,
    )
    budget = 4 + 2
    for run in rep["runs"]["no_mcts"]:
        # Allow at most bootstrap overshoot if bootstrap itself exceeded budget, otherwise <= budget
        assert run["total_evaluations"] <= budget, (
            f"no_mcts exceeded total eval budget {budget}: got {run['total_evaluations']}"
        )

    md = (tmp_path / "paper_benchmarks.md").read_text(encoding="utf-8")
    assert "Holm" in md
    assert "Cliff" in md
    assert "p_min" in md or "underpowered" in md.lower() or "検出力" in md


def test_t12_refit_from_openfoam_report_rejects_geometry_mismatch(tmp_path) -> None:
    """T-12 (P-06): refit_from_openfoam_report must refuse pairing legacy ballast CFD with current 0g uncut VLM."""
    from pathlib import Path
    import pytest
    from tools.calibrate_from_openfoam import refit_from_openfoam_report

    repo_root = Path(__file__).resolve().parents[1]
    report_path = repo_root / "docs" / "data" / "openfoam_calibration_report.json"
    with pytest.raises(ValueError, match="Geometry mismatch"):
        refit_from_openfoam_report(
            report_path,
            output_report_path=tmp_path / "refit_out.json",
            write_config=False,
        )


def test_t12_tools_wire_ref_chord_and_span_into_parse_openfoam_force_coeffs() -> None:
    """T-12 (W-07): All 7 parse_openfoam_force_coeffs call sites in tools/ must pass ref_chord_m and ref_span_m."""
    import ast
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    tool_files = [
        repo_root / "tools" / "calibrate_from_openfoam.py",
        repo_root / "tools" / "run_openfoam_vv_suite.py",
        repo_root / "tools" / "verify_elites_with_cfd.py",
    ]
    call_count = 0
    for path in tool_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                if name == "parse_openfoam_force_coeffs":
                    call_count += 1
                    kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
                    assert "ref_chord_m" in kw_names, f"Missing ref_chord_m at {path.name}:{node.lineno}"
                    assert "ref_span_m" in kw_names, f"Missing ref_span_m at {path.name}:{node.lineno}"
    assert call_count == 7


def test_t12_docs_cv_parity_and_ssot_grid_ranges() -> None:
    """T-12 (P-05, W-04): PAPER_VERIFICATION_AND_LIMITATIONS.md must not claim k_folds=5 default and must disclose 0.8052 LOAO; guide docs must use SSOT grid ranges."""
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    paper_doc = (repo_root / "docs" / "PAPER_VERIFICATION_AND_LIMITATIONS.md").read_text(encoding="utf-8")
    assert "既定 `k_folds=5`" not in paper_doc
    assert "0.8052" in paper_doc or "0.805" in paper_doc

    for rel in (
        "docs/ARCHITECTURE_AND_ROADMAP.md",
        "docs/MILCY_PROJECT_GUIDE.md",
        "docs/MILCY_FOR_HIGH_SCHOOL.md",
    ):
        text = (repo_root / rel).read_text(encoding="utf-8")
        assert "[0.18, 0.34]" not in text, f"Legacy wing loading range remains in {rel}"
        assert "[0.18,0.34]" not in text, f"Legacy wing loading range remains in {rel}"
        assert "(0.18, 0.34)" not in text, f"Legacy wing loading range remains in {rel}"
        assert "0.18 〜 0.34" not in text, f"Legacy wing loading range remains in {rel}"
        assert "[0.75, 1.85]" not in text, f"Legacy AR range remains in {rel}"
        assert "[0.75,1.85]" not in text, f"Legacy AR range remains in {rel}"
        assert "(0.75, 1.85)" not in text, f"Legacy AR range remains in {rel}"
        assert "0.75 〜 1.85" not in text, f"Legacy AR range remains in {rel}"
