"""Regression tests for ISS-07: strict <= 1e-12 parity for Pure Python dominance optimizations [PERF-02]..[PERF-09]."""

from __future__ import annotations

import math
from typing import Any, List

import numpy as np

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar, VLMSolver, extract_vlm_panels_from_faces
from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.genome import fold_genome
from milcy.origami.geometry_utils import area_weighted_centroid_3d


def test_iss07_perf02_symmetric_mirror_reuse_and_asymmetric_full_eval() -> None:
    """[PERF-02] Symmetric aircraft reuses +roll summary (4 flights); asymmetric executes all 5 flights."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu", perturbation_weight=0.25)

    sym_cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="perf02-sym")
    asym_cand = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(elevon_left_deg=4.0, elevon_right_deg=1.5)),
        candidate_id="perf02-asym",
    )

    counts: List[int] = []
    orig_sim = bench.sim.simulate_batch

    def _spy(*args: Any, **kwargs: Any) -> Any:
        polars_arg = kwargs["polars"] if "polars" in kwargs else args[0]
        counts.append(len(polars_arg))
        return orig_sim(*args, **kwargs)

    bench.sim.simulate_batch = _spy  # type: ignore[method-assign]
    r_sym = bench.evaluate_candidate(sym_cand)
    r_asym = bench.evaluate_candidate(asym_cand)

    assert r_sym.valid is True and r_asym.valid is True
    assert counts == [4, 5], f"Expected [4, 5] 6DoF slots for [sym, asym], got {counts}"

    # Verify mirror symmetry of +roll vs -roll on symmetric aircraft matches to <= 1e-12
    pol_sym = bench.build_polar(sym_cand, speed_mps=8.0)
    from dataclasses import replace

    p_pos = replace(pol_sym, cl_roll0=0.0035, cn_yaw0=0.0015)
    p_neg = replace(pol_sym, cl_roll0=-0.0035, cn_yaw0=-0.0015)
    g = sym_cand.geometry
    assert g is not None
    s_pos, s_neg = orig_sim(
        polars=[p_pos, p_neg],
        masses_kg=[g.mass_kg, g.mass_kg],
        launch_speeds_mps=[10.0, 10.0],
        launch_pitches_deg=[2.0, 2.0],
        launch_rolls_deg=[4.0, -4.0],
        duration_s=2.0,
        inertias_kg_m2=[g.inertia_kg_m2, g.inertia_kg_m2],
        inertia_products_kg_m2=[g.inertia_products_kg_m2, g.inertia_products_kg_m2],
    )
    assert abs(s_pos.flight_time_s - s_neg.flight_time_s) <= 1.0e-12
    assert abs(s_pos.distance_m - s_neg.distance_m) <= 1.0e-12
    assert abs(s_pos.max_ld_ratio - s_neg.max_ld_ratio) <= 1.0e-12
    assert abs(s_pos.stability - s_neg.stability) <= 1.0e-12


def test_iss07_perf03_scalar_fastpath_matches_vectorized_within_1e12() -> None:
    """[PERF-03] Early-dispatched CSE scalar 6DoF must match vectorized path to <= 1e-12."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    sim_scalar = LightweightFlight6DoF(device="cpu")
    sim_vec = LightweightFlight6DoF(device="cpu")
    sim_vec._SCALAR_FASTPATH_MAX_BATCH = 0  # force vectorized NumPy reference

    cands = [
        adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="p03-sym"),
        adapter.compile_candidate(
            ParametricOrigamiConfig(
                nose=ParametricNoseSpec(fold_count=5, nose_length_ratio=0.35),
                keel=ParametricKeelSpec(keel_depth_ratio=0.14, crease_offset_u=0.48),
                wing=ParametricWingSpec(elevon_left_deg=4.0, elevon_right_deg=1.5),
            ),
            candidate_id="p03-asym",
        ),
    ]
    polars: List[VLMPolar] = [bench.build_polar(c, speed_mps=8.0) for c in cands]
    masses = [c.geometry.mass_kg for c in cands if c.geometry is not None]
    inerts = [c.geometry.inertia_kg_m2 for c in cands if c.geometry is not None]
    prods = [c.geometry.inertia_products_kg_m2 for c in cands if c.geometry is not None]

    res_s = sim_scalar.simulate_batch(
        polars=polars,
        masses_kg=masses,
        launch_speeds_mps=[8.0, 10.0],
        launch_pitches_deg=[0.0, 2.0],
        launch_rolls_deg=[0.0, 4.0],
        duration_s=2.0,
        inertias_kg_m2=inerts,
        inertia_products_kg_m2=prods,
    )
    res_v = sim_vec.simulate_batch(
        polars=polars,
        masses_kg=masses,
        launch_speeds_mps=[8.0, 10.0],
        launch_pitches_deg=[0.0, 2.0],
        launch_rolls_deg=[0.0, 4.0],
        duration_s=2.0,
        inertias_kg_m2=inerts,
        inertia_products_kg_m2=prods,
    )
    for ss, sv in zip(res_s, res_v):
        assert ss.status == sv.status
        assert abs(ss.flight_time_s - sv.flight_time_s) <= 1.0e-12
        assert abs(ss.distance_m - sv.distance_m) <= 1.0e-12
        assert abs(ss.max_altitude_m - sv.max_altitude_m) <= 1.0e-12
        assert abs(ss.max_ld_ratio - sv.max_ld_ratio) <= 1.0e-12
        assert abs(ss.stability - sv.stability) <= 1.0e-12


def test_iss07_perf04_05_fold_genome_options_and_scalar_centroid_parity() -> None:
    """[PERF-04/05] fold_genome(compute_planform_area=False, compute_inertia=False) preserves faces/CG; scalar centroid exact."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="p04-test")
    assert cand.raw_genome is not None
    g_full = fold_genome(cand.raw_genome, paper_gsm=80.0, compute_planform_area=True, compute_inertia=True)
    g_fast = fold_genome(cand.raw_genome, paper_gsm=80.0, compute_planform_area=False, compute_inertia=False)

    assert len(g_full.faces) == len(g_fast.faces)
    assert g_full.layers.index == g_fast.layers.index
    assert all(abs(a - b) <= 1.0e-15 for a, b in zip(g_full.cg, g_fast.cg))
    assert abs(g_full.mass_kg - g_fast.mass_kg) <= 1.0e-15

    # Pure Python area_weighted_centroid_3d vs NumPy reference
    poly = [(0.0, 0.0, 0.0), (0.12, 0.01, 0.0), (0.10, 0.02, 0.08), (0.01, 0.005, 0.09)]
    c_opt, a_opt = area_weighted_centroid_3d(poly)
    pts = [np.asarray(p, dtype=np.float64) for p in poly]
    a_ref = 0.0
    m_ref = np.zeros(3, dtype=np.float64)
    for k in range(1, len(pts) - 1):
        ar = 0.5 * float(np.linalg.norm(np.cross(pts[k] - pts[0], pts[k + 1] - pts[0])))
        a_ref += ar
        m_ref += ar * ((pts[0] + pts[k] + pts[k + 1]) / 3.0)
    c_ref = m_ref / a_ref
    assert abs(a_opt - a_ref) <= 1.0e-15
    assert all(abs(c_opt[i] - float(c_ref[i])) <= 1.0e-15 for i in range(3))


def test_iss07_perf08_vlm_wake_specialized_aic_matches_generic_within_1e12() -> None:
    """[PERF-08] 2D specialized wake=(-1,0,0) AIC must match generic 3D tensor path to <= 1e-12."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="p08-vlm")
    folded = getattr(cand, "_folded_cache")[1]
    panels = extract_vlm_panels_from_faces(folded.faces, n_span=10, n_chord=4)
    solver = VLMSolver(device="cpu")

    aic_fast = solver._build_aic(panels, wake_dir=(-1.0, 0.0, 0.0))
    # Compute reference using generic 3D tensor helpers directly
    pts = np.stack([p.collocation for p in panels], axis=0)
    norms = np.stack([p.normal for p in panels], axis=0)
    a = np.stack([p.bound_a for p in panels], axis=0)
    b = np.stack([p.bound_b for p in panels], axis=0)
    v_b = solver._bound_vortex_tensor(pts, a, b, zero_diag=False)
    v_w = solver._trailing_wake_tensor(pts, a, b, wake_dir=(-1.0, 0.0, 0.0))
    aic_ref = np.sum((v_b + v_w) * norms[:, None, :], axis=-1)
    diag_scale = max(float(np.mean(np.abs(np.diag(aic_ref)))), 1.0e-12)
    aic_ref = aic_ref - np.eye(len(panels)) * (solver.tikhonov_reg * diag_scale)

    max_err = float(np.max(np.abs(aic_fast - aic_ref)))
    assert math.isfinite(max_err) and max_err <= 1.0e-12, f"VLM AIC parity diff={max_err:.3e}"
