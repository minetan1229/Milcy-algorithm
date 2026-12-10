"""Unit test coverage for Audit 2026 T009: previously untested public APIs."""

from __future__ import annotations

import math

import numpy as np

from milcy.aero.aero_model import induced_k_effective
from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.vlm import VLMPanel, VLMSolver
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.compiler import gallivan_min_fold_length_m
from milcy.origami.geometry_utils import origami_to_frd_inertia
from milcy.search.grid import MAPElitesGridArchive


def test_t009_solve_alphas_batch_empty_and_multi_alpha() -> None:
    solver = VLMSolver()
    c, b = 0.2, 0.3
    panels = [
        VLMPanel(
            bound_a=np.array([0.75 * c, 0.0, -0.5 * b], dtype=float),
            bound_b=np.array([0.75 * c, 0.0, 0.5 * b], dtype=float),
            collocation=np.array([0.25 * c, 0.0, 0.0], dtype=float),
            normal=np.array([0.0, 1.0, 0.0], dtype=float),
            area=c * b,
            chord=c,
        )
    ]
    empty = solver.solve_alphas_batch(panels, None, [], 8.0, (0.1, 0.0, 0.0), c * b, c, b)
    assert empty == ([], [], [], [], [])

    alphas = [-4.0, 0.0, 4.0, 8.0]
    cls, cdis, cms, rolls, yaws = solver.solve_alphas_batch(
        panels, None, alphas, 8.0, (0.1, 0.0, 0.0), c * b, c, b
    )
    assert len(cls) == 4
    # Lift must increase monotonically with alpha; induced drag must be strictly positive for alpha != 0
    assert cls[0] < cls[1] < cls[2] < cls[3]
    assert cdis[0] > 0.0 and cdis[2] > 0.0 and cdis[3] > 0.0
    for idx, a_deg in enumerate(alphas):
        s_cl, s_cdi, s_cm, s_r, s_y = solver.solve_alpha(
            panels, None, a_deg, 8.0, (0.1, 0.0, 0.0), c * b, c, b
        )
        assert abs(cls[idx] - s_cl) <= 1e-15
        assert abs(cdis[idx] - s_cdi) <= 1e-15
        assert abs(cms[idx] - s_cm) <= 1e-15
        assert abs(rolls[idx] - s_r) <= 1e-15
        assert abs(yaws[idx] - s_y) <= 1e-15


def test_t009_induced_k_effective_formula_and_clamps() -> None:
    # Exact analytical formula inside bounds
    k_val = induced_k_effective(ar=1.2, oswald_efficiency_cap=0.80, e_vlm=0.90)
    assert math.isclose(k_val, 1.0 / (math.pi * 0.80 * 0.90 * 1.2), rel_tol=0.0, abs_tol=1e-15)
    # Upper and lower clamping on e_cap [0.45, 0.95], e_vlm [0.35, 1.15], AR floor 0.2
    assert math.isclose(
        induced_k_effective(ar=0.05, oswald_efficiency_cap=0.1, e_vlm=0.1),
        1.0 / (math.pi * 0.45 * 0.35 * 0.2),
        rel_tol=1e-15,
    )
    assert math.isclose(
        induced_k_effective(ar=2.0, oswald_efficiency_cap=5.0, e_vlm=5.0),
        1.0 / (math.pi * 0.95 * 1.15 * 2.0),
        rel_tol=1e-15,
    )
    assert math.isnan(induced_k_effective(1.0, float("nan"), 0.9))


def test_t009_origami_to_frd_inertia_rotation_and_floor() -> None:
    # Origami (x=fwd, y=up, z=right) -> FRD (x=fwd, y=right, z=down)
    # R = [[1,0,0],[0,0,1],[0,-1,0]] => I_xx' = I_xx, I_yy' = I_zz, I_zz' = I_yy
    # I_xy' = I_xz, I_xz' = -I_xy, I_yz' = -I_yz
    tensor = [
        [2.0e-5, 1.0e-6, 3.0e-6],
        [1.0e-6, 5.0e-5, 4.0e-6],
        [3.0e-6, 4.0e-6, 8.0e-5],
    ]
    out = origami_to_frd_inertia(tensor)
    assert math.isclose(out["roll_inertia_kgm2"], 2.0e-5, rel_tol=1e-15)
    assert math.isclose(out["pitch_inertia_kgm2"], 8.0e-5, rel_tol=1e-15)
    assert math.isclose(out["yaw_inertia_kgm2"], 5.0e-5, rel_tol=1e-15)
    assert math.isclose(out["inertia_xy_kgm2"], 3.0e-6, rel_tol=1e-15)
    assert math.isclose(out["inertia_xz_kgm2"], -1.0e-6, rel_tol=1e-15)
    assert math.isclose(out["inertia_yz_kgm2"], -4.0e-6, rel_tol=1e-15)

    # Zero tensor enforces positive 1e-12 diagonal floor
    zero_out = origami_to_frd_inertia([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    assert zero_out["roll_inertia_kgm2"] == 1.0e-12
    assert zero_out["pitch_inertia_kgm2"] == 1.0e-12
    assert zero_out["yaw_inertia_kgm2"] == 1.0e-12


def test_t009_purge_invalid_elites_expels_corrupted_cells() -> None:
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=1.5, device="cpu", perturbation_weight=0.25)
    archive = MAPElitesGridArchive()

    c1 = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="purge-valid")
    bench.evaluate_candidate(c1)
    assert archive.add_candidate(c1)
    assert len(archive.cells) == 1
    assert archive.purge_invalid_elites() == 0
    assert len(archive.cells) == 1

    # Invalidate stored elite in-place and confirm purge_invalid_elites removes it + curiosity
    bin_idx = next(iter(archive.cells.keys()))
    archive.record_parent_outcome(bin_idx, succeeded=True)
    assert bin_idx in archive.curiosity
    c1.metadata["tier0_valid"] = False
    purged = archive.purge_invalid_elites()
    assert purged == 1
    assert len(archive.cells) == 0
    assert bin_idx not in archive.curiosity


def test_t009_gallivan_min_fold_length_m_exact_formula() -> None:
    assert gallivan_min_fold_length_m(1.0e-4, 0) == 0.0
    assert gallivan_min_fold_length_m(1.0e-4, -3) == 0.0
    t = 1.0e-4
    prev = 0.0
    for n in range(1, 7):
        expected = (math.pi * t / 6.0) * ((2**n) + 4.0) * ((2**n) - 1.0)
        got = gallivan_min_fold_length_m(t, n)
        assert math.isclose(got, expected, rel_tol=0.0, abs_tol=1e-15)
        assert got > prev
        prev = got
    # Thickness floor 1e-6 m
    assert math.isclose(
        gallivan_min_fold_length_m(0.0, 2),
        (math.pi * 1.0e-6 / 6.0) * 8.0 * 3.0,
        rel_tol=1e-15,
    )
