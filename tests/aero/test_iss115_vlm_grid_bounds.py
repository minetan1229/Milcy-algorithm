from __future__ import annotations

import numpy as np

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.origami.adapter import OrigamiAdapter
from tools.calibrate_from_openfoam import _default_calibration_suite


def test_iss115_calibration_airframes_vlm_grid_discretization_bounds() -> None:
    """Verify VLM 8x4 -> 12x6 -> 16x8 -> 20x10 -> 24x12 discretization bounds across 7 calibration airframes."""
    suite = _default_calibration_suite()
    assert len(suite) == 7

    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark()
    alpha_rad = float(np.deg2rad(8.0))
    grids = [(8, 4), (12, 6), (16, 8), (20, 10), (24, 12)]

    metrics: dict[str, dict[str, dict[str, float]]] = {}
    for cid, cfg, _ in suite:
        cand = adapter.compile_candidate(cfg, candidate_id=cid)
        metrics[cid] = {}
        for ns, nc in grids:
            pol = bench.build_polar(cand, speed_mps=8.0, n_span=ns, n_chord=nc)
            cl = float(pol.cl0 + pol.cl_alpha * alpha_rad)
            cd = float(pol.cd0 + pol.induced_k * (cl ** 2))
            cm = float(pol.cm0 + pol.cm_alpha * alpha_rad)
            sm = float(pol.static_margin_norm)
            assert np.isfinite([cl, cd, cm, sm]).all()
            metrics[cid][f"{ns}x{nc}"] = {"CL": cl, "CD": cd, "Cm": cm, "SM": sm}

    def _max_abs_diff(g1: str, g2: str, key: str) -> float:
        return max(abs(metrics[cid][g1][key] - metrics[cid][g2][key]) for cid in metrics)

    # 8x4 -> 12x6 bounds
    assert _max_abs_diff("8x4", "12x6", "CL") < 0.015
    assert _max_abs_diff("8x4", "12x6", "CD") < 0.003
    assert _max_abs_diff("8x4", "12x6", "Cm") < 0.005
    assert _max_abs_diff("8x4", "12x6", "SM") < 0.035

    # 20x10 -> 24x12 asymptotic refinement tightens markedly relative to 8x4 -> 12x6
    assert _max_abs_diff("20x10", "24x12", "CL") < 0.005
    assert _max_abs_diff("20x10", "24x12", "CD") < 0.001
    assert _max_abs_diff("20x10", "24x12", "Cm") < 0.0015
    assert _max_abs_diff("20x10", "24x12", "SM") < 0.015
