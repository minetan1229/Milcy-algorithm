"""Regression tests for Issue #177: 3D AIC rotational damping & tailless unsteady pitch lag."""

from __future__ import annotations

import math

import pytest

from milcy.aero.vlm import VLMSolver
from milcy.cfd.calibration import CFDCalibrationProfile, calibrate_pitch_damping_from_forced_oscillation
from milcy.interfaces import ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.genome import fold_genome


def _eval(cfg: ParametricOrigamiConfig, damping_model: str = "vlm_3d", speed_mps: float = 8.0):
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(cfg, candidate_id="iss177-test", include_macro=False)
    folded = fold_genome(cand.raw_genome)
    g = cand.geometry
    solver = VLMSolver(damping_model=damping_model)
    return solver.evaluate_mesh(
        faces=folded.faces,
        cg_m=g.cg_m,
        ref_area_m2=g.planform_area_m2 or g.wing_area_m2,
        ref_chord_m=g.chord_m,
        ref_span_m=g.wingspan_m,
        speed_mps=speed_mps,
    )


def test_iss177_3d_vlm_damping_signs_tailless_ratio_and_speed_invariance() -> None:
    cfg = ParametricOrigamiConfig()
    p8 = _eval(cfg, damping_model="vlm_3d", speed_mps=8.0)
    p12 = _eval(cfg, damping_model="vlm_3d", speed_mps=12.0)
    assert p8.valid and p12.valid
    # Restoring damping derivatives must be strictly negative
    assert -1.5 <= p8.cm_q < -0.05
    assert -0.80 <= p8.cl_p < -0.02
    assert p8.cm_alpha_dot < 0.0
    # Potential-flow apparent-mass cm_alpha_dot is finite, speed-invariant, and distinct from tailed 0.35 * cm_q
    assert math.isclose(p8.cm_alpha_dot, p12.cm_alpha_dot, rel_tol=1e-9)
    assert abs(p8.cm_alpha_dot - 0.35 * p8.cm_q) > 1.0e-3
    # Non-dimensional rotational derivatives must be speed-invariant in potential VLM
    assert math.isclose(p8.cm_q, p12.cm_q, rel_tol=1e-9)
    assert math.isclose(p8.cl_p, p12.cl_p, rel_tol=1e-9)
    assert math.isclose(p8.cm_alpha_dot, p12.cm_alpha_dot, rel_tol=1e-9)


def test_iss177_3d_vlm_damping_responds_to_winglet_and_rejects_invalid_model() -> None:
    p_flat = _eval(ParametricOrigamiConfig(wing=ParametricWingSpec(has_winglet=False)), damping_model="vlm_3d")
    p_wl = _eval(ParametricOrigamiConfig(wing=ParametricWingSpec(has_winglet=True, winglet_angle_deg=90.0)), damping_model="vlm_3d")
    assert p_flat.valid and p_wl.valid
    assert p_wl.cl_p < 0.0 and p_wl.cm_q < 0.0
    with pytest.raises(ValueError, match="Unsupported damping_model"):
        VLMSolver(damping_model="invalid_model")


def test_iss177_forced_oscillation_calibration_bridge() -> None:
    prof = CFDCalibrationProfile(cm_q_base=-0.95)
    updated = calibrate_pitch_damping_from_forced_oscillation(prof, cfd_cmq_total=-0.42, vlm_cmq_total=-0.35)
    assert math.isclose(updated.cm_q_base, -0.95 * (0.42 / 0.35), rel_tol=1e-9)
    with pytest.raises(ValueError):
        calibrate_pitch_damping_from_forced_oscillation(prof, cfd_cmq_total=+0.10, vlm_cmq_total=-0.35)


def test_iss177_rectangular_wing_analytical_benchmarks() -> None:
    from milcy.origami.genome import FoldedFace

    cal = CFDCalibrationProfile(low_ar_cl_alpha_blend=0.0, cm_q_base=-0.95, cl_p_base=-0.50)
    solver = VLMSolver(calibration=cal, damping_model="vlm_3d")

    def _rect(ar: float):
        c = 0.20
        b = ar * c
        s = b * c
        pts = [(+c / 2, 0.0, -b / 2), (+c / 2, 0.0, +b / 2), (-c / 2, 0.0, +b / 2), (-c / 2, 0.0, -b / 2)]
        face = FoldedFace(
            fid=0, poly3d=pts, normal=(0.0, 1.0, 0.0), front=True, level=0,
            group="wing", role="wing", parent=-1, centroid3d=(0.0, 0.0, 0.0), area_m2=s, links=(),
        )
        return solver.evaluate_mesh(faces=[face], cg_m=(0.25 * c, 0.0, 0.0), ref_area_m2=s, ref_chord_m=c, ref_span_m=b, speed_mps=10.0)

    r1, r10 = _rect(1.0), _rect(10.0)
    # High-AR rectangular wing about c/4 approaches 2D thin-airfoil cm_q -> -pi/4 (-0.785) and NACA TN 1581 cl_p ~ -0.67
    assert -0.82 < r10.cm_q < -0.65
    assert -0.75 < r10.cl_p < -0.55
    # Low-AR (AR=1) rectangular wing has much weaker roll damping than high-AR (NACA TN 1581 ~ -0.12)
    assert -0.18 < r1.cl_p < -0.08
    assert abs(r1.cl_p) < 0.30 * abs(r10.cl_p)
    # Apparent-mass cm_alpha_dot about c/4 approaches -pi/4 * AR/sqrt(AR^2+4)
    assert math.isclose(r1.cm_alpha_dot, -math.pi / 4.0 * (1.0 / math.sqrt(5.0)), rel_tol=0.08)


def test_iss177_openfoam_forced_pitch_amplitude_units_esi_vs_of12(tmp_path) -> None:
    """ESI oscillatingRotatingMotion expects degrees (applies degToRad internally); Foundation-12 expects radians."""
    from milcy.cfd.openfoam_case import generate_openfoam_case

    stl = tmp_path / "dummy.stl"
    stl.write_text(
        "solid s\nfacet normal 0 1 0\nouter loop\nvertex 0 0 0\nvertex 0.1 0 0\nvertex 0 0 0.1\nendloop\nendfacet\nendsolid s\n",
        encoding="utf-8",
    )
    c_esi = generate_openfoam_case(
        stl, tmp_path / "esi_case", solver="pimpleFoam", forced_pitch_amplitude_deg=2.0, openfoam_flavor="esi"
    )
    c_of12 = generate_openfoam_case(
        stl, tmp_path / "of12_case", solver="pimpleFoam", forced_pitch_amplitude_deg=2.0, openfoam_flavor="foundation12"
    )
    dmd_esi = (c_esi / "constant" / "dynamicMeshDict").read_text(encoding="utf-8")
    dmd_of12 = (c_of12 / "constant" / "dynamicMeshDict").read_text(encoding="utf-8")
    assert "amplitude   (0 0 2.00000000);" in dmd_esi
    assert f"amplitude   (0 0 {math.radians(2.0):.8f});" in dmd_of12


def test_iss177_reconcile_iss87_forced_pitch_and_calibrate_vlm3d() -> None:
    """Reconciling Issue #87 Comment #11 ESI v2606 output recovers physical negative damping and calibrates vlm_3d."""
    from milcy.aero.benchmark import DeterministicFlightBenchmark
    from milcy.cfd.calibration import (
        calibrate_pitch_damping_from_forced_oscillation,
        load_calibration_profile,
        reconcile_esi_forced_pitch_result,
    )
    from milcy.interfaces import ParametricOrigamiConfig
    from milcy.origami.adapter import OrigamiAdapter

    rec = reconcile_esi_forced_pitch_result(0.001790, 0.006897)
    assert math.isclose(rec["cm_alpha_per_rad"], -0.10255944, rel_tol=1.0e-4)
    assert math.isclose(rec["cm_q_plus_cm_alpha_dot"], -0.39516899, rel_tol=1.0e-4)

    bench = DeterministicFlightBenchmark(device="cpu", damping_model="vlm_3d")
    assert bench.vlm.damping_model == "vlm_3d"
    cand = OrigamiAdapter().compile_candidate(ParametricOrigamiConfig(), candidate_id="iss177_bench", include_macro=False)
    pol = bench.build_polar(cand, speed_mps=8.0)
    vlm_total = pol.cm_q + pol.cm_alpha_dot
    assert vlm_total < -0.10

    cal_new = calibrate_pitch_damping_from_forced_oscillation(
        load_calibration_profile(),
        cfd_cmq_total=rec["cm_q_plus_cm_alpha_dot"],
        vlm_cmq_total=vlm_total,
    )
    assert -2.0 <= cal_new.cm_q_base <= -0.20


def test_iss177_eval_forced_pitch_cli_esi_radian_bug_and_sign_flag(tmp_path, capsys) -> None:
    """CLI --body-frame-sign 1.0 --esi-radian-amplitude-bug recovers true derivatives from legacy ESI logs."""
    import json
    import numpy as np
    from tools.eval_forced_pitch_cmq import main as forced_pitch_main

    true_cma = -0.1026
    true_cmq = -0.3952
    freq_hz = 2.0
    speed_mps = 8.0
    chord_m = 0.27
    omega = 2.0 * math.pi * freq_hz
    k_red = omega * chord_m / (2.0 * speed_mps)
    # Simulate legacy ESI run where 2.0 deg was passed in radians (0.0349 rad) and OpenFOAM applied degToRad() again
    actual_amp_rad = math.radians(math.radians(2.0))
    t = np.linspace(0.0, 1.5, 451)
    cm_of = -0.005 + true_cma * actual_amp_rad * np.sin(omega * t) + true_cmq * (actual_amp_rad * k_red) * np.cos(omega * t)
    dat = tmp_path / "coefficient.dat"
    lines = ["# Time Cd Cl CmPitch"] + [f"{ti:.6f} 0.03 0.15 {cmi:.10f}" for ti, cmi in zip(t, cm_of)]
    dat.write_text("\n".join(lines) + "\n", encoding="utf-8")

    rc = forced_pitch_main([
        "identify-cmq",
        "--coeff-dat", str(dat),
        "--pitch-amp-deg", "2.0",
        "--pitch-freq-hz", str(freq_hz),
        "--speed", str(speed_mps),
        "--ref-chord", str(chord_m),
        "--body-frame-sign", "1.0",
        "--esi-radian-amplitude-bug",
    ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert math.isclose(out["cm_alpha_per_rad"], true_cma, abs_tol=1.0e-4)
    assert math.isclose(out["cm_q_plus_cm_alpha_dot"], true_cmq, abs_tol=1.0e-4)

def test_iss177_default_damping_model_is_vlm_3d_with_forced_pitch_calibration() -> None:
    """Default VLMSolver and DeterministicFlightBenchmark use vlm_3d with Issue #87 forced-pitch calibrated cm_q_base."""
    from milcy.aero.benchmark import DeterministicFlightBenchmark
    from milcy.aero.vlm import VLMSolver
    from milcy.cfd.calibration import load_calibration_profile

    solver = VLMSolver(device="cpu")
    bench = DeterministicFlightBenchmark(device="cpu")
    assert solver.damping_model == "vlm_3d"
    assert bench.vlm.damping_model == "vlm_3d"
    cal = load_calibration_profile()
    assert -0.75 < cal.cm_q_base < -0.68
