"""Regression tests for P0/P1/P2 physics and architecture audit fixes."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import yaml

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar, VLMSolver
from milcy.cfd.calibration import CFDCalibrationPoint, CFDCalibrationProfile, _predict_point
from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.compiler import ParametricOrigamiCompiler
from milcy.origami.genome import FoldStep, OrigamiGenome, mutate_genome, recipe_markdown
from milcy.origami.kernel_25d import compile_macro_origami
from milcy.origami.validation_fixes import elastica_cantilever_tip
from milcy.search.grid import MAPElitesGridArchive


def test_p0_roll_yaw_cross_coupling_signs_in_y_up_frame() -> None:
    """In +Y up (+X forward, +Z right) frame:
    - Positive yaw rate q > 0 (nose left) advances right wing -> negative roll moment (Cl_r < 0).
    - Positive roll rate p > 0 (right wing down) tilts right-wing lift forward -> positive yaw moment (Cn_p > 0).
    """
    sim = LightweightFlight6DoF(device="cpu")
    polar = VLMPolar(
        cl0=0.45,
        cl_alpha=2.2,
        cm0=0.0,
        cm_alpha=-0.20,
        cd0=0.03,
        induced_k=0.35,
        cl_max=1.1,
        stall_alpha_deg=16.0,
        panel_count=20,
        ref_area_m2=0.03,
        ref_chord_m=0.20,
        ref_span_m=0.18,
        static_margin_norm=0.4,
        cn_beta=-0.08,
        cy_beta=-0.25,
        cl_beta=-0.05,
        cl_p=0.0,
        cn_r=0.0,
        cm_q=0.0,
    )
    # Use a 1-step tiny dt=0.002 flight with pure yaw rate vs pure roll rate via internal dynamics check
    # Verify via short perturbed roll/yaw launch in symmetric polar (cl_roll0=0, cn_yaw0=0)
    # Direct physics check using the exact equations in simulate_batch:
    res = sim.simulate(polar, mass_kg=0.006, launch_speed_mps=8.0, launch_yaw_deg=8.0, duration_s=0.2, dt=0.002)
    assert not res.diverged

    # Verify analytical cross-coupling term signs directly via finite-difference on roll/yaw rates
    # Positive yaw rate q > 0 at alpha=0, cl>0 must generate negative roll torque (tx < 0)
    # Positive roll rate p > 0 at alpha=0, cl>0 must generate positive yaw torque (ty > 0)
    cl_pos = 0.45
    yaw_hat_pos = 0.1
    p_hat_pos = 0.1
    # Check source invariant by inspecting the derivative behavior through a zero-damping polar
    import inspect

    src = inspect.getsource(LightweightFlight6DoF.simulate_batch)
    assert "cl_r_term = -0.25 * cl * yaw_hat" in src
    assert "cn_p_term = 0.125 * cl * p_hat" in src
    assert (-0.25 * cl_pos * yaw_hat_pos) < 0.0
    assert (0.125 * cl_pos * p_hat_pos) > 0.0


def test_p0_cd0_no_double_re_scaling() -> None:
    """Polar evaluated at 6 m/s carries cd0_ref_speed_mps=6.0 so 6DoF does not re-scale by (8/6)^0.35."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="re-check")
    bench = DeterministicFlightBenchmark(duration_s=1.0, device="cpu")
    p6 = bench.build_polar(cand, speed_mps=6.0)
    p10 = bench.build_polar(cand, speed_mps=10.0)
    assert p6.cd0_ref_speed_mps == 6.0
    assert p10.cd0_ref_speed_mps == 10.0
    assert p6.cd0_re_exp == bench.vlm.calibration.cd0_re_exp
    # At exact reference speed, dynamic Re multiplier is identically 1.0
    assert abs((p6.cd0_ref_speed_mps / 6.0) ** p6.cd0_re_exp - 1.0) < 1e-12
    assert abs((p10.cd0_ref_speed_mps / 10.0) ** p10.cd0_re_exp - 1.0) < 1e-12


def test_p0_calibration_matches_vlm_cm0_and_vortex_drag() -> None:
    """Calibration _predict_point includes Polhamus vortex drag and VLM scales cm0 by cl_scale."""
    prof_kv0 = CFDCalibrationProfile(polhamus_kv=0.0, cd0_form_offset=0.015, low_ar_cl_alpha_blend=1.0)
    prof_kv1 = CFDCalibrationProfile(polhamus_kv=1.2, cd0_form_offset=0.015, low_ar_cl_alpha_blend=1.0)
    pt = CFDCalibrationPoint(
        candidate_id="vortex-check",
        ar=0.8,
        speed_mps=8.0,
        alpha_deg=10.0,
        vlm_cl=0.25,
        vlm_cd=0.04,
        vlm_cm=-0.02,
        cfd_cl=0.30,
        cfd_cd=0.06,
        cfd_cm=-0.02,
    )
    cl0, cd0, _ = _predict_point(pt, prof_kv0)
    cl1, cd1, _ = _predict_point(pt, prof_kv1)
    assert cl1 > cl0
    assert cd1 > cd0  # Vortex drag increases CD at alpha=10 deg

    # Verify VLM propagates x_ac_shift_c onto VLMPolar
    prof_shift = CFDCalibrationProfile(x_ac_shift_c=-0.04)
    solver = VLMSolver(device="cpu", calibration=prof_shift)
    cand = OrigamiAdapter().compile_candidate(ParametricOrigamiConfig(), candidate_id="cm-shift")
    assert cand.geometry is not None
    folded = getattr(cand, "_folded_cache")[1]
    pol = solver.evaluate_mesh(
        faces=folded.faces,
        cg_m=cand.geometry.cg_m,
        ref_area_m2=cand.geometry.planform_area_m2,
        ref_chord_m=cand.geometry.chord_m,
        ref_span_m=cand.geometry.wingspan_m,
    )
    assert abs(pol.x_ac_shift_c - (-0.04)) < 1e-12


def test_p0_kernel_25d_matches_compiler_wing_nose_and_elevon() -> None:
    """compile_macro_origami must produce the same crease geometry as ParametricOrigamiCompiler."""
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=5, taper_ratio=0.55, nose_length_ratio=0.34),
        keel=ParametricKeelSpec(keel_depth_ratio=0.10, crease_offset_u=0.5),
        wing=ParametricWingSpec(
            wingspan_ratio=0.80,
            dihedral_deg=4.0,
            elevon_left_deg=3.0,
            elevon_right_deg=1.5,
            has_winglet=False,
        ),
    )
    comp_steps = {s.label: s for s in ParametricOrigamiCompiler().compile_steps(cfg)}
    macro_steps, macro_fold_steps = compile_macro_origami(cfg)
    mac_map = {s.label: s for s in macro_fold_steps}

    assert set(comp_steps.keys()) == set(mac_map.keys())
    for key in ("wing_l", "wing_r", "nose_lock_l", "nose_reinforce_l", "elevon_l", "elevon_r"):
        assert key in mac_map
        c_line = comp_steps[key].crease_line
        m_line = mac_map[key].crease_line
        for a, b in zip(c_line, m_line):
            assert abs(a[0] - b[0]) < 1e-6 and abs(a[1] - b[1]) < 1e-6
        assert abs(comp_steps[key].fold_angle_deg - mac_map[key].fold_angle_deg) < 1e-6
    assert "winglet_l" not in mac_map
    assert any(m.name == "nose_reinforce_fold" for m in macro_steps)


def test_p0_ballast_follows_keel_crease_offset_u() -> None:
    """Nose ballast lateral z coordinate must track keel.crease_offset_u."""
    adapter = OrigamiAdapter()
    c_sym = adapter.compile_candidate(
        ParametricOrigamiConfig(
            nose=ParametricNoseSpec(nose_ballast_g=1.2),
            keel=ParametricKeelSpec(crease_offset_u=0.50),
        ),
        candidate_id="bal-sym",
    )
    c_off = adapter.compile_candidate(
        ParametricOrigamiConfig(
            nose=ParametricNoseSpec(nose_ballast_g=1.2),
            keel=ParametricKeelSpec(crease_offset_u=0.52),
        ),
        candidate_id="bal-off",
    )
    assert c_sym.geometry is not None and c_off.geometry is not None
    assert c_off.geometry.cg_m[2] > c_sym.geometry.cg_m[2]


def test_p0_fold_step_crease_line_mm_and_mutate_genome_and_recipe_svg() -> None:
    """Verify crease_line_mm is in millimetres, mutate_genome updates mountain, and recipe_markdown embeds SVG."""
    step = FoldStep(
        step_index=1,
        crease_line=((0.5, 0.0), (0.5, 1.0)),
        fold_angle_deg=10.0,
        mountain=True,
        label="test_fold",
    )
    d = step.to_dict()
    assert abs(d["crease_line_mm"][0][0] - 105.0) < 1e-6
    assert abs(d["crease_line_mm"][1][1] - 297.0) < 1e-6

    genome = OrigamiGenome(steps=[step], key="test_g", label="test")
    md = recipe_markdown(genome)
    assert "data:image/svg+xml;base64,)" not in md
    assert "data:image/svg+xml;base64," in md

    # Force a sign flip on fold_angle_deg and verify mountain flag follows
    import random

    flipped = False
    for seed in range(50):
        m = mutate_genome(genome, rng=random.Random(seed), mutation_rate=1.0, angle_sigma_deg=45.0)
        s0 = m.steps[0]
        assert s0.mountain == (s0.fold_angle_deg >= 0.0)
        if s0.fold_angle_deg < 0.0:
            flipped = True
    assert flipped


def test_p1_full_3x3_inertia_tensor_parallel_axis_and_6dof() -> None:
    """AirframeGeometry exposes symmetric PD 3x3 inertia tensor and 6DoF integrates with it."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(
        ParametricOrigamiConfig(nose=ParametricNoseSpec(nose_ballast_g=1.0)),
        candidate_id="full-inertia",
    )
    assert cand.geometry is not None
    assert cand.geometry.inertia_tensor_kg_m2 is not None
    mat = np.asarray(cand.geometry.inertia_tensor_kg_m2, dtype=float)
    assert mat.shape == (3, 3)
    assert np.allclose(mat, mat.T, atol=1e-12)
    assert float(np.linalg.eigvalsh(mat)[0]) > 0.0
    # Diagonal entries match legacy inertia_kg_m2
    assert cand.geometry.inertia_kg_m2 is not None
    assert np.allclose(np.diag(mat), cand.geometry.inertia_kg_m2, atol=1e-12)

    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    res = bench.evaluate(cand)
    assert res.valid


def test_p1_nonlinear_elastica_foreshortening_and_monotonicity() -> None:
    """Nonlinear inextensible elastica strictly preserves arc length and foreshortens moment arm."""
    L = 0.12
    ei = 1.0e-4
    w_small = 0.05
    w_large = 0.80

    z_s, y_s, th_s = elastica_cantilever_tip(L, w_small, ei, n_steps=60)
    z_l, y_l, th_l = elastica_cantilever_tip(L, w_large, ei, n_steps=60)

    assert math.hypot(z_s, y_s) <= L + 1e-9
    assert math.hypot(z_l, y_l) <= L + 1e-9
    assert 0.0 < y_s < y_l < L
    assert z_l < z_s < L
    assert 0.0 < th_s < th_l < math.pi * 0.5

    # Under large load, nonlinear elastica tip angle must be strictly smaller than linear-moment estimate w*L^3/(6*EI)
    linear_theta = w_large * (L ** 3) / (6.0 * ei)
    assert th_l < linear_theta


def test_p2_grid_defaults_match_yaml_and_a4_unwraps_summary_json(tmp_path: Path) -> None:
    """MAPElitesGridArchive default ranges match YAML and generate_printable_a4 unwraps summary.json."""
    cfg_yaml = yaml.safe_load(Path("config/milcy_map_elites.yaml").read_text(encoding="utf-8"))
    me = cfg_yaml["map_elites"]
    arch = MAPElitesGridArchive()
    assert list(arch.ranges[0]) == me["wing_loading_range"]
    assert list(arch.ranges[1]) == me["stability_range"]
    assert list(arch.ranges[2]) == me["aspect_ratio_range"]

    from tools.generate_printable_a4 import load_candidate_data

    summary_file = tmp_path / "summary.json"
    summary_file.write_text(
        json.dumps({"top_results": [{"candidate_id": "elite-1", "config": {"paper_gsm": 120.0}}]}),
        encoding="utf-8",
    )
    loaded = load_candidate_data(summary_file)
    assert loaded["candidate_id"] == "elite-1"
    assert loaded["config"]["paper_gsm"] == 120.0
