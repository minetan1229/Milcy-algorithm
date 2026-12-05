"""Regression tests for ISS-510: VLM speed-invariant caching, single-pass vectorized preprocessing,
and 4-alpha batched LU solve with strict physical equivalence (<= 1e-12).
"""

from __future__ import annotations

from dataclasses import asdict

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.vlm import VLMSolver
from milcy.eval.robustness import RobustnessEvaluator
from milcy.interfaces import ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter


def _max_polar_field_diff(p_a: object, p_b: object) -> float:
    da, db = asdict(p_a), asdict(p_b)  # type: ignore[call-overload]
    worst = 0.0
    for k, va in da.items():
        vb = db[k]
        if isinstance(va, (int, float)) and not isinstance(va, bool):
            d = abs(float(va) - float(vb))
            if d > worst:
                worst = d
        else:
            assert va == vb, f"Non-numeric field mismatch on {k}: {va!r} != {vb!r}"
    return worst


def test_iss510_speed_invariant_rescaling_matches_full_evaluate_mesh() -> None:
    """rescale_polar_for_speed must match full evaluate_mesh(speed_mps) to <= 1e-12 across all VLMPolar fields."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        wing=ParametricWingSpec(has_winglet=True, winglet_angle_deg=65.0, elevon_left_deg=3.0, elevon_right_deg=1.5)
    )
    cand = adapter.compile_candidate(cfg, candidate_id="iss510-rescale")
    folded = cand._folded_cache[1]  # type: ignore[attr-defined]
    geom = cand.geometry
    assert geom is not None

    vlm = VLMSolver(device="cpu")
    p8 = vlm.evaluate_mesh(
        folded.faces,
        geom.cg_m,
        geom.planform_area_m2 or geom.wing_area_m2,
        geom.chord_m,
        geom.wingspan_m,
        speed_mps=8.0,
        n_span=12,
        n_chord=6,
        layer_count=geom.keel_layers,
        nose_thickness_m=0.0025,
    )
    wet_r, cn_r_p = vlm._last_speed_invariants  # type: ignore[attr-defined]
    for target_speed in (6.0, 10.0, 11.5):
        p_full = vlm.evaluate_mesh(
            folded.faces,
            geom.cg_m,
            geom.planform_area_m2 or geom.wing_area_m2,
            geom.chord_m,
            geom.wingspan_m,
            speed_mps=target_speed,
            n_span=12,
            n_chord=6,
            layer_count=geom.keel_layers,
            nose_thickness_m=0.0025,
        )
        p_rescaled = vlm.rescale_polar_for_speed(
            p8,
            speed_mps=target_speed,
            wet_ratio=wet_r,
            layer_count=geom.keel_layers,
            nose_thickness_m=0.0025,
            cn_r_phys=cn_r_p,
        )
        diff = _max_polar_field_diff(p_full, p_rescaled)
        assert diff <= 1.0e-12, f"Speed rescaling drift at {target_speed} m/s: {diff:.3e}"


def test_iss510_evaluate_high_fidelity_and_robustness_share_single_vlm_solve() -> None:
    """evaluate_high_fidelity (LOW + MID speeds) + Stage 4 RobustnessEvaluator (8 m/s) must invoke VLM only ONCE."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    rob = RobustnessEvaluator(benchmark=bench, duration_s=2.0, device="cpu", n_span=12, n_chord=6)
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss510-hf-cache")

    calls = 0
    orig_eval = bench.vlm.evaluate_mesh

    def _spy(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_eval(*args, **kwargs)

    bench.vlm.evaluate_mesh = _spy  # type: ignore[method-assign]
    try:
        res_hf = bench.evaluate_high_fidelity(cand, n_span=12, n_chord=6)
        assert res_hf.valid is True
        assert calls == 1, f"Expected 1 VLM solve in evaluate_high_fidelity, got {calls}"

        rep = rob.evaluate(cand, seed=42)
        assert rep.overall_robustness_score > 0.0
        assert calls == 1, f"Expected Stage 4 at 12x6 to reuse speed-invariant cache, got {calls} calls"
    finally:
        bench.vlm.evaluate_mesh = orig_eval  # type: ignore[method-assign]


def test_iss510_batched_4alpha_solve_matches_scalar_solve_alpha() -> None:
    """_solve_alphas_batch must match 4 individual solve_alpha calls within <= 1e-12."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(has_winglet=True, winglet_angle_deg=70.0)),
        candidate_id="iss510-batch-lu",
    )
    folded = cand._folded_cache[1]  # type: ignore[attr-defined]
    geom = cand.geometry
    assert geom is not None

    from milcy.aero.vlm import extract_vlm_panels_from_faces

    vlm = VLMSolver(device="cpu")
    panels = extract_vlm_panels_from_faces(folded.faces, n_span=10, n_chord=5)
    aic = vlm._build_aic(panels)
    wake_mat = vlm._build_wake_matrix(panels)
    alphas = [-2.0, 2.0, 6.0, 10.0]
    s_ref = geom.planform_area_m2 or geom.wing_area_m2

    b_cls, b_cdis, b_cms, b_rolls, b_yaws = vlm._solve_alphas_batch(
        panels, aic, alphas, 8.0, geom.cg_m, s_ref, geom.chord_m, geom.wingspan_m, wake_mat
    )
    for idx, a in enumerate(alphas):
        s_cl, s_cdi, s_cm, s_r, s_y = vlm.solve_alpha(
            panels, aic, a, 8.0, geom.cg_m, s_ref, geom.chord_m, ref_span_m=geom.wingspan_m, wake_mat=wake_mat
        )
        assert abs(b_cls[idx] - s_cl) <= 1.0e-12
        assert abs(b_cdis[idx] - s_cdi) <= 1.0e-12
        assert abs(b_cms[idx] - s_cm) <= 1.0e-12
        assert abs(b_rolls[idx] - s_r) <= 1.0e-12
        assert abs(b_yaws[idx] - s_y) <= 1.0e-12
