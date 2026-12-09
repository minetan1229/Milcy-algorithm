"""Regression tests for T-04: exact elastica (z_tip/L)^2 foreshortening, metadata cleanup, and aeroelastic bounds."""

import math
from milcy.aero.aeroelastic import elastica_cantilever_tip, orthotropic_spanwise_modulus
from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.interfaces import ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.genome import fold_genome


def test_aeroelastic_nan_and_orthotropic_bounds() -> None:
    z_f, y_f, th_f = elastica_cantilever_tip(0.1, float("nan"), 1e-3, follower_load=True)
    assert math.isnan(z_f) and math.isnan(y_f) and math.isnan(th_f)

    z_d, y_d, th_d = elastica_cantilever_tip(0.1, float("nan"), 1e-3, follower_load=False)
    assert math.isnan(z_d) and math.isnan(y_d) and math.isnan(th_d)

    z_l, y_l, th_l = elastica_cantilever_tip(float("nan"), 0.0, 1e-3, follower_load=True)
    assert math.isnan(z_l) and math.isnan(y_l) and math.isnan(th_l)

    e_cd_stiff = orthotropic_spanwise_modulus(4.5e9, 0.5, 0.0)
    assert abs(e_cd_stiff - 9.0e9) < 1e3

    assert math.isnan(orthotropic_spanwise_modulus(4.5e9, -1.0, 0.0))
    assert math.isnan(orthotropic_spanwise_modulus(4.5e9, 1.8, 0.0, nu_md_cd=1.5))


def test_exact_elastica_foreshortening_in_benchmark() -> None:
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(device="cpu", duration_s=2.0)
    cand = adapter.compile_candidate(
        ParametricOrigamiConfig(
            wing=ParametricWingSpec(wingspan_ratio=0.58, dihedral_deg=4.0),
        )
    )
    res = bench.evaluate_batch([cand])[0]
    assert res.valid
    folded = fold_genome(cand.raw_genome, paper_gsm=80.0)
    _, polar_mid = bench.vlm.evaluate_mesh_multi_speed(
        faces=folded.faces,
        cg_m=cand.geometry.cg_m,
        ref_area_m2=cand.geometry.planform_area_m2 or cand.geometry.wing_area_m2,
        ref_chord_m=cand.geometry.chord_m,
        ref_span_m=cand.geometry.wingspan_m,
        speeds=(6.0, 10.0),
    )
    tip_r, _, _, foreshorten_eff = bench._compute_aeroelastic_flex_details(
        cand, polar_mid, speed_mps=10.0
    )
    old_approx = max(0.55, 1.0 - 0.5 * (min(tip_r, 0.9) ** 2))
    assert foreshorten_eff < old_approx


def test_evaluate_high_fidelity_clears_lattice_on_buckling(monkeypatch) -> None:
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(device="cpu", duration_s=1.5)
    cand = adapter.compile_candidate(ParametricOrigamiConfig())
    cand.metadata["vlm_polar"] = {"high_fidelity_lattice": "10x5"}
    monkeypatch.setattr(bench, "_compute_aeroelastic_flex_details", lambda *a, **kw: (0.95, 30.0, 0.1, 0.25))
    res = bench.evaluate_high_fidelity(cand)
    assert not res.valid
    assert "high_fidelity_lattice" not in cand.metadata.get("vlm_polar", {})
