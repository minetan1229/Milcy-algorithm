"""Cross-API boundary-value & input-contract regression tests for Issue #122."""

from __future__ import annotations

import math

import pytest

from milcy.aero.aeroelastic import elastica_cantilever_tip
from milcy.aero.vlm import VLMPolar
from milcy.interfaces import BehaviorDescriptor
from milcy.search.grid import MAPElitesGridArchive


@pytest.mark.parametrize(
    ("semispan_m", "load_npm", "ei_nm2"),
    [
        (0.0, 1.0, 1.0e-3),
        (-0.05, 1.0, 1.0e-3),
        (float("nan"), 1.0, 1.0e-3),
        (float("inf"), 1.0, 1.0e-3),
        (0.08, 1.0, 0.0),
        (0.08, 1.0, -1.0e-3),
        (0.08, 1.0, float("nan")),
        (0.08, float("nan"), 1.0e-3),
    ],
)
def test_iss122_elastica_cantilever_tip_rejects_invalid_inputs(
    semispan_m: float,
    load_npm: float,
    ei_nm2: float,
) -> None:
    """elastica_cantilever_tip must raise ValueError on non-positive/non-finite semispan or EI, or NaN load."""
    with pytest.raises(ValueError):
        elastica_cantilever_tip(semispan_m, load_npm, ei_nm2)


def test_iss122_elastica_cantilever_tip_infinite_stiffness_and_zero_load() -> None:
    """Rigid limit (EI=+inf) and zero-load limit must return zero deflection with exact span preservation."""
    assert elastica_cantilever_tip(0.08, 2.0, float("inf")) == (0.08, 0.0, 0.0)
    assert elastica_cantilever_tip(0.08, 0.0, 1.0e-3) == (0.08, 0.0, 0.0)


@pytest.mark.parametrize("scale", [0.5, 1.0, 2.5])
@pytest.mark.parametrize("delta", [0.0, 0.005, 0.02])
def test_iss122_vlm_polar_cd0_mutators_preserve_3component_invariant(scale: float, delta: float) -> None:
    """Cross-API invariant: with_cd0_scale and with_cd0_delta keep cd0_lam + cd0_re_form + cd0_const == cd0."""
    pol = VLMPolar(
        cl0=0.05,
        cl_alpha=2.0,
        cm0=0.01,
        cm_alpha=-0.20,
        cd0=0.025,
        induced_k=0.5,
        cl_max=0.8,
        stall_alpha_deg=18.0,
        panel_count=40,
        ref_area_m2=0.02,
        ref_chord_m=0.25,
        ref_span_m=0.14,
        static_margin_norm=0.20,
        cd0_lam=0.010,
        cd0_re_form=0.012,
        cd0_const=0.003,
    )
    p_mod = pol.with_cd0_scale(scale).with_cd0_delta(delta)
    assert p_mod.cd0_lam is not None and p_mod.cd0_re_form is not None and p_mod.cd0_const is not None
    comp_sum = p_mod.cd0_lam + p_mod.cd0_re_form + p_mod.cd0_const
    assert math.isclose(p_mod.cd0, max(comp_sum, 0.008), rel_tol=1.0e-9)


@pytest.mark.parametrize(
    ("wl", "st", "ar"),
    [
        (0.0, 0.0, 0.0),
        (0.14, 0.00, 0.62),
        (0.24, 0.30, 1.25),
        (1.0, 1.0, 5.0),
    ],
)
def test_iss122_map_elites_grid_boundary_clamping_stays_in_bounds(wl: float, st: float, ar: float) -> None:
    """MAPElitesGridArchive.get_bin_index must clamp all finite boundary descriptors within [0, bins-1]."""
    arch = MAPElitesGridArchive()
    bd = BehaviorDescriptor(wl, st, ar)
    idx = arch.get_bin_index(bd)
    assert len(idx) == 3
    for dim, b in enumerate(idx):
        assert 0 <= b < arch.bins[dim]
