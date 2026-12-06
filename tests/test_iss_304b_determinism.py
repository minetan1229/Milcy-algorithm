"""Regression tests for ISS-304b: deterministic candidate_id and stable surrogate tie-breaking."""

from __future__ import annotations

from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter
from milcy.search.surrogate import RBFSurrogateModel


def test_iss304b_deterministic_candidate_id_reproducible_and_neg_zero_invariant() -> None:
    """Omitting candidate_id must yield identical deterministic SHA-256 IDs across calls and -0.0."""
    adapter = OrigamiAdapter()
    cfg_a = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=3, taper_ratio=0.62, nose_length_ratio=0.28, nose_ballast_g=0.0),
        wing=ParametricWingSpec(wingspan_ratio=0.76, dihedral_deg=6.5, elevon_left_deg=0.0, elevon_right_deg=0.0),
    )
    cfg_neg_zero = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=3, taper_ratio=0.62, nose_length_ratio=0.28, nose_ballast_g=-0.0),
        wing=ParametricWingSpec(wingspan_ratio=0.76, dihedral_deg=6.5, elevon_left_deg=-0.0, elevon_right_deg=-0.0),
    )
    cfg_other = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.62, nose_length_ratio=0.28, nose_ballast_g=0.0),
        wing=ParametricWingSpec(wingspan_ratio=0.76, dihedral_deg=6.5, elevon_left_deg=0.0, elevon_right_deg=0.0),
    )

    c1 = adapter.compile_candidate(cfg_a)
    c2 = adapter.compile_candidate(cfg_a)
    c_neg = adapter.compile_candidate(cfg_neg_zero)
    c_diff = adapter.compile_candidate(cfg_other)

    assert c1.candidate_id == c2.candidate_id
    assert c1.candidate_id == c_neg.candidate_id
    assert c1.candidate_id.startswith("v3-cand-")
    assert len(c1.candidate_id) == len("v3-cand-") + 12
    assert c1.candidate_id != c_diff.candidate_id

    # Explicit candidate_id must still be honored verbatim
    c_explicit = adapter.compile_candidate(cfg_a, candidate_id="custom-id-42")
    assert c_explicit.candidate_id == "custom-id-42"


def test_iss304b_surrogate_stable_tie_breaking_in_select_and_observe() -> None:
    """RBFSurrogateModel must break identical-score ties deterministically by ascending index."""
    # 1. Cold-start (unfitted) surrogate: all configs get identical mu=0, std=1, p_feas=1 -> identical acq
    sur = RBFSurrogateModel(min_samples=12, max_samples=16)
    tied_cfgs = [ParametricOrigamiConfig() for _ in range(10)]
    assert sur.select_top_indices(tied_cfgs, k=5) == [0, 1, 2, 3, 4]

    # 2. Exact-tie scores on non-zero acquisition values must preserve ascending index order
    import numpy as np

    sur_tie = RBFSurrogateModel(min_samples=4)
    sur_tie.predict = lambda cs: (np.full(len(cs), 0.75), np.full(len(cs), 0.10))  # type: ignore[method-assign]
    sur_tie.predict_feasibility = lambda cs: np.full(len(cs), 0.80)  # type: ignore[method-assign]
    assert sur_tie.select_top_indices(tied_cfgs, k=6) == [0, 1, 2, 3, 4, 5]

    # 3. Fitted surrogate rankings must be 100% reproducible across repeated queries
    for i in range(14):
        c = ParametricOrigamiConfig(
            wing=ParametricWingSpec(wingspan_ratio=0.58 + 0.02 * i, dihedral_deg=4.0),
        )
        sur.observe(c, score=0.5 + 0.05 * (i % 3), feasible=True)
    assert sur.is_ready
    r1 = sur.select_top_indices(tied_cfgs, k=6)
    r2 = sur.select_top_indices(tied_cfgs, k=6)
    assert r1 == r2

    # 3. Overflow trimming (len > max_samples) with all-tied scores must retain lowest-index elites deterministically
    sur_trim = RBFSurrogateModel(min_samples=4, max_samples=8)
    for i in range(12):
        c = ParametricOrigamiConfig(
            wing=ParametricWingSpec(wingspan_ratio=0.55 + 0.02 * i, dihedral_deg=4.0),
        )
        sur_trim.observe(c, score=1.0, feasible=True)
    assert sur_trim.sample_count == 8
    # Repeat with fresh model and verify bit-identical retained features
    sur_trim_2 = RBFSurrogateModel(min_samples=4, max_samples=8)
    for i in range(12):
        c = ParametricOrigamiConfig(
            wing=ParametricWingSpec(wingspan_ratio=0.55 + 0.02 * i, dihedral_deg=4.0),
        )
        sur_trim_2.observe(c, score=1.0, feasible=True)
    for f1, f2 in zip(sur_trim._xs, sur_trim_2._xs):
        assert (f1 == f2).all()
