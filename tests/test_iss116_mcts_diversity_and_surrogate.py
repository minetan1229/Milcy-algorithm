from __future__ import annotations



from milcy.interfaces import BehaviorDescriptor
from milcy.origami.mcts import MCTSOrigamiGenerator
from milcy.search.grid import MAPElitesGridArchive


def test_iss116_mcts_default_budget_avoids_single_bin_collapse() -> None:
    """Default-budget MCTS (iterations=50, top_k=5) must span >=3 MAP-Elites bins."""
    cands = MCTSOrigamiGenerator(seed=42).search_valid_candidates(iterations=50, top_k=5)
    assert len(cands) == 5

    archive = MAPElitesGridArchive()
    bins = set()
    for cand in cands:
        geom = cand.geometry
        assert geom is not None
        wl = geom.mass_kg / max(1.0e-5, geom.planform_area_m2 or geom.wing_area_m2)
        sm_proxy = (geom.nose_tip_x_m - geom.cg_m[0]) / max(1.0e-3, geom.chord_m) - 0.25
        bins.add(archive.get_bin_index(BehaviorDescriptor(wl, sm_proxy, geom.aspect_ratio)))

    assert len(bins) >= 3, f"Expected >=3 distinct behavioral bins, got {len(bins)}: {bins}"

    # Determinism check
    cands2 = MCTSOrigamiGenerator(seed=42).search_valid_candidates(iterations=50, top_k=5)
    assert [c.candidate_id for c in cands] == [c.candidate_id for c in cands2]
