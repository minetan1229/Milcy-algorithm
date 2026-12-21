from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.stats import spearmanr

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.interfaces import BehaviorDescriptor, ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.mcts import MCTSOrigamiGenerator
from milcy.search.grid import MAPElitesGridArchive
from milcy.search.surrogate import PairwiseRankSurrogate, RBFSurrogateModel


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


def test_iss116_matern_universal_kriging_and_rank_surrogate_beat_iso_rbf_oos() -> None:
    """Evaluate Matern-5/2 + linear trend, ARD Matern-5/2, and pairwise rank-loss on held-out trajectories."""
    rng = np.random.default_rng(42)
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark()
    base = ParametricOrigamiConfig()

    configs = []
    scores = []
    for i in range(90):
        cfg = replace(
            base,
            nose=replace(
                base.nose,
                fold_count=int(rng.integers(3, 6)),
                taper_ratio=float(rng.uniform(0.45, 0.85)),
                nose_length_ratio=float(rng.uniform(0.22, 0.42)),
            ),
            keel=replace(
                base.keel,
                keel_depth_ratio=float(rng.uniform(0.06, 0.14)),
                crease_offset_u=float(rng.uniform(0.48, 0.52)),
            ),
            wing=replace(
                base.wing,
                wingspan_ratio=float(rng.uniform(0.55, 0.88)),
                dihedral_deg=float(rng.uniform(0.0, 8.0)),
                elevon_left_deg=float(rng.uniform(-4.0, 8.0)),
                elevon_right_deg=float(rng.uniform(-4.0, 8.0)),
                winglet_angle_deg=float(rng.uniform(15.0, 80.0)),
                has_winglet=bool(rng.integers(0, 2)),
            ),
        )
        cand = adapter.compile_candidate(cfg, candidate_id=f"s-{i}")
        if cand.metadata.get("tier0_valid") and cand.geometry is not None:
            res = bench.evaluate_candidate(cand)
            if np.isfinite(res.composite_score):
                configs.append(cfg)
                scores.append(float(res.composite_score))

    n_train = int(0.7 * len(configs))
    train_c, test_c = configs[:n_train], configs[n_train:]
    train_y, test_y = scores[:n_train], scores[n_train:]

    base_rbf = RBFSurrogateModel()
    uk_matern = RBFSurrogateModel(
        length_scale=1.25,
        noise_var=0.15,
        kernel_type="matern52",
        use_linear_trend=True,
    )
    ard_matern = RBFSurrogateModel(
        kernel_type="matern52",
        tune_hyperparams=True,
        use_ard=True,
    )
    rank_model = PairwiseRankSurrogate()

    for c, y in zip(train_c, train_y):
        base_rbf.observe(c, y, feasible=True)
        uk_matern.observe(c, y, feasible=True)
        ard_matern.observe(c, y, feasible=True)
        rank_model.observe(c, y, feasible=True)

    m_base = base_rbf.evaluate_oos_metrics(test_c, test_y)
    m_uk = uk_matern.evaluate_oos_metrics(test_c, test_y)
    m_ard = ard_matern.evaluate_oos_metrics(test_c, test_y)
    rank_pred = rank_model.predict_scores(test_c)
    rho_rank = float(spearmanr(test_y, rank_pred).statistic)

    assert m_uk["r2"] > m_base["r2"]
    assert m_ard["r2"] > m_base["r2"]
    assert m_ard["spearman_rho"] > 0.25
    assert m_uk["spearman_rho"] >= m_base["spearman_rho"] - 0.01
    assert m_ard["spearman_rho"] >= m_base["spearman_rho"] - 0.01
    assert rho_rank > m_base["spearman_rho"]
