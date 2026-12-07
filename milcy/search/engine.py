"""Deterministic MAP-Elites search engine with island diversity & curiosity selection."""
from __future__ import annotations

import math
import random
from typing import Callable, Dict, List, Optional, Tuple

from milcy.interfaces import AircraftCandidate, ParametricNoseSpec, ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.mcts import MCTSOrigamiGenerator
from milcy.search.grid import MAPElitesGridArchive
from milcy.search.mutation import (
    crossover_parametric_config,
    mutate_parametric_config,
    sample_diverse_config,
)
from milcy.search.surrogate import RBFSurrogateModel
from milcy.aero.benchmark import DeterministicFlightBenchmark


class MAPElitesEngine:
    """Orchestrates the 3D MAP-Elites illumination search with island diversity."""

    def __init__(
        self,
        archive: Optional[MAPElitesGridArchive] = None,
        adapter: Optional[OrigamiAdapter] = None,
        benchmark: Optional[DeterministicFlightBenchmark] = None,
        seed: int = 42,
        mutation_rate: float = 0.35,
        num_islands: int = 3,
        migration_interval: int = 20,
        use_surrogate: bool = True,
        surrogate_oversample: int = 3,
        surrogate_ucb_kappa: float = 1.2,
        surrogate_min_samples: int = 12,
    ) -> None:
        self.archive = archive or MAPElitesGridArchive()
        self.adapter = adapter or OrigamiAdapter()
        self.benchmark = benchmark or DeterministicFlightBenchmark()
        self.rng = random.Random(seed)
        self.mutation_rate = float(mutation_rate)
        self.num_islands = max(1, int(num_islands))
        self.migration_interval = max(5, int(migration_interval))
        self.use_surrogate = bool(use_surrogate)
        self.surrogate_oversample = max(1, int(surrogate_oversample))
        self.surrogate_ucb_kappa = float(surrogate_ucb_kappa)
        self.surrogate = RBFSurrogateModel(min_samples=surrogate_min_samples)
        self._islands: List[Dict[Tuple[int, int, int], AircraftCandidate]] = [
            {} for _ in range(self.num_islands)
        ]
        self._island_curiosity: List[Dict[Tuple[int, int, int], float]] = [
            {} for _ in range(self.num_islands)
        ]
        self._eval_counter: int = 0

    def _next_candidate_id(self) -> str:
        self._eval_counter += 1
        return f"map-elite-{self._eval_counter:04d}"

    def _record_island_outcome(
        self, island_idx: int, bin_idx: Optional[Tuple[int, int, int]], succeeded: bool
    ) -> None:
        if bin_idx is None:
            return
        self.archive.record_parent_outcome(bin_idx, succeeded=succeeded)
        cur = self._island_curiosity[island_idx]
        prev = cur.get(bin_idx, 0.0)
        cur[bin_idx] = min(5.0, prev + 1.0) if succeeded else max(-5.0, prev - 0.5)

    def _update_island(self, island_idx: int, candidate: AircraftCandidate) -> None:
        """Update local island only for strictly valid, finite, in-bounds candidates."""
        if not self.archive._is_candidate_valid(candidate):
            return
        desc = candidate.descriptor
        if desc is None or not desc.is_finite():
            return
        if self.archive.reject_out_of_bounds and not self.archive.is_in_bounds(desc):
            return
        bench = candidate.benchmark
        if bench is None or bench.composite_score <= 1.0e-6:
            return
        b_idx = self.archive.get_bin_index(desc)
        prev_local = self._islands[island_idx].get(b_idx)
        prev_score = prev_local.benchmark.composite_score if (prev_local and prev_local.benchmark) else -1.0
        if bench.composite_score > prev_score + self.archive.min_improvement_eps:
            self._islands[island_idx][b_idx] = candidate
            self._island_curiosity[island_idx][b_idx] = min(
                5.0, self._island_curiosity[island_idx].get(b_idx, 0.0) + 1.0
            )

    def _select_parent_curiosity(
        self, island_idx: int
    ) -> Tuple[Optional[Tuple[int, int, int]], Optional[AircraftCandidate]]:
        """Select parent via balanced uniform + softened curiosity across island/archive."""
        pool = self._islands[island_idx]
        use_global = (not pool) or (self.archive.cells and self.rng.random() < 0.25)
        if use_global:
            if not self.archive.cells:
                return None, None
            keys = list(self.archive.cells.keys())
            if self.rng.random() < 0.5:
                chosen_key = self.rng.choice(keys)
            else:
                weights = [math.exp(0.35 * max(-5.0, min(5.0, self.archive.curiosity.get(k, 0.0)))) for k in keys]
                chosen_key = self.rng.choices(keys, weights=weights, k=1)[0]
            return chosen_key, self.archive.cells[chosen_key][1]
        keys = list(pool.keys())
        if self.rng.random() < 0.5:
            return (k := self.rng.choice(keys)), pool[k]
        local_cur = self._island_curiosity[island_idx]
        weights = [math.exp(0.35 * max(-5.0, min(5.0, local_cur.get(k, 0.0)))) for k in keys]
        chosen_key = self.rng.choices(keys, weights=weights, k=1)[0]
        return chosen_key, pool[chosen_key]

    def _migrate_islands(self) -> None:
        """Ring-migrate the top elite from each island to the next island."""
        if self.num_islands <= 1:
            return
        migrants: List[Optional[Tuple[Tuple[int, int, int], AircraftCandidate]]] = []
        for pool in self._islands:
            if not pool:
                migrants.append(None)
                continue
            best_bin, best_cand = max(
                pool.items(),
                key=lambda kv: kv[1].benchmark.composite_score if kv[1].benchmark else 0.0,
            )
            migrants.append((best_bin, best_cand))

        for idx, item in enumerate(migrants):
            if item is None:
                continue
            target_idx = (idx + 1) % self.num_islands
            b_idx, cand = item
            existing = self._islands[target_idx].get(b_idx)
            existing_score = (
                existing.benchmark.composite_score if (existing and existing.benchmark) else -1.0
            )
            cand_score = cand.benchmark.composite_score if cand.benchmark else 0.0
            if cand_score > existing_score:
                self._islands[target_idx][b_idx] = cand

    def bootstrap_population(self, count: int = 5, mcts_iterations: int = 30) -> None:
        """Seed the archive and islands using high-quality MCTS skeletons."""
        mcts = MCTSOrigamiGenerator(adapter=self.adapter, seed=self.rng.randint(1, 100000))
        seeds = mcts.search_valid_candidates(iterations=mcts_iterations, top_k=count)
        for idx, raw_seed in enumerate(seeds):
            # Reuse MCTS-compiled seed geometry & _folded_cache; only compile macro_steps if absent
            if raw_seed.geometry is not None and getattr(raw_seed, "raw_genome", None) is not None:
                candidate = raw_seed
                candidate.candidate_id = f"mcts-seed-{idx:03d}"
                if not candidate.metadata.get("macro_steps"):
                    from milcy.origami.kernel_25d import compile_macro_origami

                    macros, _ = compile_macro_origami(candidate.config)
                    candidate.metadata["macro_steps"] = [
                        {
                            "step_index": m.step_index,
                            "name": m.name,
                            "fold_type": m.fold_type,
                            "angle_deg": float(m.angle_deg),
                            "mountain": bool(m.mountain),
                            "desc": m.desc,
                        }
                        for m in macros
                    ]
            else:
                candidate = self.adapter.compile_candidate(
                    raw_seed.config,
                    candidate_id=f"mcts-seed-{idx:03d}",
                    include_macro=True,
                )
            valid, _ = self.adapter.validate_tier0(candidate)
            if valid:
                self.benchmark.evaluate_candidate(candidate)
                bench_ok = bool(candidate.benchmark and candidate.benchmark.valid and math.isfinite(candidate.benchmark.composite_score) and candidate.benchmark.composite_score > 0.0)
                obs_score = float(candidate.benchmark.composite_score) if (bench_ok and candidate.benchmark is not None) else 0.0
                self.surrogate.observe(candidate.config, obs_score, feasible=bench_ok)
                self.archive.add_candidate(candidate)
                if candidate.descriptor is not None and candidate.benchmark is not None and candidate.benchmark.valid:
                    self._update_island(idx % self.num_islands, candidate)

        # Ensure at least one statically stable pure-A4 80gsm seed enters the initial archive
        has_stable_seed = any(
            (c.descriptor is not None and c.descriptor.static_stability > 0.05)
            for _, c in self.archive.cells.values()
        )
        if not has_stable_seed:
            stable_cfg = ParametricOrigamiConfig(
                nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.65, nose_length_ratio=0.35, nose_ballast_g=0.0),
                wing=ParametricWingSpec(wingspan_ratio=0.72, dihedral_deg=3.5, elevon_left_deg=2.5, elevon_right_deg=2.5),
                paper_gsm=80.0,
                grain_angle_deg=0.0,
            )
            stable_cand = self.adapter.compile_candidate(stable_cfg, candidate_id="init-stable-seed")
            valid_s, _ = self.adapter.validate_tier0(stable_cand)
            if valid_s and stable_cand.geometry is not None and (stable_cand.metadata.get("tier0_valid") is not False):
                self.benchmark.evaluate_candidate(stable_cand)
                obs_s = stable_cand.benchmark.composite_score if (stable_cand.benchmark and stable_cand.benchmark.valid) else 0.0
                self.surrogate.observe(stable_cand.config, obs_s)
                if self.archive.add_candidate(stable_cand) and stable_cand.descriptor is not None:
                    b_idx = self.archive.get_bin_index(stable_cand.descriptor)
                    self._islands[0][b_idx] = stable_cand

        if not self.archive.cells:
            default_cand = self.adapter.compile_candidate(
                ParametricOrigamiConfig(), candidate_id="init-seed-001"
            )
            valid, _ = self.adapter.validate_tier0(default_cand)
            if valid and default_cand.geometry is not None and (default_cand.metadata.get("tier0_valid") is not False):
                self.benchmark.evaluate_candidate(default_cand)
                obs_d = default_cand.benchmark.composite_score if (default_cand.benchmark and default_cand.benchmark.valid) else 0.0
                self.surrogate.observe(default_cand.config, obs_d)
                if self.archive.add_candidate(default_cand) and default_cand.descriptor is not None:
                    b_idx = self.archive.get_bin_index(default_cand.descriptor)
                    self._islands[0][b_idx] = default_cand

    def run_iterations(
        self,
        iterations: int = 50,
        progress_callback: Optional[Callable[[int, float, int], None]] = None,
        mutation_rate: Optional[float] = None,
    ) -> Optional[AircraftCandidate]:
        """Execute illumination iterations with island migration and adaptive mutation."""
        if not self.archive.cells:
            self.bootstrap_population(count=3)

        base_mutation_rate = (
            float(mutation_rate) if mutation_rate is not None else self.mutation_rate
        )
        stagnation_steps = 0

        for it in range(iterations):
            island_idx = it % self.num_islands
            parent_bin, parent = self._select_parent_curiosity(island_idx)
            if parent is None:
                continue

            adaptive_rate = min(0.85, base_mutation_rate * (1.0 + 0.05 * min(stagnation_steps, 10)))
            use_explore = self.rng.random() < (0.45 - 0.25 * (float(it) / float(max(1, iterations - 1))))
            use_sail = (
                (not use_explore)
                and self.use_surrogate
                and self.surrogate.is_ready
                and self.surrogate_oversample > 1
                and (it % self.surrogate_oversample != 0)
            )
            pool_n = self.surrogate_oversample if use_sail else 1
            prop_cfgs: List[ParametricOrigamiConfig] = []
            for p_idx in range(pool_n):
                if use_explore:
                    prop_cfgs.append(sample_diverse_config(self.rng))
                    break
                p_cand = parent if p_idx == 0 else (self._select_parent_curiosity(island_idx)[1] or parent)
                base_cfg = p_cand.config
                if len(self._islands[island_idx]) >= 2 and self.rng.random() < 0.30:
                    _, mate = self._select_parent_curiosity(island_idx)
                    if mate is not None and mate is not p_cand:
                        base_cfg = crossover_parametric_config(p_cand.config, mate.config, rng=self.rng)
                prop_cfgs.append(mutate_parametric_config(base_cfg, mutation_rate=adaptive_rate, rng=self.rng))
            if use_sail and len(prop_cfgs) > 1:
                best_idx = self.surrogate.select_top_indices(prop_cfgs, k=1, kappa=self.surrogate_ucb_kappa)[0]
                mutated_cfg = prop_cfgs[best_idx]
            else:
                mutated_cfg = prop_cfgs[0]
            candidate = self.adapter.compile_candidate(
                mutated_cfg,
                candidate_id=self._next_candidate_id(),
            )
            valid, _ = self.adapter.validate_tier0(candidate)
            if not valid:
                self.surrogate.observe(mutated_cfg, 0.0, feasible=False)
                self._record_island_outcome(island_idx, parent_bin, succeeded=False)
                stagnation_steps += 1
                continue

            self.benchmark.evaluate_candidate(candidate)
            bench_ok = bool(candidate.benchmark and candidate.benchmark.valid and math.isfinite(candidate.benchmark.composite_score) and candidate.benchmark.composite_score > 0.0)
            obs_score = float(candidate.benchmark.composite_score) if (bench_ok and candidate.benchmark is not None) else 0.0
            self.surrogate.observe(candidate.config, obs_score, feasible=bench_ok)
            improved = self.archive.add_candidate(candidate)
            self._record_island_outcome(island_idx, parent_bin, succeeded=improved)

            # Update local island independently of global archive dominance to preserve island diversity
            self._update_island(island_idx, candidate)
            if improved:
                stagnation_steps = 0
            else:
                stagnation_steps += 1

            if (it + 1) % self.migration_interval == 0:
                self._migrate_islands()

            if progress_callback:
                best = self.archive.get_global_best()
                best_score = best.benchmark.composite_score if (best and best.benchmark) else 0.0
                progress_callback(it + 1, best_score, len(self.archive.cells))

        global_best = self.archive.get_global_best()
        if global_best is None:
            fallback = self.adapter.compile_candidate(
                ParametricOrigamiConfig(),
                candidate_id="fallback-elite-001",
            )
            valid, _ = self.adapter.validate_tier0(fallback)
            if not valid or fallback.geometry is None or (fallback.metadata.get("tier0_valid") is False):
                return None
            self.benchmark.evaluate_candidate(fallback)
            if self.archive.add_candidate(fallback):
                return fallback
            return self.archive.get_global_best()
        return global_best

    def run_batch_iterations(
        self,
        iterations: int,
        batch_size: int = 8,
        mutation_rate: Optional[float] = None,
    ) -> None:
        """Run MAP-Elites illumination in vectorized/GPU evaluation batches."""
        done = 0
        bsize = max(1, int(batch_size))
        base_mutation_rate = (
            float(mutation_rate) if mutation_rate is not None else self.mutation_rate
        )
        stagnation_steps = 0
        while done < iterations:
            step_n = min(bsize, iterations - done)
            if not self.archive.cells:
                self.run_iterations(step_n, mutation_rate=base_mutation_rate)
                done += step_n
                continue

            # SAIL-style UCB pre-screening on ParametricOrigamiConfig proposals
            use_sail = self.use_surrogate and self.surrogate.is_ready and self.surrogate_oversample > 1
            pool_n = step_n * self.surrogate_oversample if use_sail else step_n
            proposals: List[Tuple[ParametricOrigamiConfig, int, Optional[Tuple[int, int, int]]]] = []
            adaptive_rate = min(0.85, base_mutation_rate * (1.0 + 0.05 * min(stagnation_steps, 10)))
            explore_prob = 0.45 - 0.25 * (float(done) / float(max(1, iterations - 1)))
            for k in range(pool_n):
                eval_idx = done + k
                island_idx = eval_idx % self.num_islands
                parent_bin, parent = self._select_parent_curiosity(island_idx)
                if parent is None:
                    continue
                if self.rng.random() < explore_prob:
                    proposals.append((sample_diverse_config(self.rng), island_idx, parent_bin))
                    continue
                base_cfg = parent.config
                if len(self._islands[island_idx]) >= 2 and self.rng.random() < 0.30:
                    _, mate = self._select_parent_curiosity(island_idx)
                    if mate is not None and mate is not parent:
                        base_cfg = crossover_parametric_config(parent.config, mate.config, rng=self.rng)
                child_cfg = mutate_parametric_config(
                    base_cfg,
                    mutation_rate=adaptive_rate,
                    rng=self.rng,
                )
                proposals.append((child_cfg, island_idx, parent_bin))

            if use_sail and len(proposals) > step_n:
                # Per-island UCB pre-screening prevents high-scoring islands from starving others
                ucb_k = max(1, step_n - 1)
                by_island: dict[int, List[int]] = {}
                for idx_p, prop in enumerate(proposals):
                    by_island.setdefault(prop[1], []).append(idx_p)
                active_islands = sorted(by_island.keys())
                quotas = {isl: 0 for isl in active_islands}
                for q_i in range(ucb_k):
                    isl = active_islands[q_i % len(active_islands)]
                    quotas[isl] += 1
                top_idxs: List[int] = []
                for isl in active_islands:
                    isl_idxs = by_island[isl]
                    q = min(quotas[isl], len(isl_idxs))
                    if q <= 0:
                        continue
                    local_top = self.surrogate.select_top_indices(
                        [proposals[i][0] for i in isl_idxs], k=q, kappa=self.surrogate_ucb_kappa
                    )
                    top_idxs.extend(isl_idxs[j] for j in local_top)
                chosen_set = set(top_idxs)
                remaining = [i for i in range(len(proposals)) if i not in chosen_set]
                while len(top_idxs) < step_n and remaining:
                    pick = self.rng.choice(remaining)
                    top_idxs.append(pick)
                    remaining.remove(pick)
                selected_proposals = [proposals[i] for i in top_idxs[:step_n]]
            else:
                selected_proposals = proposals[:step_n]

            batch_cands: List[AircraftCandidate] = []
            batch_items: List[Tuple[int, Optional[Tuple[int, int, int]], AircraftCandidate]] = []
            for child_cfg, island_idx, parent_bin in selected_proposals:
                cid = self._next_candidate_id()
                cand = self.adapter.compile_candidate(child_cfg, candidate_id=cid)
                valid, _ = self.adapter.validate_tier0(cand)
                if not valid:
                    self.surrogate.observe(child_cfg, 0.0, feasible=False)
                    self._record_island_outcome(island_idx, parent_bin, succeeded=False)
                    continue
                batch_items.append((island_idx, parent_bin, cand))

            batch_improved = False
            if batch_items:
                batch_cands = [item[2] for item in batch_items]
                if hasattr(self.benchmark, "evaluate_batch"):
                    self.benchmark.evaluate_batch(batch_cands)
                else:
                    for c in batch_cands:
                        self.benchmark.evaluate_candidate(c)
                for island_idx, parent_bin, c in batch_items:
                    bench_ok = bool(c.benchmark and c.benchmark.valid and math.isfinite(c.benchmark.composite_score) and c.benchmark.composite_score > 0.0)
                    obs_score = float(c.benchmark.composite_score) if (bench_ok and c.benchmark is not None) else 0.0
                    self.surrogate.observe(c.config, obs_score, feasible=bench_ok)
                    improved = self.archive.add_candidate(c)
                    self._record_island_outcome(island_idx, parent_bin, succeeded=improved)
                    self._update_island(island_idx, c)
                    if improved:
                        batch_improved = True
            stagnation_steps = 0 if batch_improved else (stagnation_steps + 1)

            prev_bucket = done // self.migration_interval
            done += step_n
            if (done // self.migration_interval) > prev_bucket:
                self._migrate_islands()
