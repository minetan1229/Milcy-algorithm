"""Regression tests for ISS-401: calibrated MAP-Elites stability_range [0.10, 0.65] SSOT and bin illumination."""

from __future__ import annotations

from pathlib import Path

import yaml

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter
from milcy.search.grid import MAPElitesGridArchive


def test_map_elites_stability_range_ssot_across_yaml_grid_and_cli() -> None:
    """YAML config, MAPElitesGridArchive default, CLI fallback, and paper benchmark helper must agree on [0.10, 0.65]."""
    repo_root = Path(__file__).resolve().parents[1]
    cfg_path = repo_root / "config" / "milcy_map_elites.yaml"
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    yaml_st = tuple(float(x) for x in data["map_elites"]["stability_range"])

    arch = MAPElitesGridArchive()
    assert yaml_st == (0.10, 0.65)
    assert arch.ranges[1] == yaml_st

    # Verify CLI fallback default matches YAML/grid SSOT
    cli_src = (repo_root / "milcy" / "cli.py").read_text(encoding="utf-8")
    assert 'me_cfg.get("stability_range", [0.10, 0.65])' in cli_src

    # Verify tools/run_paper_benchmarks.py:_make_archive() matches SSOT
    from tools.run_paper_benchmarks import _make_archive

    bench_arch = _make_archive()
    assert bench_arch.bins == arch.bins
    assert bench_arch.ranges[0] == arch.ranges[0]
    assert bench_arch.ranges[1] == arch.ranges[1]
    assert bench_arch.ranges[2] == (0.62, 1.25)


def test_map_elites_stability_axis_illuminates_multiple_bins_without_boundary_collapse() -> None:
    """Valid A4 origami sweep must illuminate >= 4 stability bins without single-bin or OOB collapse."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(device="cpu")
    arch = MAPElitesGridArchive()
    lo_st, hi_st = arch.ranges[1]

    st_vals: list[float] = []
    st_bins: dict[int, int] = {}
    bins_3d: set[tuple[int, int, int]] = set()
    for tr in (0.40, 0.65, 0.85):
        for span in (0.45, 0.62, 0.82):
            for fc in (3, 4, 5):
                cand = adapter.compile_candidate(
                    ParametricOrigamiConfig(
                        nose=ParametricNoseSpec(fold_count=fc, taper_ratio=tr, nose_ballast_g=0.0),
                        wing=ParametricWingSpec(wingspan_ratio=span, has_winglet=False),
                    ),
                    candidate_id=f"iss401-{tr}-{span}-{fc}",
                    include_macro=False,
                )
                if not cand.metadata.get("tier0_valid") or cand.geometry is None:
                    continue
                pol = bench.build_polar(cand, speed_mps=8.0)
                if not pol.valid:
                    continue
                st = pol.static_margin_norm
                st_vals.append(st)
                bd = cand.geometry.compute_behavior_descriptor(stability=st, use_planform=True)
                b = arch.get_bin_index(bd)
                st_bins[b[1]] = st_bins.get(b[1], 0) + 1
                bins_3d.add(b)

    n = len(st_vals)
    assert n >= 18
    # Must illuminate at least 4 distinct stability bins (preventing 2D collapse)
    assert len(st_bins) >= 4, f"Too few stability bins occupied: {st_bins}"
    # No single stability bin may hold >= 50% of valid designs
    max_bin_frac = max(st_bins.values()) / n
    assert max_bin_frac < 0.50, f"Single stability bin collapse ({max_bin_frac:.1%}): {st_bins}"
    # Out-of-bounds clamping must stay well below 25%
    oob_frac = sum(1 for x in st_vals if x < lo_st or x > hi_st) / n
    assert oob_frac < 0.25, f"Excessive OOB clamping ({oob_frac:.1%}) for range {(lo_st, hi_st)}"
