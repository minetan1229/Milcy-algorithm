#!/usr/bin/env python3
"""Measure per-airframe wall-clock compute cost across Milcy evaluation fidelities.

Outputs JSON report (default: docs/data/compute_cost_benchmark.json) with:
- Host environment metadata (CPU model, cores, memory, Python/NumPy versions)
- Per-stage median / mean / std runtime (ms) across the 3 reference airframes:
  * Stage 1: Origami compilation & 3D mesh generation + Tier-0 validation
  * Stage 2: VLM polar evaluation (8x4 and 10x5 panels) & full DeterministicFlightBenchmark
  * Stage 2.5: High-resolution VLM polar (12x6 panels) & full high-fidelity 6DoF evaluation
  * Stage 4: 16-scenario RobustnessEvaluator (12x6 VLM + 16x 6DoF Monte Carlo)
- Order-of-magnitude speedup comparison against OpenFOAM steady RANS CFD
  (referenced from docs/data/openfoam_calibration_report.json & cfd_vv_report.json).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.vlm import VLMSolver
from milcy.cfd.calibration import load_calibration_profile
from milcy.eval.robustness import RobustnessEvaluator
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from milcy.origami.genome import fold_genome
from tools.run_paper_benchmarks import reference_hand_designs


def _get_cpu_model() -> str:
    try:
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine() or "unknown"


def _get_memory_gb() -> float:
    try:
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    kb = float(line.split()[1])
                    return round(kb / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return round((pages * page_size) / (1024.0 ** 3), 2)
    except Exception:
        return 0.0


def _get_git_commit() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=_REPO_ROOT,
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            or "unknown"
        )
    except Exception:
        return "unknown"


def _summarize_ms(samples_ms: Sequence[float]) -> Dict[str, Any]:
    arr = [float(x) for x in samples_ms]
    mean_v = float(statistics.mean(arr))
    med_v = float(statistics.median(arr))
    std_v = float(statistics.stdev(arr)) if len(arr) > 1 else 0.0
    q25, q75 = np.percentile(arr, [25, 75]) if arr else (0.0, 0.0)
    return {
        "n_samples": len(arr),
        "median_ms": round(med_v, 4),
        "mean_ms": round(mean_v, 4),
        "std_ms": round(std_v, 4),
        "iqr_ms": round(float(q75 - q25), 4),
        "min_ms": round(min(arr), 4),
        "max_ms": round(max(arr), 4),
        "median_s": round(med_v / 1000.0, 6),
        "mean_s": round(mean_v / 1000.0, 6),
    }


def _clear_vlm_cache(cand: Any) -> None:
    if hasattr(cand, "_vlm_polar_cache"):
        delattr(cand, "_vlm_polar_cache")


def _time_fn(
    fn: Callable[[], Any],
    repeats: int,
    warmups: int = 1,
    before_each: Callable[[], None] | None = None,
) -> List[float]:
    for _ in range(warmups):
        if before_each is not None:
            before_each()
        fn()
    out: List[float] = []
    for _ in range(repeats):
        if before_each is not None:
            before_each()
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        out.append((t1 - t0) * 1000.0)
    return out


def _load_openfoam_reference() -> Dict[str, Any]:
    cal_path = _REPO_ROOT / "docs" / "data" / "openfoam_calibration_report.json"
    vv_path = _REPO_ROOT / "docs" / "data" / "cfd_vv_report.json"

    cal_meta: Dict[str, Any] = {}
    if cal_path.exists():
        cal = json.loads(cal_path.read_text(encoding="utf-8"))
        cal_meta = {
            "total_cfd_cases": cal.get("total_cfd_cases", 21),
            "turbulence_model": cal.get("run_context", {}).get("turbulence_model", "kOmegaSSTLM"),
            "end_time": cal.get("run_context", {}).get("end_time", 200),
            "surface_refinement_level": cal.get("run_context", {}).get("surface_refinement_level", 6),
        }

    medium_cells = 321619
    fine_cells = 490209
    if vv_path.exists():
        vv = json.loads(vv_path.read_text(encoding="utf-8"))
        medium_cells = int(vv.get("cases", {}).get("grid_medium", {}).get("cells", medium_cells))
        fine_cells = int(vv.get("cases", {}).get("grid_fine", {}).get("cells", fine_cells))

    # Steady RANS simpleFoam (kOmegaSSTLM, ~320k cells, snappyHexMesh + 200-300 iters)
    # Wall-time is not logged in openfoam_calibration_report.json, so we record a
    # conservative reference order-of-magnitude estimate for CPU workstation execution.
    single_aoa_ref_s = 300.0  # ~5 min per AoA (typical range: 180-600 s)
    polar_6aoa_ref_s = 1800.0  # ~30 min for a 6-AoA polar sweep (typical range: 1080-3600 s)

    return {
        "source_files": [
            "docs/data/openfoam_calibration_report.json",
            "docs/data/cfd_vv_report.json",
        ],
        "calibration_metadata": cal_meta,
        "medium_grid_cells": medium_cells,
        "fine_grid_cells": fine_cells,
        "single_aoa_reference_s": single_aoa_ref_s,
        "single_aoa_range_s": [180.0, 600.0],
        "polar_6aoa_reference_s": polar_6aoa_ref_s,
        "polar_6aoa_range_s": [1080.0, 3600.0],
        "note": (
            "Order-of-magnitude reference wall-time for OpenFOAM v1912 steady RANS "
            "(blockMesh + snappyHexMesh + simpleFoam kOmegaSSTLM, ~322k cells, 200-300 iterations) "
            "on a standard CPU workstation, as wall-time was not logged in openfoam_calibration_report.json."
        ),
    }


def run_compute_cost_benchmark(repeats: int = 5, duration_s: float = 6.0) -> Dict[str, Any]:
    adapter = OrigamiAdapter()
    cal_prof = load_calibration_profile()
    vlm = VLMSolver(device="cpu", calibration=cal_prof)
    bench = DeterministicFlightBenchmark(
        duration_s=duration_s,
        dt=0.002,
        device="cpu",
        vlm_solver=vlm,
        perturbation_weight=0.25,
    )
    rob = RobustnessEvaluator(benchmark=bench, duration_s=duration_s, dt=0.002, device="cpu")

    ref_designs = reference_hand_designs()
    compiled: Dict[str, Any] = {}
    folded_map: Dict[str, Any] = {}
    for name, cfg in ref_designs.items():
        cand = adapter.compile_candidate(cfg, candidate_id=name)
        ok, reasons = validate_tier0(cand)
        if not ok:
            raise RuntimeError(f"Reference design '{name}' failed validate_tier0: {reasons}")
        compiled[name] = cand
        folded_map[name] = fold_genome(cand.raw_genome, paper_gsm=float(cand.config.paper_gsm))

    def _run_vlm(name: str, cand: Any, n_span: int, n_chord: int) -> Any:
        geom = cand.geometry
        folded = folded_map[name]
        return vlm.evaluate_mesh(
            faces=folded.faces,
            cg_m=geom.cg_m,
            ref_area_m2=geom.planform_area_m2 or geom.wing_area_m2,
            ref_chord_m=geom.chord_m,
            ref_span_m=geom.wingspan_m,
            speed_mps=8.0,
            elevon_deg=0.0,
            dihedral_deg=float(getattr(cand.config, "dihedral_deg", 0.0)),
            n_span=n_span,
            n_chord=n_chord,
        )

    stage_specs = [
        (
            "stage1_origami_compile",
            "Stage 1: Origami Compile + 3D Mesh + Tier-0",
            lambda name, cfg, cand: (lambda: validate_tier0(adapter.compile_candidate(cfg, candidate_id=name))),
            max(repeats * 3, 15),
        ),
        (
            "stage2_vlm_8x4",
            "Stage 2: VLM Polar (8x4 panels)",
            lambda name, cfg, cand: (lambda: _run_vlm(name, cand, 8, 4)),
            max(repeats * 2, 10),
        ),
        (
            "stage2_vlm_10x5",
            "Stage 2: VLM Polar (10x5 panels)",
            lambda name, cfg, cand: (lambda: _run_vlm(name, cand, 10, 5)),
            max(repeats * 2, 10),
        ),
        (
            "stage2_full_deterministic",
            "Stage 2: Full Deterministic (8x4 VLM + 6DoF)",
            lambda name, cfg, cand: (lambda: bench.evaluate_candidate(cand)),
            repeats,
        ),
        (
            "stage2_5_vlm_12x6",
            "Stage 2.5: High-Res VLM Polar (12x6 panels)",
            lambda name, cfg, cand: (lambda: _run_vlm(name, cand, 12, 6)),
            max(repeats * 2, 10),
        ),
        (
            "stage2_5_high_fidelity",
            "Stage 2.5: High-Fidelity (12x6 VLM + 6DoF)",
            lambda name, cfg, cand: (lambda: bench.evaluate_high_fidelity(cand, n_span=12, n_chord=6)),
            repeats,
        ),
        (
            "stage4_robustness_16",
            "Stage 4: Robustness (12x6 VLM + 16x 6DoF)",
            lambda name, cfg, cand: (lambda: rob.evaluate(cand, seed=42)),
            repeats,
        ),
    ]

    cfd_ref = _load_openfoam_reference()
    single_aoa_ms = cfd_ref["single_aoa_reference_s"] * 1000.0
    polar_6aoa_ms = cfd_ref["polar_6aoa_reference_s"] * 1000.0

    stages_out: Dict[str, Any] = {}
    for key, label, fn_factory, n_rep in stage_specs:
        pooled_ms: List[float] = []
        per_airframe: Dict[str, Any] = {}
        for name, cfg in ref_designs.items():
            cand = compiled[name]
            samples = _time_fn(
                fn_factory(name, cfg, cand),
                repeats=n_rep,
                warmups=1,
                before_each=lambda c=cand: _clear_vlm_cache(c),
            )
            pooled_ms.extend(samples)
            per_airframe[name] = _summarize_ms(samples)

        summary = _summarize_ms(pooled_ms)
        med_ms = max(1e-6, summary["median_ms"])
        stages_out[key] = {
            "label": label,
            "summary": summary,
            "per_airframe": per_airframe,
            "speedup_vs_openfoam_single_aoa": round(single_aoa_ms / med_ms, 1),
            "speedup_vs_openfoam_6aoa_polar": round(polar_6aoa_ms / med_ms, 1),
        }

    return {
        "schema_version": "1.0",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_commit": _get_git_commit(),
        "cfd_calibration_version": str(getattr(cal_prof, "version", "unknown")),
        "environment": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "cpu_model": _get_cpu_model(),
            "cpu_logical_cores": os.cpu_count() or 1,
            "memory_total_gb": _get_memory_gb(),
            "device": "cpu",
            "flight_duration_s": float(duration_s),
            "flight_dt_s": 0.002,
        },
        "airframes": list(ref_designs.keys()),
        "repeats_base": int(repeats),
        "stages": stages_out,
        "openfoam_cfd_reference": cfd_ref,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark per-airframe compute cost across Milcy fidelities")
    parser.add_argument("--repeats", type=int, default=5, help="Base repeat count per airframe (default: 5)")
    parser.add_argument("--duration-s", type=float, default=6.0, help="6DoF simulation duration (default: 6.0)")
    parser.add_argument(
        "--output",
        type=str,
        default=str(_REPO_ROOT / "docs" / "data" / "compute_cost_benchmark.json"),
        help="Output JSON path",
    )
    args = parser.parse_args()

    report = run_compute_cost_benchmark(repeats=args.repeats, duration_s=args.duration_s)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Saved compute cost benchmark to {out_path}")
    for key, info in report["stages"].items():
        s = info["summary"]
        print(
            f"  {key:28s}: median={s['median_ms']:8.2f} ms | "
            f"mean={s['mean_ms']:8.2f} +/- {s['std_ms']:6.2f} ms | "
            f"speedup vs 1-AoA CFD={info['speedup_vs_openfoam_single_aoa']:,.0f}x | "
            f"vs 6-AoA CFD={info['speedup_vs_openfoam_6aoa_polar']:,.0f}x"
        )


if __name__ == "__main__":
    main()
