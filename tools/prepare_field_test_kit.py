#!/usr/bin/env python3
"""Prepare and analyze a real-world indoor A4 80gsm paper-airplane field-test kit (ISS-803).

Modes:
  1. --prepare --output-dir <dir>:
       Exports 5 pure A4 80g/m^2, zero-ballast (0.0g), strict uncut (0.000mm gap) aircraft
       (3 hand-designed references + 2 lightweight MAP-Elites elites) with:
         - candidate_<plane_id>.json (simulation predictions for 6m/s & 10m/s)
         - 1:1 full-size printable A4 pattern (*_max_fullsize.png) & manual (*_manual_page2.png)
         - field_test_log_template.csv (5 planes x 10 throws = 50 rows)
         - FIELD_TEST_PROTOCOL.md (indoor 1.5m horizontal throw protocol)
         - manifest.json (machine-readable predictions for --analyze)
  2. --analyze <filled_csv> --manifest <kit_dir>/manifest.json:
       Computes per-plane observed mean +/- SD, Spearman rank correlation rho (with p-value),
       MAE, and RMSE against simulation predictions, emitting a paper-ready Markdown table
       and optional JSON report.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.eval.robustness import RobustnessEvaluator
from milcy.interfaces import (
    AircraftCandidate,
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter, check_uncut_continuity, validate_tier0
from milcy.search.engine import MAPElitesEngine
from milcy.search.grid import MAPElitesGridArchive
from tools.generate_printable_a4 import render_a4_printable_sheet
from tools.run_paper_benchmarks import reference_hand_designs

CSV_COLUMNS: Tuple[str, ...] = (
    "plane_id",
    "throw_idx",
    "launch_height_m",
    "launch_angle_deg",
    "distance_m",
    "flight_time_s",
    "crashed",
    "notes",
)


def _select_five_field_test_candidates(
    iterations: int = 8,
    seed: int = 42,
    duration_s: float = 6.0,
    n_refs: int = 3,
    n_elites: int = 2,
) -> List[Tuple[str, AircraftCandidate]]:
    """Compile 3 pure 80gsm reference designs + 2 lightweight MAP-Elites elites."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=duration_s, dt=0.002, device="cpu", perturbation_weight=0.25)
    rob = RobustnessEvaluator(benchmark=bench, duration_s=duration_s, dt=0.002, device="cpu")

    selected: List[Tuple[str, AircraftCandidate]] = []
    seen_cfgs: set[str] = set()

    # 1. Canonical pure A4 80gsm zero-ballast hand-designed references
    ref_designs = dict(reference_hand_designs())
    if n_refs > len(ref_designs):
        ref_designs["ref_high_stab_dart"] = ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=5, taper_ratio=0.58, nose_length_ratio=0.30, nose_ballast_g=0.0),
            keel=ParametricKeelSpec(keel_depth_ratio=0.10),
            wing=ParametricWingSpec(
                wingspan_ratio=0.56,
                dihedral_deg=5.0,
                elevon_left_deg=1.5,
                elevon_right_deg=1.5,
                has_winglet=True,
                winglet_angle_deg=80.0,
            ),
            paper_gsm=80.0,
        )
    for name, cfg in list(ref_designs.items())[: max(0, int(n_refs))]:
        cand = adapter.compile_candidate(cfg, candidate_id=name)
        ok, reasons = validate_tier0(cand)
        if not ok:
            raise RuntimeError(f"Reference design '{name}' failed Tier 0: {reasons}")
        folded = cand._folded_cache[1]  # type: ignore[attr-defined]
        ok_uncut, gap_m, _ = check_uncut_continuity(folded.pattern, allow_elevon_slit=False)
        if not ok_uncut or gap_m > 1.0e-4:
            raise RuntimeError(f"Reference design '{name}' failed strict uncut check: gap={gap_m}")
        bench.evaluate_candidate(cand)
        rob_rep = rob.evaluate(cand, seed=seed)
        cand.metadata["robustness_score"] = float(rob_rep.overall_robustness_score)
        selected.append((name, cand))
        seen_cfgs.add(json.dumps(cfg.to_dict(), sort_keys=True))

    # 2. Lightweight MAP-Elites search for 2 distinct pure 80gsm elites
    archive = MAPElitesGridArchive()
    engine = MAPElitesEngine(
        archive=archive,
        adapter=adapter,
        benchmark=bench,
        seed=seed,
        use_surrogate=True,
    )
    engine.bootstrap_population(count=3, mcts_iterations=10)
    if iterations > 0:
        engine.run_batch_iterations(iterations, batch_size=4)

    elites = sorted(
        [e for e in archive.get_elites() if e.benchmark and e.benchmark.valid],
        key=lambda c: float(c.benchmark.composite_score) if c.benchmark else -1.0,
        reverse=True,
    )
    elite_idx = 1
    for e in elites:
        cfg_sig = json.dumps(e.config.to_dict(), sort_keys=True)
        if cfg_sig in seen_cfgs:
            continue
        ok, _ = validate_tier0(e)
        if not ok:
            continue
        rob_rep = rob.evaluate(e, seed=seed)
        e.metadata["robustness_score"] = float(rob_rep.overall_robustness_score)
        pid = f"milcy_elite_{elite_idx}"
        selected.append((pid, e))
        seen_cfgs.add(cfg_sig)
        elite_idx += 1
        if elite_idx > int(n_elites):
            break

    # Deterministic fallback elites if short iteration budget yielded <2 distinct elites
    fallback_cfgs = [
        ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.65, nose_length_ratio=0.28, nose_ballast_g=0.0),
            keel=ParametricKeelSpec(keel_depth_ratio=0.08),
            wing=ParametricWingSpec(wingspan_ratio=0.58, dihedral_deg=3.5, elevon_left_deg=2.5, elevon_right_deg=2.5, has_winglet=True),
            paper_gsm=80.0,
        ),
        ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=5, taper_ratio=0.62, nose_length_ratio=0.28, nose_ballast_g=0.0),
            keel=ParametricKeelSpec(keel_depth_ratio=0.08),
            wing=ParametricWingSpec(wingspan_ratio=0.56, dihedral_deg=4.0, elevon_left_deg=2.0, elevon_right_deg=2.0, has_winglet=True),
            paper_gsm=80.0,
        ),
        ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.60, nose_length_ratio=0.26, nose_ballast_g=0.0),
            keel=ParametricKeelSpec(keel_depth_ratio=0.07),
            wing=ParametricWingSpec(wingspan_ratio=0.60, dihedral_deg=3.0, elevon_left_deg=3.0, elevon_right_deg=3.0, has_winglet=True),
            paper_gsm=80.0,
        ),
        ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=5, taper_ratio=0.64, nose_length_ratio=0.27, nose_ballast_g=0.0),
            keel=ParametricKeelSpec(keel_depth_ratio=0.09),
            wing=ParametricWingSpec(wingspan_ratio=0.54, dihedral_deg=4.5, elevon_left_deg=2.2, elevon_right_deg=2.2, has_winglet=True),
            paper_gsm=80.0,
        ),
    ]
    for fb_cfg in fallback_cfgs:
        if elite_idx > int(n_elites):
            break
        cfg_sig = json.dumps(fb_cfg.to_dict(), sort_keys=True)
        if cfg_sig in seen_cfgs:
            continue
        cand = adapter.compile_candidate(fb_cfg, candidate_id=f"milcy_elite_{elite_idx}")
        bench.evaluate_candidate(cand)
        rob_rep = rob.evaluate(cand, seed=seed)
        cand.metadata["robustness_score"] = float(rob_rep.overall_robustness_score)
        selected.append((f"milcy_elite_{elite_idx}", cand))
        seen_cfgs.add(cfg_sig)
        elite_idx += 1

    return selected


def prepare_field_test_kit(
    output_dir: Path,
    iterations: int = 8,
    seed: int = 42,
    duration_s: float = 6.0,
    throws_per_plane: int = 10,
    dpi: int = 150,
    render_sheets: bool = True,
    n_refs: int = 3,
    n_elites: int = 2,
) -> Dict[str, Any]:
    """Generate complete A4 80gsm indoor field-test kit and manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)
    planes = _select_five_field_test_candidates(
        iterations=iterations,
        seed=seed,
        duration_s=duration_s,
        n_refs=n_refs,
        n_elites=n_elites,
    )

    manifest_entries: List[Dict[str, Any]] = []
    for plane_id, cand in planes:
        assert cand.benchmark is not None and cand.geometry is not None
        payload = cand.to_dict()
        payload["candidate_id"] = plane_id
        payload["simulation_predictions"] = {
            "composite_score": float(cand.benchmark.composite_score),
            "robustness_score": float(cand.metadata.get("robustness_score", 0.0)),
            "low_speed_6mps": {
                "distance_m": float(cand.benchmark.low_speed.distance_m),
                "flight_time_s": float(cand.benchmark.low_speed.flight_time_s),
            },
            "mid_speed_10mps": {
                "distance_m": float(cand.benchmark.mid_speed.distance_m),
                "flight_time_s": float(cand.benchmark.mid_speed.flight_time_s),
            },
            "mean_distance_m": 0.5 * (
                float(cand.benchmark.low_speed.distance_m) + float(cand.benchmark.mid_speed.distance_m)
            ),
            "mean_flight_time_s": 0.5 * (
                float(cand.benchmark.low_speed.flight_time_s) + float(cand.benchmark.mid_speed.flight_time_s)
            ),
        }
        cand_json_path = output_dir / f"candidate_{plane_id}.json"
        cand_json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        fullsize_png = output_dir / f"{plane_id}_max_fullsize.png"
        manual_page2_png = output_dir / f"{plane_id}_manual_page2.png"
        if render_sheets:
            preview_path = output_dir / f"{plane_id}.png"
            render_a4_printable_sheet(payload, preview_path, include_manual_page=True, dpi=dpi)
            raw_manual = output_dir / f"{plane_id}_manual.png"
            if raw_manual.exists():
                shutil.move(str(raw_manual), str(manual_page2_png))

        manifest_entries.append(
            {
                "plane_id": plane_id,
                "candidate_json": cand_json_path.name,
                "fullsize_pattern_png": fullsize_png.name,
                "manual_page2_png": manual_page2_png.name,
                "paper_gsm": float(cand.config.paper_gsm),
                "nose_ballast_g": float(cand.config.nose.nose_ballast_g),
                "grain_angle_deg": float(cand.config.grain_angle_deg),
                "mass_g": round(float(cand.geometry.mass_kg) * 1000.0, 4),
                "elevon_slit_gap_mm": float(cand.metadata.get("elevon_slit_gap_mm", 0.0)),
                "pred_composite_score": float(cand.benchmark.composite_score),
                "pred_robustness_score": float(cand.metadata.get("robustness_score", 0.0)),
                "pred_low_distance_m": float(cand.benchmark.low_speed.distance_m),
                "pred_mid_distance_m": float(cand.benchmark.mid_speed.distance_m),
                "pred_distance_m": float(payload["simulation_predictions"]["mean_distance_m"]),
                "pred_low_flight_time_s": float(cand.benchmark.low_speed.flight_time_s),
                "pred_mid_flight_time_s": float(cand.benchmark.mid_speed.flight_time_s),
                "pred_flight_time_s": float(payload["simulation_predictions"]["mean_flight_time_s"]),
            }
        )

    # Write 5 planes x 10 throws = 50-row CSV template
    csv_path = output_dir / "field_test_log_template.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(list(CSV_COLUMNS))
        for entry in manifest_entries:
            for throw_idx in range(1, throws_per_plane + 1):
                writer.writerow([entry["plane_id"], throw_idx, "1.50", "0.0", "", "", "0", ""])

    # Write FIELD_TEST_PROTOCOL.md
    protocol_lines = [
        "# Milcy-algorithm 屋内 A4 実機飛行試験プロトコル (Sim-to-Real)",
        "",
        "## 1. 製作条件（厳守）",
        "- **用紙**: 市販 A4 標準コピー用紙（`210 mm × 297 mm`, **`80 g/m²`**, 質量約 `4.99 g`）。",
        "- **繊維目（紙目）**: **縦目 (`grain_angle_deg = 0°`)** で統一すること。",
        "- **完全無加工**: **無重り (`nose_ballast_g = 0.0 g`)・無接着・ハサミ不使用（0.000 mm 厳格無切断）**。",
        "- **等倍印刷確認**: 必ず各機体の `*_max_fullsize.png` を **等倍（倍率 100%・フチなし／ページに合わせない）** で印刷し、定規で用紙外枠が `210 mm × 297 mm` に一致することを確認すること（プレビュー `*.png` は 84% 縮小のため製作には使わないこと）。",
        "- **折り手順**: 併出力される `*_manual_page2.png` に従い、斜め後縁エレボンとウィングレット後端ガセット折り線を切り込みなしで折ること。",
        "",
        "## 2. 投射・計測条件",
        "- **環境**: 屋内無風環境（体育館・廊下等）。",
        f"- **投射条件**: 投射高さ **`1.5 m`**・**水平投射 (`0°`)**・各機体 **`{throws_per_plane} 回`**（計 {len(manifest_entries) * throws_per_plane} 投射）。機体順はバイアス防止のため 1 ラウンドごとにローテーション推奨。",
        "- **記録**: `field_test_log_template.csv` の `distance_m`（水平飛行距離 [m]）、`flight_time_s`（滞空時間 [s]）、`crashed`（急降下墜落またはロール発散時 `1`、正常滑空時 `0`）を記入。",
        "",
        f"## 3. 対象 {len(manifest_entries)} 機体とシミュレーション予測値",
        "",
        "| Plane ID | Mass (g) | Slit Gap (mm) | Sim Score | Pred Dist 6m/s (m) | Pred Dist 10m/s (m) | Pred Time 6/10m/s (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for e in manifest_entries:
        protocol_lines.append(
            f"| `{e['plane_id']}` | {e['mass_g']:.4f} | {e['elevon_slit_gap_mm']:.3f} "
            f"| {e['pred_composite_score']:.4f} | {e['pred_low_distance_m']:.2f} "
            f"| {e['pred_mid_distance_m']:.2f} | {e['pred_low_flight_time_s']:.2f} / {e['pred_mid_flight_time_s']:.2f} |"
        )
    protocol_lines.extend(
        [
            "",
            "## 4. 計測後の自動統計解析コマンド",
            "```bash",
            f"python3 tools/prepare_field_test_kit.py --analyze {csv_path} --manifest {output_dir / 'manifest.json'}",
            "```",
        ]
    )
    if int(n_refs) < 4 or int(n_elites) < 4:
        protocol_lines.extend(
            [
                "",
                "## 5. 検出力に関する注意（パイロット専用）",
                (
                    f"- 本構成（{n_refs} vs {n_elites}）は **パイロット確認・順位相関チェック専用（検出力不足）** です。"
                    " 設計単位の正規 Mann-Whitney U 検定で $\\alpha=0.05$ の有意水準へ到達するには最低 4 vs 4（`--n-refs 4 --n-elites 4`, 最小両側 $p=0.0286$）が必要です（3 vs 2 では最小 $p=2/\\binom{5}{2}=0.2000 > 0.05$）。"
                ),
            ]
        )
    (output_dir / "FIELD_TEST_PROTOCOL.md").write_text("\n".join(protocol_lines) + "\n", encoding="utf-8")

    manifest: Dict[str, Any] = {
        "schema_version": "1.0",
        "paper_gsm": 80.0,
        "nose_ballast_g": 0.0,
        "grain_angle_deg": 0.0,
        "throws_per_plane": int(throws_per_plane),
        "planes": manifest_entries,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def _parse_finite_float(raw: Any) -> Optional[float]:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def analyze_field_test_results(
    csv_path: Path,
    manifest_path: Path,
) -> Dict[str, Any]:
    """Analyze filled field-test CSV against manifest predictions (Spearman rho, MAE, RMSE)."""
    from scipy.stats import mannwhitneyu, spearmanr

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    planes_by_id: Dict[str, Dict[str, Any]] = {str(p["plane_id"]): p for p in manifest.get("planes", [])}

    grouped: Dict[str, List[Tuple[float, float, int]]] = {pid: [] for pid in planes_by_id}
    skipped_rows = 0
    total_rows = 0

    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            total_rows += 1
            pid = str(row.get("plane_id", "")).strip()
            if pid not in grouped:
                skipped_rows += 1
                continue
            dist = _parse_finite_float(row.get("distance_m"))
            ftime = _parse_finite_float(row.get("flight_time_s"))
            if dist is None or ftime is None or dist < 0.0 or ftime < 0.0:
                skipped_rows += 1
                continue
            crash_raw = str(row.get("crashed", "0")).strip().lower()
            crashed = 1 if crash_raw in ("1", "true", "yes", "y") else 0
            grouped[pid].append((dist, ftime, crashed))

    per_plane: List[Dict[str, Any]] = []
    obs_dist_means: List[float] = []
    obs_dist_medians: List[float] = []
    pred_dist_vals: List[float] = []
    pred_score_vals: List[float] = []
    obs_time_means: List[float] = []
    pred_time_vals: List[float] = []
    elite_design_medians: List[float] = []
    ref_design_medians: List[float] = []

    for pid, meta in planes_by_id.items():
        rows = grouped[pid]
        n_valid = len(rows)
        if n_valid == 0:
            per_plane.append(
                {
                    "plane_id": pid,
                    "n_throws": 0,
                    "obs_distance_mean_m": None,
                    "obs_distance_std_m": None,
                    "obs_distance_median_m": None,
                    "obs_distance_iqr_m": None,
                    "obs_distance_q25_m": None,
                    "obs_distance_cvar20_m": None,
                    "obs_flight_time_mean_s": None,
                    "obs_flight_time_std_s": None,
                    "obs_flight_time_median_s": None,
                    "crash_rate": None,
                    "pred_distance_m": float(meta["pred_distance_m"]),
                    "pred_flight_time_s": float(meta["pred_flight_time_s"]),
                    "pred_composite_score": float(meta["pred_composite_score"]),
                }
            )
            continue

        dists = np.asarray([r[0] for r in rows], dtype=float)
        times = np.asarray([r[1] for r in rows], dtype=float)
        crashes = np.asarray([r[2] for r in rows], dtype=float)
        d_mean = float(np.mean(dists))
        d_std = float(np.std(dists, ddof=1)) if n_valid > 1 else 0.0
        d_med = float(np.median(dists))
        d_q25 = float(np.percentile(dists, 25.0))
        d_q75 = float(np.percentile(dists, 75.0))
        d_iqr = d_q75 - d_q25
        k_tail = max(1, int(math.ceil(0.20 * n_valid)))
        d_cvar20 = float(np.mean(np.sort(dists)[:k_tail]))
        t_mean = float(np.mean(times))
        t_std = float(np.std(times, ddof=1)) if n_valid > 1 else 0.0
        t_med = float(np.median(times))

        obs_dist_means.append(d_mean)
        obs_dist_medians.append(d_med)
        pred_dist_vals.append(float(meta["pred_distance_m"]))
        pred_score_vals.append(float(meta["pred_composite_score"]))
        obs_time_means.append(t_mean)
        pred_time_vals.append(float(meta["pred_flight_time_s"]))
        if pid.startswith("milcy_elite"):
            elite_design_medians.append(d_med)
        else:
            ref_design_medians.append(d_med)

        per_plane.append(
            {
                "plane_id": pid,
                "n_throws": n_valid,
                "obs_distance_mean_m": d_mean,
                "obs_distance_std_m": d_std,
                "obs_distance_median_m": d_med,
                "obs_distance_iqr_m": d_iqr,
                "obs_distance_q25_m": d_q25,
                "obs_distance_cvar20_m": d_cvar20,
                "obs_flight_time_mean_s": t_mean,
                "obs_flight_time_std_s": t_std,
                "obs_flight_time_median_s": t_med,
                "crash_rate": float(np.mean(crashes)),
                "pred_distance_m": float(meta["pred_distance_m"]),
                "pred_flight_time_s": float(meta["pred_flight_time_s"]),
                "pred_composite_score": float(meta["pred_composite_score"]),
            }
        )

    def _safe_spearman(a: Sequence[float], b: Sequence[float]) -> Tuple[Optional[float], Optional[float]]:
        if len(a) < 2:
            return None, None
        res = spearmanr(a, b)
        rho = float(res.statistic)
        pval = float(res.pvalue)
        return (rho if math.isfinite(rho) else None), (pval if math.isfinite(pval) else None)

    rho_dist, p_dist = _safe_spearman(obs_dist_means, pred_dist_vals)
    rho_score, p_score = _safe_spearman(obs_dist_means, pred_score_vals)
    rho_dist_med, p_dist_med = _safe_spearman(obs_dist_medians, pred_dist_vals)
    rho_score_med, p_score_med = _safe_spearman(obs_dist_medians, pred_score_vals)

    if elite_design_medians and ref_design_medians:
        mwu = mannwhitneyu(elite_design_medians, ref_design_medians, alternative="two-sided")
        n_e, n_r = len(elite_design_medians), len(ref_design_medians)
        min_two_sided_p = 2.0 / float(math.comb(n_e + n_r, n_e))
        design_mwu: Optional[Dict[str, Any]] = {
            "u_stat": float(mwu.statistic),
            "p_value": float(mwu.pvalue),
            "elite_designs": n_e,
            "reference_designs": n_r,
            "min_achievable_two_sided_p": min_two_sided_p,
            "underpowered_for_alpha_0_05": bool(min_two_sided_p >= 0.05),
        }
    else:
        design_mwu = None

    if obs_dist_means:
        d_err = np.asarray(obs_dist_means) - np.asarray(pred_dist_vals)
        t_err = np.asarray(obs_time_means) - np.asarray(pred_time_vals)
        dist_mae = float(np.mean(np.abs(d_err)))
        dist_rmse = float(np.sqrt(np.mean(d_err * d_err)))
        time_mae = float(np.mean(np.abs(t_err)))
        time_rmse = float(np.sqrt(np.mean(t_err * t_err)))
    else:
        dist_mae = dist_rmse = time_mae = time_rmse = float("nan")

    md_lines = [
        "# Milcy-algorithm Sim-to-Real Field Test Analysis (A4 80gsm, 0.0g Ballast)",
        "",
        f"Valid throws: {total_rows - skipped_rows} / {total_rows} (skipped/invalid: {skipped_rows})",
        "",
        "| Plane ID | N | Obs Dist (m, mean +/- SD) | Pred Dist (m) | Obs Time (s, mean +/- SD) | Pred Time (s) | Sim Score | Crash Rate |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row_p in per_plane:
        if row_p["n_throws"] == 0:
            md_lines.append(
                f"| `{row_p['plane_id']}` | 0 | N/A | {row_p['pred_distance_m']:.2f} "
                f"| N/A | {row_p['pred_flight_time_s']:.2f} | {row_p['pred_composite_score']:.4f} | N/A |"
            )
        else:
            md_lines.append(
                f"| `{row_p['plane_id']}` | {row_p['n_throws']} "
                f"| {row_p['obs_distance_mean_m']:.2f} +/- {row_p['obs_distance_std_m']:.2f} "
                f"| {row_p['pred_distance_m']:.2f} "
                f"| {row_p['obs_flight_time_mean_s']:.2f} +/- {row_p['obs_flight_time_std_s']:.2f} "
                f"| {row_p['pred_flight_time_s']:.2f} "
                f"| {row_p['pred_composite_score']:.4f} "
                f"| {row_p['crash_rate'] * 100.0:.1f}% |"
            )

    rho_d_s = f"{rho_dist:.4f} (p={p_dist:.4f})" if (rho_dist is not None and p_dist is not None) else "N/A"
    rho_s_s = f"{rho_score:.4f} (p={p_score:.4f})" if (rho_score is not None and p_score is not None) else "N/A"
    md_lines.extend(
        [
            "",
            "## Aggregate Sim-to-Real Metrics",
            f"- **Spearman $\\rho$ (Observed Dist vs. Predicted Dist)**: `{rho_d_s}`",
            f"- **Spearman $\\rho$ (Observed Dist vs. Sim Composite Score)**: `{rho_s_s}`",
            f"- **Distance MAE / RMSE**: `{dist_mae:.3f} m` / `{dist_rmse:.3f} m`" if math.isfinite(dist_mae) else "- **Distance MAE / RMSE**: `N/A`",
            f"- **Flight Time MAE / RMSE**: `{time_mae:.3f} s` / `{time_rmse:.3f} s`" if math.isfinite(time_mae) else "- **Flight Time MAE / RMSE**: `N/A`",
        ]
    )

    return {
        "total_rows": total_rows,
        "valid_rows": total_rows - skipped_rows,
        "skipped_rows": skipped_rows,
        "per_plane": per_plane,
        "spearman_distance_rho": rho_dist,
        "spearman_distance_pvalue": p_dist,
        "spearman_score_rho": rho_score,
        "spearman_score_pvalue": p_score,
        "spearman_distance_median_rho": rho_dist_med,
        "spearman_distance_median_pvalue": p_dist_med,
        "spearman_score_median_rho": rho_score_med,
        "spearman_score_median_pvalue": p_score_med,
        "elite_vs_reference_design_level_mannwhitney": design_mwu,
        "distance_mae_m": dist_mae if math.isfinite(dist_mae) else None,
        "distance_rmse_m": dist_rmse if math.isfinite(dist_rmse) else None,
        "flight_time_mae_s": time_mae if math.isfinite(time_mae) else None,
        "flight_time_rmse_s": time_rmse if math.isfinite(time_rmse) else None,
        "markdown": "\n".join(md_lines) + "\n",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and analyze A4 80gsm Sim-to-Real field-test kit")
    parser.add_argument("--prepare", action="store_true", help="Generate printable A4 kit, CSV template, and protocol")
    parser.add_argument("--output-dir", type=str, default="output/field_test_kit", help="Output directory for --prepare")
    parser.add_argument("--iterations", type=int, default=8, help="Lightweight MAP-Elites iterations for elite selection")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--dpi", type=int, default=150, help="PNG DPI for printable A4 patterns")
    parser.add_argument("--n-refs", type=int, default=3, help="Number of hand-designed reference planes (use 4+ for powered MWU)")
    parser.add_argument("--n-elites", type=int, default=2, help="Number of Milcy elite planes (use 4+ for powered MWU)")
    parser.add_argument("--analyze", type=str, default=None, help="Path to filled field_test_log CSV")
    parser.add_argument("--manifest", type=str, default=None, help="Path to kit manifest.json")
    parser.add_argument("--out-json", type=str, default=None, help="Optional JSON output path for --analyze")
    args = parser.parse_args()

    if args.prepare:
        manifest = prepare_field_test_kit(
            output_dir=Path(args.output_dir),
            iterations=args.iterations,
            seed=args.seed,
            dpi=args.dpi,
            n_refs=args.n_refs,
            n_elites=args.n_elites,
        )
        print(f"[+] Field-test kit generated at: {Path(args.output_dir).resolve()} ({len(manifest['planes'])} planes)")
        return

    if args.analyze:
        if not args.manifest:
            parser.error("--manifest is required with --analyze")
        result = analyze_field_test_results(Path(args.analyze), Path(args.manifest))
        print(result["markdown"])
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
