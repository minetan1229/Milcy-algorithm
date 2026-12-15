#!/usr/bin/env python3
"""Active CFD spot-audit & Issue #146 [5-1] Elite-vs-Control reward-hacking audit CLI.

Supports:
  1. Legacy spot-audit API (`prepare_and_audit_elites`) and `--summary-json` CLI.
  2. Issue #146 `prepare-audit`: deterministically select Top-K elites + N random archive controls
     (from `--summary-json` or a reproducible `strict_v2` search), compute exact calibrated VLM
     predictions at each audit operating point, and generate OpenFOAM cases + manifest.
  3. Issue #146 `analyze-audit`: pair completed OpenFOAM results (from case directories or an
     external runner JSONL) against VLM predictions and run Mann-Whitney U, Welch's t-test,
     two-sided permutation tests, Cohen's d, rank-biserial r, and Spearman/Kendall rank tests
     to detect systematic VLM-CFD error inflation (reward hacking) on elites vs controls.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
from scipy.stats import kendalltau, mannwhitneyu, spearmanr, ttest_ind

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.flight_6dof import evaluate_attached_aero
from milcy.aero.vlm import VLMPolar, VLMSolver, load_calibration_profile
from milcy.cfd.openfoam_case import generate_openfoam_case, parse_openfoam_force_coeffs
from milcy.cfd.stl_export import export_candidate_to_stl
from milcy.interfaces import AircraftCandidate, ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.mcts import MCTSOrigamiGenerator
from milcy.search.mutation import mutate_parametric_config


def _build_cfg(cfg_d: Dict[str, Any]) -> ParametricOrigamiConfig:
    return ParametricOrigamiConfig.from_dict(cfg_d)


def predict_calibrated_vlm_at_point(
    polar: VLMPolar,
    alpha_deg: float,
    speed_mps: float,
) -> Dict[str, float]:
    """Evaluate calibrated attached-flow VLM (CL, CD, Cm, L/D) with exact 6-DoF parity."""
    p_spd = polar.with_speed_rescaled_cd0(float(speed_mps))
    a_rad = math.radians(float(alpha_deg))
    cl_lin = float(p_spd.cl0) + float(p_spd.cl_alpha) * a_rad
    cm_lin = float(p_spd.cm0) + float(p_spd.cm_alpha) * a_rad
    cl_alpha_eff = float(p_spd.cl_alpha) if abs(float(p_spd.cl_alpha)) > 1.0e-6 else 1.0
    x_ac_rel = float(p_spd.cm_alpha) / cl_alpha_eff
    cl_att, _, cd_att, cm_att = evaluate_attached_aero(
        alpha=a_rad,
        cl_lin=cl_lin,
        cm_lin=cm_lin,
        cd0=float(p_spd.cd0),
        induced_k=float(p_spd.induced_k),
        polhamus_kv=float(p_spd.polhamus_kv),
        x_ac_rel=x_ac_rel,
        polhamus_cm_coeff=float(p_spd.polhamus_cm_coeff),
        cl_max=float(p_spd.cl_max),
    )
    cl_f = float(cl_att)
    cd_f = float(cd_att)
    cm_f = float(cm_att)
    return {
        "cl": cl_f,
        "cd": cd_f,
        "cm_pitch": cm_f,
        "ld": cl_f / max(cd_f, 1.0e-6),
    }


def prepare_and_audit_elites(
    summary_json: Path,
    cfd_root: Path,
    top_k: int = 3,
    alphas_deg: List[float] | None = None,
    speeds_mps: List[float] | None = None,
    thickness_m: float = 0.0008,
) -> Dict[str, Any]:
    """Generate STL + OpenFOAM sweep cases for top-k elites and parse completed results if present."""
    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    elites = summary.get("top_results", [])[:top_k]
    alphas = alphas_deg or [0.0, 4.0, 8.0, 14.0]
    speeds = speeds_mps or [6.0, 10.0]

    adapter = OrigamiAdapter()
    report_items: List[Dict[str, Any]] = []
    for rank, entry in enumerate(elites, start=1):
        cid = str(entry["candidate_id"])
        cfg = _build_cfg(entry["config"])
        cand = adapter.compile_candidate(cfg, candidate_id=cid)
        if cand.geometry is None:
            continue
        elite_dir = cfd_root / f"rank{rank}_{cid}"
        stl_path, meta_path = export_candidate_to_stl(cand, elite_dir, thickness_m=thickness_m)

        cases: List[Dict[str, Any]] = []
        for u in speeds:
            for a in alphas:
                solver = "pimpleFoam" if abs(a) >= 12.0 else "simpleFoam"
                a_tag = f"{a:+.0f}" if abs(a - round(a)) < 1.0e-6 else f"{a:+.2f}".rstrip("0").rstrip(".").replace(".", "p")
                cdir = elite_dir / f"u{u:.0f}_a{a_tag}_{solver}"

                coeff_file = cdir / "postProcessing" / "forceCoeffs" / "0" / "coefficient.dat"
                if not coeff_file.exists():
                    generate_openfoam_case(
                        stl_path=stl_path,
                        case_dir=cdir,
                        speed_mps=u,
                        alpha_deg=a,
                        cg_m=cand.geometry.cg_m,
                        ref_area_m2=cand.geometry.planform_area_m2 or cand.geometry.wing_area_m2,
                        ref_chord_m=cand.geometry.chord_m,
                        solver=solver,
                        turbulence_model="kOmegaSSTLM",
                    )
                parsed = (
                    parse_openfoam_force_coeffs(
                        coeff_file,
                        ref_chord_m=cand.geometry.chord_m,
                        ref_span_m=cand.geometry.wingspan_m,
                    )
                    if coeff_file.exists()
                    else None
                )
                cases.append(
                    {
                        "speed_mps": u,
                        "alpha_deg": a,
                        "solver": solver,
                        "case_dir": str(cdir),
                        "cfd_result": parsed,
                    }
                )
        report_items.append(
            {
                "rank": rank,
                "candidate_id": cid,
                "stl_path": str(stl_path),
                "meta_path": str(meta_path),
                "vlm_polar": entry.get("vlm_polar", {}),
                "cases": cases,
            }
        )

    out_report = {"summary_source": str(summary_json), "elites": report_items}
    cfd_root.mkdir(parents=True, exist_ok=True)
    (cfd_root / "cfd_audit_manifest.json").write_text(
        json.dumps(out_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return out_report


def _cfg_signature(cfg: ParametricOrigamiConfig) -> Tuple[Any, ...]:
    def _flatten(obj: Any) -> List[Any]:
        if isinstance(obj, dict):
            out: List[Any] = []
            for k in sorted(obj.keys()):
                out.extend(_flatten(obj[k]))
            return out
        if isinstance(obj, bool):
            return [obj]
        if isinstance(obj, (int, float)):
            return [round(float(obj), 4)]
        return [str(obj)]

    return tuple(_flatten(cfg.to_dict()))


def sample_elites_and_controls(
    *,
    n_elites: int = 10,
    n_controls: int = 10,
    eval_budget: int = 200,
    seed: int = 42,
    strict_v2: bool = True,
    summary_json: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Select Top-K distinct valid elites and N random valid non-elite control airframes.

    If `summary_json` is provided and contains both elites and archive entries, selects from it;
    otherwise runs a deterministic `strict_v2` evolutionary/archive sampling sweep.
    """
    adapter = OrigamiAdapter(strict_v2=bool(strict_v2))
    cal = load_calibration_profile()
    benchmark = DeterministicFlightBenchmark(device="cpu", vlm_solver=VLMSolver(device="cpu", calibration=cal))
    rng = np.random.default_rng(int(seed))

    scored_pool: List[Dict[str, Any]] = []
    seen_sigs: set[Tuple[float, ...]] = set()

    if summary_json is not None and summary_json.exists():
        raw = json.loads(summary_json.read_text(encoding="utf-8"))
        entries = list(raw.get("top_results", [])) + list(raw.get("archive", [])) + list(raw.get("all_results", []))
        for idx, e in enumerate(entries):
            cfg_d = e.get("config")
            if not isinstance(cfg_d, dict):
                continue
            cfg = _build_cfg(cfg_d)
            sig = _cfg_signature(cfg)
            if sig in seen_sigs:
                continue
            cid = str(e.get("candidate_id", f"sum_{idx:04d}"))
            cand = adapter.compile_candidate(cfg, candidate_id=cid)
            if cand.geometry is None or not bool(cand.metadata.get("tier0_valid", True)):
                continue
            seen_sigs.add(sig)
            obj = float(e.get("objective", e.get("composite_score", e.get("score", 0.0))))
            scored_pool.append({"candidate_id": cid, "config": cfg.to_dict(), "objective": obj})
    else:
        import random

        py_rng = random.Random(int(seed))
        mcts = MCTSOrigamiGenerator(adapter=adapter, seed=int(seed))
        target_pool = max(int(eval_budget), n_elites + n_controls)
        seed_cands = mcts.search_valid_candidates(
            iterations=max(40, target_pool * 2),
            top_k=max(12, n_elites + n_controls),
        )
        candidates_to_eval: List[ParametricOrigamiConfig] = [c.config for c in seed_cands if c.config is not None]
        if not candidates_to_eval:
            candidates_to_eval = [ParametricOrigamiConfig()]
        # Expand with random mutations up to eval_budget * 3 attempts
        max_attempts = max(target_pool * 4, (n_elites + n_controls) * 6)
        while len(candidates_to_eval) < max_attempts:
            parent = candidates_to_eval[py_rng.randrange(len(candidates_to_eval))]
            candidates_to_eval.append(mutate_parametric_config(parent, mutation_rate=0.35, rng=py_rng, strict_v2=bool(strict_v2)))

        for idx, cfg in enumerate(candidates_to_eval):
            sig = _cfg_signature(cfg)
            if sig in seen_sigs:
                continue
            cid = f"pool_{seed}_{idx:04d}"
            cand = adapter.compile_candidate(cfg, candidate_id=cid)
            if cand.geometry is None or not bool(cand.metadata.get("tier0_valid", True)):
                continue
            res = benchmark.evaluate_candidate(cand)
            if not res.valid or not math.isfinite(float(res.composite_score)):
                continue
            seen_sigs.add(sig)
            scored_pool.append(
                {
                    "candidate_id": cid,
                    "config": cfg.to_dict(),
                    "objective": float(res.composite_score),
                    "range_m": float(res.mid_speed.distance_m),
                    "glide_ratio": float(res.mid_speed.max_ld_ratio),
                }
            )
            if len(scored_pool) >= target_pool:
                break

    scored_pool.sort(key=lambda x: float(x["objective"]), reverse=True)
    elites = scored_pool[: int(n_elites)]
    remaining = scored_pool[int(n_elites) :]
    if len(remaining) <= int(n_controls):
        controls = remaining
    else:
        chosen_idx = sorted(int(i) for i in rng.choice(len(remaining), size=int(n_controls), replace=False))
        controls = [remaining[i] for i in chosen_idx]
    return elites, controls


def prepare_elite_vs_control_audit(
    cfd_root: Path,
    *,
    n_elites: int = 10,
    n_controls: int = 10,
    eval_budget: int = 200,
    seed: int = 42,
    strict_v2: bool = True,
    summary_json: Optional[Path] = None,
    speed_mps: float = 8.0,
    alpha_deg: float = 6.0,
    thickness_m: float = 0.0008,
    surface_refinement_level: int = 6,
    edge_refinement_level: int = 7,
    n_surface_layers: int = 10,
    turbulence_model: str = "kOmegaSSTLM",
    generate_cases: bool = True,
) -> Dict[str, Any]:
    """Prepare 10 elites + 10 random controls with calibrated VLM predictions & OpenFOAM cases."""
    elites, controls = sample_elites_and_controls(
        n_elites=n_elites,
        n_controls=n_controls,
        eval_budget=eval_budget,
        seed=seed,
        strict_v2=strict_v2,
        summary_json=summary_json,
    )
    adapter = OrigamiAdapter(strict_v2=bool(strict_v2))
    cal = load_calibration_profile()
    benchmark = DeterministicFlightBenchmark(device="cpu", vlm_solver=VLMSolver(device="cpu", calibration=cal))
    cfd_root.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, Any]] = []
    for group_name, group_list in (("elite", elites), ("control", controls)):
        for idx, entry in enumerate(group_list, start=1):
            cid = str(entry["candidate_id"])
            cfg = _build_cfg(entry["config"])
            cand: AircraftCandidate = adapter.compile_candidate(cfg, candidate_id=cid)
            if cand.geometry is None:
                continue
            polar = benchmark.build_polar(cand, speed_mps=float(speed_mps))
            vlm_pred = predict_calibrated_vlm_at_point(polar, alpha_deg=float(alpha_deg), speed_mps=float(speed_mps))

            case_name = f"{group_name}_{idx:02d}_{cid}"
            case_dir = cfd_root / case_name
            stl_path: Optional[Path] = None
            if generate_cases:
                stl_dir = cfd_root / "_stl" / case_name
                stl_path, _ = export_candidate_to_stl(cand, stl_dir, thickness_m=float(thickness_m))
                generate_openfoam_case(
                    stl_path=stl_path,
                    case_dir=case_dir,
                    speed_mps=float(speed_mps),
                    alpha_deg=float(alpha_deg),
                    cg_m=cand.geometry.cg_m,
                    ref_area_m2=cand.geometry.planform_area_m2 or cand.geometry.wing_area_m2,
                    ref_chord_m=cand.geometry.chord_m,
                    solver="simpleFoam",
                    turbulence_model=turbulence_model,
                    n_surface_layers=int(n_surface_layers),
                    surface_refinement_level=int(surface_refinement_level),
                    edge_refinement_level=int(edge_refinement_level),
                )

            records.append(
                {
                    "case": case_name,
                    "group": group_name,
                    "group_rank": idx,
                    "candidate_id": cid,
                    "objective": float(entry["objective"]),
                    "speed_mps": float(speed_mps),
                    "alpha_deg": float(alpha_deg),
                    "ref_area_m2": float(cand.geometry.planform_area_m2 or cand.geometry.wing_area_m2),
                    "ref_chord_m": float(cand.geometry.chord_m),
                    "ref_span_m": float(cand.geometry.wingspan_m),
                    "cg_m": [float(x) for x in cand.geometry.cg_m],
                    "case_dir": str(case_dir),
                    "stl_path": str(stl_path) if stl_path is not None else None,
                    "config": entry["config"],
                    "vlm_pred": vlm_pred,
                    "vlm_polar_summary": {
                        "cl0": float(polar.cl0),
                        "cl_alpha": float(polar.cl_alpha),
                        "cd0": float(polar.cd0),
                        "induced_k": float(polar.induced_k),
                        "cm0": float(polar.cm0),
                        "cm_alpha": float(polar.cm_alpha),
                        "static_margin_norm": float(polar.static_margin_norm),
                    },
                }
            )

    manifest: Dict[str, Any] = {
        "schema_version": "iss146_cfd_audit_v1",
        "strict_v2": bool(strict_v2),
        "seed": int(seed),
        "speed_mps": float(speed_mps),
        "alpha_deg": float(alpha_deg),
        "n_elites": sum(1 for r in records if r["group"] == "elite"),
        "n_controls": sum(1 for r in records if r["group"] == "control"),
        "calibration": asdict(cal),
        "cases": records,
    }
    manifest_path = cfd_root / "cfd_elite_audit_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def _two_sample_stats(
    elite_vals: Sequence[float],
    control_vals: Sequence[float],
    *,
    n_permutations: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare two samples with Mann-Whitney U, Welch t-test, permutation test, and effect sizes."""
    e = np.asarray(elite_vals, dtype=float)
    c = np.asarray(control_vals, dtype=float)
    n_e, n_c = int(e.size), int(c.size)
    if n_e < 2 or n_c < 2:
        return {
            "n_elite": n_e,
            "n_control": n_c,
            "elite_mean": float(np.mean(e)) if n_e else math.nan,
            "control_mean": float(np.mean(c)) if n_c else math.nan,
            "mean_diff_elite_minus_control": math.nan,
            "mannwhitney_u": math.nan,
            "mannwhitney_p": math.nan,
            "rank_biserial_r": math.nan,
            "welch_t": math.nan,
            "welch_p": math.nan,
            "cohens_d": math.nan,
            "perm_p": math.nan,
        }

    e_mean, c_mean = float(np.mean(e)), float(np.mean(c))
    e_med, c_med = float(np.median(e)), float(np.median(c))
    e_std, c_std = float(np.std(e, ddof=1)), float(np.std(c, ddof=1))
    diff = e_mean - c_mean

    mwu = mannwhitneyu(e, c, alternative="two-sided")
    u_stat = float(mwu.statistic)
    u_p = float(mwu.pvalue)
    rank_biserial = float((2.0 * u_stat) / (n_e * n_c) - 1.0)

    if e_std == 0.0 and c_std == 0.0:
        t_stat, t_p = (0.0, 1.0) if diff == 0.0 else (math.copysign(math.inf, diff), 0.0)
    else:
        wt = ttest_ind(e, c, equal_var=False)
        t_stat = float(wt.statistic)
        t_p = float(wt.pvalue)

    pooled_var = ((n_e - 1) * (e_std ** 2) + (n_c - 1) * (c_std ** 2)) / max(n_e + n_c - 2, 1)
    pooled_sd = math.sqrt(max(pooled_var, 0.0))
    cohens_d = float(diff / pooled_sd) if pooled_sd > 1.0e-12 else 0.0

    # Deterministic two-sided permutation test on difference in means
    pooled = np.concatenate([e, c])
    rng = np.random.default_rng(int(seed))
    obs_abs = abs(diff)
    n_perm = max(100, int(n_permutations))
    exceed = 0
    for _ in range(n_perm):
        perm = rng.permutation(pooled)
        p_diff = abs(float(np.mean(perm[:n_e]) - np.mean(perm[n_e:])))
        if p_diff >= obs_abs - 1.0e-15:
            exceed += 1
    perm_p = float((exceed + 1) / (n_perm + 1))

    return {
        "n_elite": n_e,
        "n_control": n_c,
        "elite_mean": e_mean,
        "elite_median": e_med,
        "elite_std": e_std,
        "control_mean": c_mean,
        "control_median": c_med,
        "control_std": c_std,
        "mean_diff_elite_minus_control": diff,
        "mannwhitney_u": u_stat,
        "mannwhitney_p": u_p,
        "rank_biserial_r": rank_biserial,
        "welch_t": t_stat,
        "welch_p": t_p,
        "cohens_d": cohens_d,
        "perm_p": perm_p,
    }


def _load_results_jsonl(jsonl_path: Path) -> Dict[str, Dict[str, float]]:
    """Parse external OpenFOAM runner JSONL into {case_name: {cl, cd, cm_pitch, ld}}."""
    out: Dict[str, Dict[str, float]] = {}
    for raw in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        obj = json.loads(line)
        case_name = str(obj.get("case") or obj.get("case_name") or obj.get("candidate_id") or "")
        if not case_name:
            continue
        coeffs = obj.get("coeffs") if isinstance(obj.get("coeffs"), dict) else obj
        if "cl" not in coeffs or "cd" not in coeffs:
            continue
        cl = float(coeffs["cl"])
        cd = float(coeffs["cd"])
        cm_pitch = float(coeffs.get("cm_pitch", coeffs.get("cm", 0.0)))
        if not (math.isfinite(cl) and math.isfinite(cd) and math.isfinite(cm_pitch) and cd > 0.0):
            continue
        out[case_name] = {
            "cl": cl,
            "cd": cd,
            "cm_pitch": cm_pitch,
            "ld": cl / max(cd, 1.0e-6),
            "converged": float(coeffs.get("converged", 1.0)),
        }
    return out


def _find_case_force_coeffs(case_dir: Path) -> Optional[Path]:
    for rel in (
        "postProcessing/forceCoeffs/0/coefficient.dat",
        "postProcessing/forceCoeffs/0/forceCoeffs.dat",
    ):
        p = case_dir / rel
        if p.exists():
            return p
    pp = case_dir / "postProcessing" / "forceCoeffs"
    if pp.exists():
        found = sorted(pp.rglob("*.dat"))
        if found:
            return found[-1]
    return None


def analyze_elite_vs_control_cfd(
    manifest_path: Path,
    *,
    results_jsonl: Optional[Path] = None,
    out_json: Optional[Path] = None,
    out_md: Optional[Path] = None,
    alpha_level: float = 0.05,
    n_permutations: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run Issue #146 [5-1] reward-hacking & systematic-error statistical tests on CFD vs VLM."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    jsonl_map = _load_results_jsonl(results_jsonl) if results_jsonl is not None else {}

    paired: List[Dict[str, Any]] = []
    missing_cases: List[str] = []

    for rec in manifest.get("cases", []):
        case_name = str(rec["case"])
        cfd: Optional[Dict[str, float]] = jsonl_map.get(case_name)
        if cfd is None and rec.get("case_dir"):
            cfile = _find_case_force_coeffs(Path(rec["case_dir"]))
            if cfile is not None:
                parsed = parse_openfoam_force_coeffs(
                    cfile,
                    ref_chord_m=rec.get("ref_chord_m"),
                    ref_span_m=rec.get("ref_span_m"),
                )
                cfd = {
                    "cl": float(parsed["cl"]),
                    "cd": float(parsed["cd"]),
                    "cm_pitch": float(parsed["cm_pitch"]),
                    "ld": float(parsed["cl"]) / max(float(parsed["cd"]), 1.0e-6),
                    "converged": float(parsed.get("converged", 1.0)),
                }
        if cfd is None:
            missing_cases.append(case_name)
            continue

        vlm = rec["vlm_pred"]
        v_cl, v_cd, v_cm, v_ld = float(vlm["cl"]), float(vlm["cd"]), float(vlm["cm_pitch"]), float(vlm["ld"])
        c_cl, c_cd, c_cm, c_ld = float(cfd["cl"]), float(cfd["cd"]), float(cfd["cm_pitch"]), float(cfd["ld"])
        err_cl = v_cl - c_cl
        err_cd = v_cd - c_cd
        err_cm = v_cm - c_cm
        err_ld = v_ld - c_ld
        rel_err_ld = err_ld / max(abs(c_ld), 0.5)

        paired.append(
            {
                "case": case_name,
                "group": str(rec["group"]),
                "candidate_id": str(rec["candidate_id"]),
                "objective": float(rec.get("objective", 0.0)),
                "vlm": {"cl": v_cl, "cd": v_cd, "cm_pitch": v_cm, "ld": v_ld},
                "cfd": cfd,
                "signed_err": {
                    "cl": err_cl,
                    "cd": err_cd,
                    "cm_pitch": err_cm,
                    "ld": err_ld,
                    "ld_rel": rel_err_ld,
                },
                "abs_err": {
                    "cl": abs(err_cl),
                    "cd": abs(err_cd),
                    "cm_pitch": abs(err_cm),
                    "ld": abs(err_ld),
                    "ld_rel": abs(rel_err_ld),
                },
            }
        )

    elites = [p for p in paired if p["group"] == "elite"]
    controls = [p for p in paired if p["group"] == "control"]

    metrics = ("cl", "cd", "cm_pitch", "ld", "ld_rel")
    signed_tests: Dict[str, Any] = {}
    abs_tests: Dict[str, Any] = {}
    for idx_m, m in enumerate(metrics):
        signed_tests[m] = _two_sample_stats(
            [p["signed_err"][m] for p in elites],
            [p["signed_err"][m] for p in controls],
            n_permutations=n_permutations,
            seed=seed + idx_m * 17,
        )
        abs_tests[m] = _two_sample_stats(
            [p["abs_err"][m] for p in elites],
            [p["abs_err"][m] for p in controls],
            n_permutations=n_permutations,
            seed=seed + 1000 + idx_m * 17,
        )

    # Overall VLM vs CFD accuracy & rank correlation
    if len(paired) >= 3:
        v_lds = [p["vlm"]["ld"] for p in paired]
        c_lds = [p["cfd"]["ld"] for p in paired]
        sp = spearmanr(v_lds, c_lds)
        kt = kendalltau(v_lds, c_lds)
        overall = {
            "n_paired": len(paired),
            "cl_rmse": float(math.sqrt(np.mean([p["signed_err"]["cl"] ** 2 for p in paired]))),
            "cd_rmse": float(math.sqrt(np.mean([p["signed_err"]["cd"] ** 2 for p in paired]))),
            "cm_rmse": float(math.sqrt(np.mean([p["signed_err"]["cm_pitch"] ** 2 for p in paired]))),
            "ld_rmse": float(math.sqrt(np.mean([p["signed_err"]["ld"] ** 2 for p in paired]))),
            "ld_spearman_rho": float(sp.statistic),
            "ld_spearman_p": float(sp.pvalue),
            "ld_kendall_tau": float(kt.statistic),
            "ld_kendall_p": float(kt.pvalue),
        }
    else:
        overall = {"n_paired": len(paired)}

    # Reward-hacking verdict: elites systematically more over-predicted in L/D than controls
    ld_s = signed_tests["ld"]
    ld_rel_s = signed_tests["ld_rel"]
    ld_over_sig = (
        math.isfinite(float(ld_s.get("mean_diff_elite_minus_control", math.nan)))
        and float(ld_s["mean_diff_elite_minus_control"]) > 0.0
        and (
            float(ld_s["mannwhitney_p"]) < float(alpha_level)
            or float(ld_s["perm_p"]) < float(alpha_level)
        )
    )
    ld_rel_over_sig = (
        math.isfinite(float(ld_rel_s.get("mean_diff_elite_minus_control", math.nan)))
        and float(ld_rel_s["mean_diff_elite_minus_control"]) > 0.0
        and (
            float(ld_rel_s["mannwhitney_p"]) < float(alpha_level)
            or float(ld_rel_s["perm_p"]) < float(alpha_level)
        )
    )
    reward_hacking_detected = bool(ld_over_sig or ld_rel_over_sig)

    any_abs_shift = any(
        math.isfinite(float(abs_tests[m].get("mannwhitney_p", math.nan)))
        and float(abs_tests[m]["mannwhitney_p"]) < float(alpha_level)
        for m in ("cl", "cd", "cm_pitch", "ld")
    )

    verdict = (
        "insufficient_data"
        if (len(elites) < 2 or len(controls) < 2)
        else (
            "reward_hacking_detected"
            if reward_hacking_detected
            else (
                "systematic_error_shift_without_ld_inflation"
                if any_abs_shift
                else "no_significant_reward_hacking"
            )
        )
    )

    report: Dict[str, Any] = {
        "schema_version": "iss146_cfd_audit_report_v1",
        "manifest_source": str(manifest_path),
        "results_jsonl": str(results_jsonl) if results_jsonl is not None else None,
        "alpha_level": float(alpha_level),
        "n_elites_paired": len(elites),
        "n_controls_paired": len(controls),
        "missing_cases": missing_cases,
        "verdict": verdict,
        "reward_hacking_detected": reward_hacking_detected,
        "systematic_error_shift_detected": any_abs_shift,
        "overall_vlm_vs_cfd": overall,
        "signed_error_tests_vlm_minus_cfd": signed_tests,
        "abs_error_tests": abs_tests,
        "paired_cases": paired,
    }

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# Issue #146 [5-1] Elite vs. Control OpenFOAM CFD Audit Report",
            "",
            f"- **Paired cases**: Elite = {len(elites)}, Control = {len(controls)} (missing = {len(missing_cases)})",
            f"- **Verdict (`alpha={alpha_level}`)**: `{verdict}`",
        ]
        if "ld_spearman_rho" in overall:
            lines.append(
                f"- **Overall VLM vs CFD**: L/D Spearman $\\rho={overall['ld_spearman_rho']:.3f}$ "
                f"(p={overall['ld_spearman_p']:.3g}), Kendall $\\tau={overall['ld_kendall_tau']:.3f}$, "
                f"RMSE($C_L$)={overall['cl_rmse']:.4f}, RMSE($C_D$)={overall['cd_rmse']:.4f}, "
                f"RMSE($C_m$)={overall['cm_rmse']:.4f}"
            )
        lines.extend(
            [
                "",
                "## Signed Error (VLM - CFD): Reward-Hacking Bias Test",
                "",
                "| Metric | Elite Mean | Control Mean | Elite Med | Control Med | Diff (E - C) | MWU p | Welch p | Perm p | Cohen d |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for m in metrics:
            s = signed_tests[m]
            lines.append(
                f"| `{m}` | {s['elite_mean']:+.4f} | {s['control_mean']:+.4f} | "
                f"{s['elite_median']:+.4f} | {s['control_median']:+.4f} | "
                f"{s['mean_diff_elite_minus_control']:+.4f} | {s['mannwhitney_p']:.4g} | "
                f"{s['welch_p']:.4g} | {s['perm_p']:.4g} | {s['cohens_d']:+.3f} |"
            )
        lines.extend(
            [
                "",
                "## Absolute Error |VLM - CFD|: Accuracy Degradation Test",
                "",
                "| Metric | Elite Mean | Control Mean | Elite Med | Control Med | Diff (E - C) | MWU p | Welch p | Perm p | Cohen d |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for m in metrics:
            s = abs_tests[m]
            lines.append(
                f"| `{m}` | {s['elite_mean']:.4f} | {s['control_mean']:.4f} | "
                f"{s['elite_median']:.4f} | {s['control_median']:.4f} | "
                f"{s['mean_diff_elite_minus_control']:+.4f} | {s['mannwhitney_p']:.4g} | "
                f"{s['welch_p']:.4g} | {s['perm_p']:.4g} | {s['cohens_d']:+.3f} |"
            )
        out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return report


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Prepare and audit Milcy elites vs controls with OpenFOAM CFD")
    sub = parser.add_subparsers(dest="cmd")

    p_prep = sub.add_parser("prepare-audit", help="Issue #146: prepare 10 elites + 10 random controls for CFD audit")
    p_prep.add_argument("--cfd-dir", type=str, default="output/cfd_elite_audit")
    p_prep.add_argument("--summary-json", type=str, default=None)
    p_prep.add_argument("--n-elites", type=int, default=10)
    p_prep.add_argument("--n-controls", type=int, default=10)
    p_prep.add_argument("--eval-budget", type=int, default=200)
    p_prep.add_argument("--seed", type=int, default=42)
    p_prep.add_argument("--no-strict-v2", action="store_true")
    p_prep.add_argument("--speed-mps", type=float, default=8.0)
    p_prep.add_argument("--alpha-deg", type=float, default=6.0)
    p_prep.add_argument("--thickness-m", type=float, default=0.0008)
    p_prep.add_argument("--surface-refinement-level", type=int, default=6)
    p_prep.add_argument("--edge-refinement-level", type=int, default=7)
    p_prep.add_argument("--n-surface-layers", type=int, default=10)

    p_ana = sub.add_parser("analyze-audit", help="Issue #146: run reward-hacking statistical tests on CFD results")
    p_ana.add_argument("--manifest", type=str, required=True)
    p_ana.add_argument("--results-jsonl", type=str, default=None)
    p_ana.add_argument("--out-json", type=str, default="docs/data/cfd_elite_audit_report.json")
    p_ana.add_argument("--out-md", type=str, default=None)
    p_ana.add_argument("--alpha-level", type=float, default=0.05)
    p_ana.add_argument("--n-permutations", type=int, default=10000)
    p_ana.add_argument("--seed", type=int, default=42)

    # Legacy flags (when no subcommand is given)
    parser.add_argument("--summary-json", type=str, default=None)
    parser.add_argument("--cfd-dir", type=str, default="output/cfd_audit")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--thickness-m", type=float, default=0.0008)

    args = parser.parse_args(argv)
    if args.cmd == "prepare-audit":
        manifest = prepare_elite_vs_control_audit(
            Path(args.cfd_dir),
            n_elites=args.n_elites,
            n_controls=args.n_controls,
            eval_budget=args.eval_budget,
            seed=args.seed,
            strict_v2=not args.no_strict_v2,
            summary_json=Path(args.summary_json) if args.summary_json else None,
            speed_mps=args.speed_mps,
            alpha_deg=args.alpha_deg,
            thickness_m=args.thickness_m,
            surface_refinement_level=args.surface_refinement_level,
            edge_refinement_level=args.edge_refinement_level,
            n_surface_layers=args.n_surface_layers,
        )
        print(
            json.dumps(
                {
                    "n_elites": manifest["n_elites"],
                    "n_controls": manifest["n_controls"],
                    "manifest": str(Path(args.cfd_dir) / "cfd_elite_audit_manifest.json"),
                },
                indent=2,
            )
        )
        return

    if args.cmd == "analyze-audit":
        rep = analyze_elite_vs_control_cfd(
            Path(args.manifest),
            results_jsonl=Path(args.results_jsonl) if args.results_jsonl else None,
            out_json=Path(args.out_json) if args.out_json else None,
            out_md=Path(args.out_md) if args.out_md else None,
            alpha_level=args.alpha_level,
            n_permutations=args.n_permutations,
            seed=args.seed,
        )
        print(
            json.dumps(
                {
                    "verdict": rep["verdict"],
                    "n_elites_paired": rep["n_elites_paired"],
                    "n_controls_paired": rep["n_controls_paired"],
                    "reward_hacking_detected": rep["reward_hacking_detected"],
                    "out_json": args.out_json,
                },
                indent=2,
            )
        )
        return

    if not args.summary_json:
        parser.error("Provide either a subcommand ('prepare-audit' / 'analyze-audit') or '--summary-json'.")
    rep = prepare_and_audit_elites(
        Path(args.summary_json), Path(args.cfd_dir), top_k=args.top_k, thickness_m=args.thickness_m
    )
    print(
        json.dumps(
            {
                "prepared_elites": len(rep["elites"]),
                "manifest": str(Path(args.cfd_dir) / "cfd_audit_manifest.json"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
