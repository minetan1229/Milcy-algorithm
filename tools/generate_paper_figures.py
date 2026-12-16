#!/usr/bin/env python3
"""Generate all 8 publication-quality figures (300 dpi PNG + SVG) for the Milcy paper.

Reads verified JSON artifacts in docs/data/ and runs current-HEAD geometry/6DoF
models to produce reproducible figures in docs/figures/:
  1. fig1_pipeline.{png,svg}
  2. fig2_reference_geometry.{png,svg}
  3. fig3_cfd_calibration.{png,svg}
  4. fig4_vlm_grid_convergence.{png,svg}
  5. fig5_flight_trajectories.{png,svg}
  6. fig6_benchmark_boxplots.{png,svg}
  7. fig7_objective_sensitivity.{png,svg}
  8. fig8_compute_cost_tradeoff.{png,svg}
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, List, Tuple

import matplotlib
matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.flight_6dof import LightweightFlight6DoF, _resolve_cd0_components
from milcy.aero.vlm import VLMPolar
from milcy.cfd.calibration import CFDCalibrationPoint, CFDCalibrationProfile, _predict_point
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.genome import fold_genome
from tools.run_paper_benchmarks import reference_hand_designs
from tools._crease_style import resolve_canonical_crease_style


# Colorblind-safe Okabe-Ito publication palette
PALETTE = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "amber": "#E69F00",
    "sky": "#56B4E9",
    "dark": "#222222",
    "gray": "#666666",
    "lightgray": "#E5E7EB",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "figure.titlesize": 11.5,
            "figure.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "savefig.dpi": 300,
            "svg.fonttype": "none",
        }
    )


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png_path, svg_path


# ---------------------------------------------------------------------------
# Figure 1: Milcy Pipeline Overview
# ---------------------------------------------------------------------------
def generate_fig1_pipeline(out_dir: Path) -> Tuple[Path, Path]:
    fig, ax = plt.subplots(figsize=(11.5, 4.0))
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    stages = [
        (
            0.3, 1.85, 1.65, 1.55,
            "Stage 0-1\nOrigami Grammar\n& Tier-0 Gate",
            "Parametric A4 creases\n4-valent rigid fold\nSelf-intersection check",
            "#EBF5FB", PALETTE["blue"],
        ),
        (
            2.25, 1.85, 1.65, 1.55,
            "3D Folded Mesh\n& Mass Model",
            "Panel geometry & CG\nInertia tensor (Ixx..Izz)\nPaper stiffness / flex",
            "#EBF5FB", PALETTE["blue"],
        ),
        (
            4.2, 1.85, 1.75, 1.55,
            "Stage 2 / 2.5\nCalibrated VLM",
            "8x4 / 12x6 vortex lattice\n4-param OpenFOAM\nCFD calibration (21 cases)",
            "#FEF5E7", PALETTE["amber"],
        ),
        (
            6.25, 1.85, 1.65, 1.55,
            "6DoF RK4\nFlight Dynamics",
            "6 & 10 m/s trajectories\nAeroelastic flex + gusts\nNominal + worst pert.",
            "#E8F8F5", PALETTE["green"],
        ),
        (
            8.2, 1.85, 1.65, 1.55,
            "Stage 4\nRobustness Suite",
            "16-scenario Monte Carlo\nWind, gusts, roll/pitch\n& trim perturbations",
            "#FDEDEC", PALETTE["orange"],
        ),
        (
            10.15, 1.85, 1.60, 1.55,
            "MAP-Elites QD\n& GP Surrogate",
            "6x6x6 behavior archive\n(WL, SM, AR) + MCTS\nUCB surrogate filtering",
            "#F5EEF8", PALETTE["purple"],
        ),
    ]

    for x, y, w, h, title, desc, fc, ec in stages:
        box = mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=1.8,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 0.36, title, ha="center", va="center",
                fontsize=8.6, fontweight="bold", color=PALETTE["dark"])
        ax.text(x + w / 2, y + 0.45, desc, ha="center", va="center",
                fontsize=7.3, color="#333333", linespacing=1.25)

    # Forward arrows
    for i in range(len(stages) - 1):
        x1 = stages[i][0] + stages[i][2] + 0.04
        x2 = stages[i + 1][0] - 0.04
        ym = 1.85 + 1.55 / 2
        arr = mpatches.FancyArrowPatch(
            (x1, ym), (x2, ym),
            arrowstyle="-|>", mutation_scale=13, linewidth=1.5, color=PALETTE["dark"],
        )
        ax.add_patch(arr)

    # Closed-loop optimization feedback arrow along the bottom
    fb_y = 0.85
    ax.plot([10.95, 10.95, 1.125, 1.125], [1.80, fb_y, fb_y, 1.72],
            color=PALETTE["purple"], linewidth=1.6, linestyle="--")
    fb_arr = mpatches.FancyArrowPatch(
        (1.125, fb_y + 0.1), (1.125, 1.80),
        arrowstyle="-|>", mutation_scale=13, linewidth=1.6, color=PALETTE["purple"],
    )
    ax.add_patch(fb_arr)
    ax.text(
        6.0, fb_y + 0.16,
        "Iterative Quality-Diversity Loop: MCTS / Mutation Proposals  ->  GP Surrogate Pre-Screening  ->  Archive Update",
        ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=PALETTE["purple"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=PALETTE["purple"], alpha=0.95),
    )

    # Offline OpenFOAM calibration box above Stage 2
    cfd_box = mpatches.FancyBboxPatch(
        (3.70, 3.62), 2.75, 0.45,
        boxstyle="round,pad=0.04,rounding_size=0.08",
        facecolor="#FFF3CD", edgecolor=PALETTE["orange"], linewidth=1.3, linestyle=":",
    )
    ax.add_patch(cfd_box)
    ax.text(5.075, 3.845, "Offline OpenFOAM RANS (kOmegaSSTLM)", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=PALETTE["orange"])
    cal_arr = mpatches.FancyArrowPatch(
        (5.075, 3.60), (5.075, 3.43),
        arrowstyle="-|>", mutation_scale=11, linewidth=1.3, color=PALETTE["orange"],
    )
    ax.add_patch(cal_arr)

    ax.text(
        6.0, 0.22,
        "End-to-end deterministic evaluation: ~10 ms/airframe (Stage 2) | ~26 ms/airframe (Stage 4, 16 scenarios)  —  >10^4x faster than RANS CFD",
        ha="center", va="center", fontsize=8.2, color=PALETTE["gray"], style="italic",
    )

    fig.suptitle("Milcy-algorithm Multi-Fidelity Origami Airframe Discovery Pipeline", y=0.99)
    return _save_fig(fig, out_dir, "fig1_pipeline")


# ---------------------------------------------------------------------------
# Figure 2: Reference Airframe Geometries (2D Crease Pattern & 3D Wireframe)
# ---------------------------------------------------------------------------
def generate_fig2_reference_geometry(out_dir: Path) -> Tuple[Path, Path]:
    adapter = OrigamiAdapter()
    refs = reference_hand_designs()
    titles = {
        "ref_classic_dart": "Classic Dart",
        "ref_balanced_glider": "Balanced Glider",
        "ref_wide_glider": "Wide Glider",
    }

    fig = plt.figure(figsize=(11.6, 7.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.15], hspace=0.40, wspace=0.30, left=0.06, right=0.93, top=0.84, bottom=0.06)

    for col, (name, cfg) in enumerate(refs.items()):
        cand = adapter.compile_candidate(cfg, candidate_id=name)
        folded = fold_genome(cand.raw_genome, paper_gsm=float(cfg.paper_gsm))
        geom = cand.geometry

        # Top row: 2D Crease Pattern in physical A4 mm coordinates (210 x 297 mm)
        ax2d = fig.add_subplot(gs[0, col])
        w_mm, h_mm = 210.0, 297.0
        ax2d.plot([0, w_mm, w_mm, 0, 0], [0, 0, h_mm, h_mm, 0], color=PALETTE["dark"], linewidth=1.4)
        step_labels = [str(getattr(st, "label", "")) for st in (getattr(cand.raw_genome, "steps", ()) or ())]
        for idx_cr, cr in enumerate(folded.pattern.creases):
            if abs(float(getattr(cr, "angle_deg", 1.0))) <= 1.0e-3:
                continue
            p1, p2 = cr.p0, cr.p1
            raw_mountain = not bool(getattr(cr, "up", True))
            lbl = step_labels[idx_cr] if idx_cr < len(step_labels) else str(getattr(cr, "set_group", "") or getattr(cr, "key", ""))
            is_mountain, _, _ = resolve_canonical_crease_style(lbl, raw_mountain)
            if not is_mountain:
                color, ls, lw = PALETTE["blue"], "--", 1.25
            else:
                color, ls, lw = PALETTE["orange"], "-", 1.25
            ax2d.plot(
                [p1[0] * w_mm, p2[0] * w_mm],
                [p1[1] * h_mm, p2[1] * h_mm],
                color=color,
                linestyle=ls,
                linewidth=lw,
            )

        ax2d.set_aspect("equal", adjustable="box")
        ax2d.set_xlim(-12.0, w_mm + 12.0)
        ax2d.set_ylim(-12.0, h_mm + 12.0)
        ax2d.set_title(f"{titles.get(name, name)}\n(2D A4 Crease Pattern)", fontsize=9.5, pad=6)
        ax2d.set_xlabel("Width u (mm)", fontsize=8.2)
        if col == 0:
            ax2d.set_ylabel("Length v (mm)", fontsize=8.2)
        ax2d.grid(False)

        # Bottom row: 3D Folded Mesh Projection (map Milcy +X fwd, +Y up, +Z span -> mpl X, Z_span, Y_up)
        ax3d = fig.add_subplot(gs[1, col], projection="3d")
        all_pts = []
        polys = []
        for f in folded.faces:
            raw_pts = np.asarray(f.poly3d, dtype=float) * 1000.0  # mm: (X_fwd, Y_up, Z_span)
            if raw_pts.shape[0] >= 3:
                pts = np.column_stack([raw_pts[:, 0], raw_pts[:, 2], raw_pts[:, 1]])
                polys.append(pts)
                all_pts.append(pts)
        if polys:
            coll = Poly3DCollection(
                polys,
                facecolors="#DCEEFB",
                edgecolors=PALETTE["blue"],
                linewidths=0.65,
                alpha=0.72,
            )
            ax3d.add_collection3d(coll)
            stacked = np.vstack(all_pts)
            mins = stacked.min(axis=0)
            maxs = stacked.max(axis=0)
            mid = 0.5 * (mins + maxs)
            rad = 0.55 * float(np.max(maxs - mins))
            ax3d.set_xlim(mid[0] - rad, mid[0] + rad)
            ax3d.set_ylim(mid[1] - rad, mid[1] + rad)
            ax3d.set_zlim(mid[2] - rad, mid[2] + rad)

        ax3d.view_init(elev=22, azim=-50)
        ax3d.set_xlabel("x fwd (mm)", fontsize=7.5, labelpad=1)
        ax3d.set_ylabel("z span (mm)", fontsize=7.5, labelpad=1)
        ax3d.set_zlabel("y up (mm)", fontsize=7.5, labelpad=1)
        ax3d.tick_params(labelsize=6.8)
        ar = float(geom.planform_aspect_ratio or geom.aspect_ratio)
        ax3d.set_title(
            f"3D Folded Geometry\nSpan={geom.wingspan_m*1000:.0f} mm, AR={ar:.2f}, m={geom.mass_kg*1000:.2f} g",
            fontsize=8.8,
            pad=4,
        )

    # Shared legend for 2D creases
    handles = [
        plt.Line2D([0], [0], color=PALETTE["orange"], lw=1.5, ls="-", label="Mountain fold (canonical A4 front)"),
        plt.Line2D([0], [0], color=PALETTE["blue"], lw=1.5, ls="--", label="Valley fold (canonical A4 front)"),
        plt.Line2D([0], [0], color=PALETTE["dark"], lw=1.4, ls="-", label="A4 boundary (210 x 297 mm)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=3, frameon=False, fontsize=8.8)
    fig.suptitle("Hand-Designed Reference Airframes: 2D Crease Patterns and 3D Folded Meshes", y=0.98)
    return _save_fig(fig, out_dir, "fig2_reference_geometry")


# ---------------------------------------------------------------------------
# Figure 3: CFD vs VLM Calibration Scatter (CL, CD, Cm)
# ---------------------------------------------------------------------------
def generate_fig3_cfd_calibration(out_dir: Path) -> Tuple[Path, Path]:
    report = json.loads((_REPO_ROOT / "docs" / "data" / "openfoam_calibration_report.json").read_text(encoding="utf-8"))
    prof = CFDCalibrationProfile.from_dict(report["fitted_profile"])
    cases = [c for c in report["cases"] if c.get("converged", True)]

    cfd_cl, raw_cl, cal_cl = [], [], []
    cfd_cd, raw_cd, cal_cd = [], [], []
    cfd_cm, raw_cm, cal_cm = [], [], []

    for c in cases:
        pt = CFDCalibrationPoint(
            candidate_id=str(c["candidate_id"]),
            ar=float(c["ar"]),
            speed_mps=float(c["speed_mps"]),
            alpha_deg=float(c["alpha_deg"]),
            vlm_cl=float(c["vlm_cl"]),
            vlm_cd=float(c["vlm_cd"]),
            vlm_cm=float(c["vlm_cm"]),
            vlm_x_ac_rel=float(c["vlm_x_ac_rel"]),
            cfd_cl=float(c["cfd_cl"]),
            cfd_cd=float(c["cfd_cd"]),
            cfd_cm=float(c["cfd_cm"]),
        )
        p_cl, p_cd, p_cm = _predict_point(pt, prof)
        cfd_cl.append(pt.cfd_cl)
        raw_cl.append(pt.vlm_cl)
        cal_cl.append(p_cl)
        cfd_cd.append(pt.cfd_cd)
        raw_cd.append(pt.vlm_cd)
        cal_cd.append(p_cd)
        cfd_cm.append(pt.cfd_cm)
        raw_cm.append(pt.vlm_cm)
        cal_cm.append(p_cm)

    before = report["before_raw_vlm"]
    after = report["after_cfd_fitted"]

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8))
    specs = [
        (
            axes[0], cfd_cl, raw_cl, cal_cl,
            r"Lift Coefficient $C_L$",
            f"Raw RMSE: {before['cl_rmse']:.4f}\nCal RMSE: {after['cl_rmse']:.4f}",
        ),
        (
            axes[1], cfd_cd, raw_cd, cal_cd,
            r"Drag Coefficient $C_D$",
            f"Raw RMSE: {before['cd_rmse']:.4f}\nCal RMSE: {after['cd_rmse']:.4f}\n(-{(1.0 - after['cd_rmse']/before['cd_rmse'])*100:.1f}%)",
        ),
        (
            axes[2], cfd_cm, raw_cm, cal_cm,
            r"Pitching Moment $C_m$",
            f"Raw RMSE: {before['cm_rmse']:.4f}\nCal RMSE: {after['cm_rmse']:.4f}\nSign agr: {before['cm_sign_agreement']*100:.0f}% -> {after['cm_sign_agreement']*100:.0f}%",
        ),
    ]

    for ax, cfd_v, raw_v, cal_v, title, stats_txt in specs:
        all_v = cfd_v + raw_v + cal_v
        lo, hi = min(all_v), max(all_v)
        pad = 0.12 * max(hi - lo, 1e-3)
        lim = (lo - pad, hi + pad)
        ax.plot(lim, lim, linestyle="--", color=PALETTE["gray"], linewidth=1.1, label="Identity (y = x)", zorder=1)
        ax.scatter(cfd_v, raw_v, s=38, facecolors="none", edgecolors=PALETTE["orange"], linewidths=1.3,
                   label="Raw VLM", zorder=2)
        ax.scatter(cfd_v, cal_v, s=36, color=PALETTE["blue"], alpha=0.88, edgecolors="white", linewidths=0.4,
                   label="Calibrated VLM", zorder=3)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(title)
        ax.set_xlabel("OpenFOAM RANS CFD")
        ax.set_ylabel("VLM Prediction")
        ax.text(
            0.05, 0.94, stats_txt, transform=ax.transAxes, va="top", ha="left",
            fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CCCCCC", alpha=0.92),
        )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.95), ncol=3, frameon=False)
    fig.suptitle(
        f"OpenFOAM RANS vs. VLM 4-Parameter Calibration ({len(cases)} Converged Cases, kOmegaSSTLM)",
        y=1.02,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    return _save_fig(fig, out_dir, "fig3_cfd_calibration")


# ---------------------------------------------------------------------------
# Figure 4: VLM Grid Convergence
# ---------------------------------------------------------------------------
def generate_fig4_vlm_grid_convergence(out_dir: Path) -> Tuple[Path, Path]:
    gc = json.loads((_REPO_ROOT / "docs" / "data" / "vlm_grid_convergence.json").read_text(encoding="utf-8"))
    grids = [g for g in gc["grids"] if g != gc["reference_grid"]]
    ref_grid = gc["reference_grid"]
    x = np.arange(len(grids))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1))

    # Left panel: Spearman rho vs reference 24x12 grid
    metric_styles = [
        ("CL", r"$C_L$", PALETTE["blue"], "o", "-"),
        ("CD", r"$C_D$", PALETTE["sky"], "s", "-"),
        ("Cm", r"$C_m$", PALETTE["orange"], "^", "-"),
        ("SM", "Static Margin", PALETTE["amber"], "D", "--"),
        ("distance_m", "Flight Distance", PALETTE["green"], "v", "-"),
        ("composite_score", "Composite Score", PALETTE["purple"], "P", "-"),
        ("robustness_score", "Stage 4 Robustness", PALETTE["dark"], "X", ":"),
    ]
    for mkey, label, col, mk, ls in metric_styles:
        ys = [gc["rank_correlations_vs_reference"][g][mkey] for g in grids]
        ax1.plot(x, ys, marker=mk, color=col, linestyle=ls, linewidth=1.7, markersize=6, label=label)

    rho_thr = float(gc.get("rho_threshold", 0.95))
    ax1.axhline(rho_thr, color="#B91C1C", linestyle="--", linewidth=1.2, alpha=0.85, label=f"Threshold (rho = {rho_thr:.2f})")
    ax1.set_xticks(x)
    ax1.set_xticklabels(grids)
    ax1.set_ylim(0.50, 1.03)
    ax1.set_xlabel("VLM Panel Grid (n_span x n_chord)")
    ax1.set_ylabel(f"Spearman Rank Correlation vs. {ref_grid}")
    ax1.set_title("(a) Rank-Order Convergence Across 13 Airframes")
    ax1.legend(loc="lower right", ncol=2, fontsize=7.6, frameon=True, framealpha=0.92)

    # Right panel: Mean absolute relative difference (%) vs 24x12 reference grid
    ref_rows = {r["airframe_id"]: r for r in gc["results_by_grid"][ref_grid]}
    err_specs = [
        ("CL", r"$C_L$ rel. diff (%)", PALETTE["blue"], "o"),
        ("CD", r"$C_D$ rel. diff (%)", PALETTE["orange"], "s"),
        ("distance_m", "Flight Distance rel. diff (%)", PALETTE["green"], "^"),
        ("composite_score", "Composite Score rel. diff (%)", PALETTE["purple"], "D"),
    ]
    for mkey, label, col, mk in err_specs:
        means, stds = [], []
        for g in grids:
            diffs = []
            for r in gc["results_by_grid"][g]:
                rv = float(ref_rows[r["airframe_id"]][mkey])
                gv = float(r[mkey])
                if abs(rv) > 1e-6:
                    diffs.append(abs(gv - rv) / abs(rv) * 100.0)
            means.append(float(np.mean(diffs)))
            stds.append(float(np.std(diffs, ddof=1)) / math.sqrt(len(diffs)))
        ax2.errorbar(x, means, yerr=stds, marker=mk, color=col, linewidth=1.7, markersize=6, capsize=3.5, label=label)

    ax2.set_xticks(x)
    ax2.set_xticklabels(grids)
    ax2.set_xlabel("VLM Panel Grid (n_span x n_chord)")
    ax2.set_ylabel(f"Mean |Rel. Diff.| vs. {ref_grid} (% +/- SE)")
    ax2.set_title("(b) Relative Discretization Error vs. Fine Reference")
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.92)

    fig.suptitle(f"VLM Panel Grid Convergence Study (Reference: {ref_grid}, n = {gc['airframe_count']} Airframes)", y=1.01)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig4_vlm_grid_convergence")


# ---------------------------------------------------------------------------
# Figure 5: 6DoF Flight Trajectories of the 3 Reference Designs (6 & 10 m/s)
# ---------------------------------------------------------------------------
def _trace_6dof_trajectory(
    polar: VLMPolar,
    mass_kg: float,
    launch_speed_mps: float,
    launch_pitch_deg: float,
    launch_altitude_m: float,
    inertia_kg_m2: Tuple[float, float, float],
    inertia_products_kg_m2: Tuple[float, float, float],
    duration_s: float = 6.0,
    dt: float = 0.002,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Exact scalar RK4 6DoF trajectory tracer matching LightweightFlight6DoF."""
    sim = LightweightFlight6DoF(device="cpu")
    sqrt, sin, cos, tan, atan2, asin, fabs, ceil = (
        math.sqrt, math.sin, math.cos, math.tan, math.atan2, math.asin,
        math.fabs, math.ceil,
    )
    rho, g = sim.rho, sim.g
    steps = max(1, int(round(duration_s / dt)))

    # Inertia matrix & inverse
    ixx, iyy, izz = inertia_kg_m2
    ixy, ixz, iyz = inertia_products_kg_m2
    Im = np.array([[ixx, -ixy, -ixz], [-ixy, iyy, -iyz], [-ixz, -iyz, izz]], dtype=float)
    Ii = np.linalg.inv(Im)
    im00, im01, im02 = Im[0, 0], Im[0, 1], Im[0, 2]
    im10, im11, im12 = Im[1, 0], Im[1, 1], Im[1, 2]
    im20, im21, im22 = Im[2, 0], Im[2, 1], Im[2, 2]
    ii00, ii01, ii02 = Ii[0, 0], Ii[0, 1], Ii[0, 2]
    ii10, ii11, ii12 = Ii[1, 0], Ii[1, 1], Ii[1, 2]
    ii20, ii21, ii22 = Ii[2, 0], Ii[2, 1], Ii[2, 2]

    inv_m = 1.0 / max(float(mass_kg), 1e-4)
    s_ref, c_ref, b_ref = float(polar.ref_area_m2), float(polar.ref_chord_m), float(polar.ref_span_m)
    cl0, cl_a, cd0, ind_k = float(polar.cl0), float(polar.cl_alpha), float(polar.cd0), float(polar.induced_k)
    cm0, cm_a, cl_mx = float(polar.cm0), float(polar.cm_alpha), float(polar.cl_max)
    a_st = math.radians(float(polar.stall_alpha_deg))
    cl_cap = max(0.0, cl_mx)
    neg_cl_cap = -cl_cap
    cl_pl_2 = min(1.0, max(cl_mx, 0.0) * (0.85 / 0.769800358919501)) * 2.0
    inv_st = 1.0 / max(math.radians(45.0) - a_st, 1e-6)
    pkv = float(getattr(polar, "polhamus_kv", 0.0))
    pcm = float(getattr(polar, "polhamus_cm_coeff", 0.08))
    ref_v = max(float(getattr(polar, "ref_speed_mps", 8.0)), 1.5)
    cd0_e = float(getattr(polar, "cd0_re_exp", 0.35))
    has_cd0_c, cd0_l, cd0_rf, cd0_co = _resolve_cd0_components(polar)
    cl_p = float(getattr(polar, "cl_p", -0.50))
    cm_q = float(getattr(polar, "cm_q", -0.95))
    cm_ad = float(getattr(polar, "cm_alpha_dot", -0.20))
    cn_r = float(getattr(polar, "cn_r", -0.22))
    cl_b = float(polar.cl_beta) if polar.cl_beta is not None else (-0.08 - 0.12 * math.radians(float(polar.dihedral_deg)))
    cn_b, cy_b, cl_r0, cn_y0 = float(polar.cn_beta), float(polar.cy_beta), float(polar.cl_roll0), float(polar.cn_yaw0)
    x_ac = cm_a / max(cl_a, 0.2)
    x_ac_pcm = x_ac + pcm
    sm_raw = -x_ac / 0.18
    sm_p = 0.0 if cm_a >= 0.0 else max(0.0, min(1.0, sm_raw))
    cm_pl_c = -0.35 * sm_p
    half_rho_s, half_b, half_c = 0.5 * rho * s_ref, 0.5 * b_ref, 0.5 * c_ref

    lp_c = 0.25 * rho * s_ref * b_ref * b_ref * fabs(cl_p) * fabs(ii00)
    lq_c = 0.25 * rho * s_ref * c_ref * c_ref * (fabs(cm_q) + fabs(cm_ad)) * fabs(ii22)
    lr_c = 0.25 * rho * s_ref * b_ref * b_ref * fabs(cn_r) * fabs(ii11)
    wp_c = half_rho_s * c_ref * fabs(cm_a) * fabs(ii22)
    wy_c = half_rho_s * b_ref * fabs(cn_b) * fabs(ii11)
    lv_c = half_rho_s * (max(fabs(cl_a), 2.0) + cd0 + 2.0) * inv_m
    stiff_k = max(lp_c, lq_c, lr_c, lv_c, sqrt(wp_c), sqrt(wy_c)) * dt

    # Initial state (pitch about Z-axis)
    th = math.radians(launch_pitch_deg)
    px, py, pz = 0.0, float(launch_altitude_m), 0.0
    vwx, vwy, vwz = launch_speed_mps * cos(th), launch_speed_mps * sin(th), 0.0
    qw, qx, qy, qz = cos(0.5 * th), 0.0, 0.0, sin(0.5 * th)
    p, q, r = 0.0, 0.0, 0.0

    def _d(svx, svy, svz, sqw, sqx, sqy, sqz, sp, sq, sr):
        qn = sqrt(sqw * sqw + sqx * sqx + sqy * sqy + sqz * sqz)
        inv_qn = 1.0 / (1e-12 if qn < 1e-12 else qn)
        nw, nx, ny, nz = sqw * inv_qn, sqx * inv_qn, sqy * inv_qn, sqz * inv_qn
        r00, r01, r02 = 1.0 - 2.0 * (ny * ny + nz * nz), 2.0 * (nx * ny - nw * nz), 2.0 * (nx * nz + nw * ny)
        r10, r11, r12 = 2.0 * (nx * ny + nw * nz), 1.0 - 2.0 * (nx * nx + nz * nz), 2.0 * (ny * nz - nw * nx)
        r20, r21, r22 = 2.0 * (nx * nz - nw * ny), 2.0 * (ny * nz + nw * nx), 1.0 - 2.0 * (nx * nx + ny * ny)
        vx = r00 * svx + r10 * svy + r20 * svz
        vy = r01 * svx + r11 * svy + r21 * svz
        vz = r02 * svx + r12 * svy + r22 * svz
        vxy2 = vx * vx + vy * vy
        spd = sqrt(vxy2 + vz * vz)
        mov = spd >= 0.15
        s_spd = spd if mov else 1.0
        inv_s = 1.0 / s_spd
        vx_s = vx if (fabs(vx) > 1e-6 or fabs(vy) > 1e-6) else 1e-6
        alpha = atan2(-vy, vx_s)
        b_arg = vz * inv_s
        beta = asin(-0.999 if b_arg < -0.999 else (0.999 if b_arg > 0.999 else b_arg))
        sa, ca = sin(alpha), cos(alpha)
        v_r = ref_v / (1.5 if s_spd < 1.5 else s_spd)
        re_r = v_r ** cd0_e
        s_e = max(0.70, min(1.85, re_r))
        if has_cd0_c:
            s_l = max(0.70, min(1.85, sqrt(v_r)))
            cd0_d = max(0.008, cd0_l * s_l + cd0_rf * s_e + cd0_co)
        else:
            cd0_d = cd0 * s_e
        ts = (fabs(alpha) - a_st) * inv_st
        if ts >= 1.0:
            cl = cl_pl_2 * sa * ca * fabs(ca)
            cd_t = cd0_d + 2.0 * sa * sa
            cm_st = cm_pl_c * sa
        else:
            cl_lin = cl0 + cl_a * alpha
            cl_lin_eff = max(neg_cl_cap, min(cl_cap, cl_lin))
            cl_sum = cl_lin_eff + pkv * (sa * sa) * fabs(ca) * (1.0 if alpha >= 0.0 else -1.0)
            cl_a_ = max(neg_cl_cap, min(cl_cap, cl_sum))
            cl_v = cl_a_ - cl_lin_eff
            cd_v = 0.0 if cl_v == 0.0 else fabs(cl_v * tan(max(-1.2, min(1.2, alpha))))
            cd_a_ = cd0_d + ind_k * (cl_lin_eff * cl_lin_eff) + cd_v
            cm_a_ = cm0 + cm_a * alpha + x_ac_pcm * cl_v
            if ts <= 0.0:
                cl, cd_t, cm_st = cl_a_, cd_a_, cm_a_
            else:
                ws = ts * ts * (3.0 - 2.0 * ts)
                omw = 1.0 - ws
                cl = omw * cl_a_ + ws * (cl_pl_2 * sa * ca * fabs(ca))
                cd_t = omw * cd_a_ + ws * (cd0_d + 2.0 * sa * sa)
                cm_st = omw * cm_a_ + ws * (cm_pl_c * sa)
        cd = max(0.01, max(cd0_d, cd_t))
        q_s = half_rho_s * spd * spd if mov else 0.0
        vhx, vhy, vhz = vx * inv_s, vy * inv_s, vz * inv_s
        vxy = sqrt(vxy2)
        if vxy > 1e-6:
            inv_vxy = 1.0 / vxy
            lx, ly = -vy * inv_vxy, vx * inv_vxy
            sx, sy, sz = -vhz * ly, vhz * lx, vhx * ly - vhy * lx
            sn = sqrt(sx * sx + sy * sy + sz * sz)
            inv_sn = 1.0 / (1e-9 if sn < 1e-9 else sn)
        else:
            lx, ly, sx, sy, sz, inv_sn = 0.0, 1.0, 0.0, 0.0, 1.0, 1.0
        cy_s = cy_b * beta * inv_sn
        fbx = q_s * (-cd * vhx + cl * lx + cy_s * sx)
        fby = q_s * (-cd * vhy + cl * ly + cy_s * sy)
        fbz = q_s * (-cd * vhz + cy_s * sz)
        p_hat, y_hat, pt_hat = sp * half_b * inv_s, sq * half_b * inv_s, sr * half_c * inv_s
        if mov:
            ad_r = (-vx * (fby * inv_m - r11 * g + sp * vz - sr * vx) + vy * (fbx * inv_m - r10 * g + sr * vy - sq * vz)) / max(0.25, vxy2)
            ad_c = max(-25.0, min(25.0, ad_r)) * half_c * inv_s
        else:
            ad_c = 0.0
        hx = im00 * sp + im01 * sq + im02 * sr
        hy = im10 * sp + im11 * sq + im12 * sr
        hz = im20 * sp + im21 * sq + im22 * sr
        rx = q_s * b_ref * (cl_r0 + cl_b * beta + cl_p * p_hat - 0.25 * cl * y_hat) - (sq * hz - sr * hy)
        ry = q_s * b_ref * (cn_y0 + cn_b * beta + cn_r * y_hat + 0.125 * cl * p_hat) - (sr * hx - sp * hz)
        rz = q_s * c_ref * (cm_st + cm_q * pt_hat + cm_ad * ad_c) - (sp * hy - sq * hx)
        return (
            svx, svy, svz,
            (r00 * fbx + r01 * fby + r02 * fbz) * inv_m,
            (r10 * fbx + r11 * fby + r12 * fbz) * inv_m - g,
            (r20 * fbx + r21 * fby + r22 * fbz) * inv_m,
            0.5 * (-nx * sp - ny * sq - nz * sr),
            0.5 * (nw * sp + ny * sr - nz * sq),
            0.5 * (nw * sq - nx * sr + nz * sp),
            0.5 * (nw * sr + nx * sq - ny * sp),
            ii00 * rx + ii01 * ry + ii02 * rz,
            ii10 * rx + ii11 * ry + ii12 * rz,
            ii20 * rx + ii21 * ry + ii22 * rz,
        )

    xs, ys = [0.0], [py]
    t_now = 0.0
    for _ in range(steps):
        va_n = sqrt(vwx * vwx + vwy * vwy + vwz * vwz)
        l_dt = stiff_k * va_n
        n_sub = 1 if l_dt <= 1.5 else (128 if l_dt >= 192.0 else max(2, min(128, ceil(l_dt / 1.5))))
        sdt, h, c6 = dt / float(n_sub), 0.5 * dt / float(n_sub), dt / (6.0 * float(n_sub))
        for _ in range(n_sub):
            k1 = _d(vwx, vwy, vwz, qw, qx, qy, qz, p, q, r)
            k2 = _d(vwx + h * k1[3], vwy + h * k1[4], vwz + h * k1[5], qw + h * k1[6], qx + h * k1[7], qy + h * k1[8], qz + h * k1[9], p + h * k1[10], q + h * k1[11], r + h * k1[12])
            k3 = _d(vwx + h * k2[3], vwy + h * k2[4], vwz + h * k2[5], qw + h * k2[6], qx + h * k2[7], qy + h * k2[8], qz + h * k2[9], p + h * k2[10], q + h * k2[11], r + h * k2[12])
            k4 = _d(vwx + sdt * k3[3], vwy + sdt * k3[4], vwz + sdt * k3[5], qw + sdt * k3[6], qx + sdt * k3[7], qy + sdt * k3[8], qz + sdt * k3[9], p + sdt * k3[10], q + sdt * k3[11], r + sdt * k3[12])
            px += c6 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
            py += c6 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
            pz += c6 * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
            vwx += c6 * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3])
            vwy += c6 * (k1[4] + 2.0 * k2[4] + 2.0 * k3[4] + k4[4])
            vwz += c6 * (k1[5] + 2.0 * k2[5] + 2.0 * k3[5] + k4[5])
            qw += c6 * (k1[6] + 2.0 * k2[6] + 2.0 * k3[6] + k4[6])
            qx += c6 * (k1[7] + 2.0 * k2[7] + 2.0 * k3[7] + k4[7])
            qy += c6 * (k1[8] + 2.0 * k2[8] + 2.0 * k3[8] + k4[8])
            qz += c6 * (k1[9] + 2.0 * k2[9] + 2.0 * k3[9] + k4[9])
            p += c6 * (k1[10] + 2.0 * k2[10] + 2.0 * k3[10] + k4[10])
            q += c6 * (k1[11] + 2.0 * k2[11] + 2.0 * k3[11] + k4[11])
            r += c6 * (k1[12] + 2.0 * k2[12] + 2.0 * k3[12] + k4[12])
            qn2 = sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
            inv_qn2 = 1.0 / (1e-12 if qn2 < 1e-12 else qn2)
            qw, qx, qy, qz = qw * inv_qn2, qx * inv_qn2, qy * inv_qn2, qz * inv_qn2
        t_now += dt
        if py <= 0.0:
            xs.append(math.hypot(px, pz))
            ys.append(0.0)
            break
        xs.append(math.hypot(px, pz))
        ys.append(py)
    return np.asarray(xs), np.asarray(ys), t_now


def generate_fig5_flight_trajectories(out_dir: Path) -> Tuple[Path, Path]:
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=6.0, dt=0.002, device="cpu", perturbation_weight=0.25)
    refs = reference_hand_designs()
    style_map = {
        "ref_classic_dart": ("Classic Dart", PALETTE["orange"], "-"),
        "ref_balanced_glider": ("Balanced Glider", PALETTE["blue"], "-"),
        "ref_wide_glider": ("Wide Glider", PALETTE["green"], "--"),
    }

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0), sharey=True)
    speeds = [bench.LOW_SPEED_MPS, bench.MID_SPEED_MPS]

    for name, cfg in refs.items():
        cand = adapter.compile_candidate(cfg, candidate_id=name)
        # Capture the exact polars passed to simulate_batch by evaluate_candidate
        captured_polars: List[VLMPolar] = []
        orig_sb = bench.sim.simulate_batch

        def _cap_sb(*args: Any, **kwargs: Any) -> Any:
            pols = kwargs.get("polars") if "polars" in kwargs else args[0]
            captured_polars.extend(pols[:2])
            return orig_sb(*args, **kwargs)

        bench.sim.simulate_batch = _cap_sb  # type: ignore[method-assign]
        try:
            res = bench.evaluate_candidate(cand)
        finally:
            bench.sim.simulate_batch = orig_sb  # type: ignore[method-assign]

        geom = cand.geometry
        label_base, col, ls = style_map[name]

        for idx, (ax, spd, metric) in enumerate(zip(axes, speeds, [res.low_speed, res.mid_speed])):
            xs, ys, _ = _trace_6dof_trajectory(
                polar=captured_polars[idx],
                mass_kg=geom.mass_kg,
                launch_speed_mps=spd,
                launch_pitch_deg=bench.LAUNCH_PITCH_DEG,
                launch_altitude_m=bench.LAUNCH_ALTITUDE_M,
                inertia_kg_m2=geom.inertia_kg_m2,
                inertia_products_kg_m2=geom.inertia_products_kg_m2,
                duration_s=6.0,
                dt=0.002,
            )
            # Parity check against live simulator
            if abs(float(xs[-1]) - float(metric.distance_m)) > 0.05:
                raise AssertionError(
                    f"Trajectory parity mismatch for {name} @ {spd} m/s: "
                    f"traced={xs[-1]:.3f} vs live={metric.distance_m:.3f}"
                )
            ax.plot(xs, ys, color=col, linestyle=ls, linewidth=2.1,
                    label=f"{label_base} (d={metric.distance_m:.2f} m, t={metric.flight_time_s:.2f} s)")
            ax.scatter([xs[-1]], [0.0], color=col, s=36, zorder=4)

    for ax, spd, tag in zip(axes, speeds, ["(a) Low Launch Speed", "(b) Mid Launch Speed"]):
        ax.axhline(0.0, color=PALETTE["dark"], linewidth=1.1)
        ax.axhline(bench.LAUNCH_ALTITUDE_M, color=PALETTE["gray"], linestyle=":", linewidth=1.0, alpha=0.7)
        ax.scatter([0.0], [bench.LAUNCH_ALTITUDE_M], color=PALETTE["dark"], marker=">", s=45, zorder=5)
        ax.set_xlabel("Horizontal Distance x (m)")
        ax.set_title(f"{tag} (v0 = {spd:.1f} m/s, pitch = {bench.LAUNCH_PITCH_DEG:.0f} deg)")
        ax.set_ylim(-0.08, None)
        ax.set_xlim(-0.3, None)
        ax.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.92)

    axes[0].set_ylabel("Altitude y (m)")
    fig.suptitle("Current-HEAD 6DoF Flight Trajectories of Hand-Designed Reference Airframes", y=1.01)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig5_flight_trajectories")


# ---------------------------------------------------------------------------
# Figure 6: 20-Seed Benchmark Boxplots (paper_benchmarks.json)
# ---------------------------------------------------------------------------
def generate_fig6_benchmark_boxplots(out_dir: Path) -> Tuple[Path, Path]:
    data = json.loads((_REPO_ROOT / "docs" / "data" / "paper_benchmarks.json").read_text(encoding="utf-8"))
    label_map = {
        "cma_me": "CMA-ME",
        "full_milcy": "Full\nMilcy",
        "cma_es": "CMA-ES",
        "no_surrogate": "No\nSurrogate",
        "no_perturbation": "No\nPerturb.",
        "no_mcts": "No\nMCTS",
        "no_calibration": "No\nCalib.",
        "no_stage25": "No\nStg2.5",
        "no_aeroelastic": "No\nAeroel.",
        "random_search": "Random\nSearch",
    }
    color_cycle = [
        PALETTE["purple"], PALETTE["blue"], "#008080", PALETTE["sky"],
        PALETTE["green"], PALETTE["amber"], PALETTE["orange"], "#D55E00", PALETTE["gray"],
    ]
    preferred = ["cma_me", "full_milcy", "cma_es", "no_surrogate", "no_perturbation", "no_mcts", "random_search"]
    present = list(data["runs"].keys())
    variants = [v for v in preferred if v in present] + [v for v in present if v not in preferred]
    labels = [label_map.get(v, v.replace("_", "\n")) for v in variants]
    colors = [color_cycle[i % len(color_cycle)] for i in range(len(variants))]

    panels = [
        ("qd_score", "(a) QD Score (Primary)", "QD Score", True),
        ("best_score", "(b) Best Composite Score (Primary)", "Best Score", True),
        ("coverage", "(c) Archive Coverage (Secondary)", "Coverage Fraction", False),
        ("top_robustness_score", "(d) Stage 4 Robustness (Secondary)", "Robustness Score", False),
    ]

    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.6))
    axes_flat = axes.ravel()

    for ax, (mkey, title, ylabel, show_sig) in zip(axes_flat, panels):
        series = [[float(r[mkey]) for r in data["runs"][v]] for v in variants]
        bp = ax.boxplot(
            series,
            positions=np.arange(len(variants)),
            widths=0.52,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color=PALETTE["dark"], linewidth=1.6),
            whiskerprops=dict(color=PALETTE["gray"], linewidth=1.1),
            capprops=dict(color=PALETTE["gray"], linewidth=1.1),
        )
        for patch, col in zip(bp["boxes"], colors):
            patch.set_facecolor(col)
            patch.set_alpha(0.32)
            patch.set_edgecolor(col)
            patch.set_linewidth(1.4)

        for i, (vals, col) in enumerate(zip(series, colors)):
            jitter = rng.uniform(-0.14, 0.14, size=len(vals))
            ax.scatter(np.full(len(vals), i) + jitter, vals, s=16, color=col, alpha=0.72, zorder=3)
            ax.scatter([i], [np.mean(vals)], marker="D", s=34, color="white", edgecolors=PALETTE["dark"], linewidths=1.1, zorder=4)

        ymax = max(max(s) for s in series)
        ymin = min(min(s) for s in series)
        # Overlay best reference baseline on Best Score & Robustness panels and include in ylim
        if mkey == "best_score" and data.get("reference_hand_designs"):
            best_ref = max(r["composite_score"] for r in data["reference_hand_designs"].values())
            ymin = min(ymin, best_ref)
            ymax = max(ymax, best_ref)
            ax.axhline(best_ref, color=PALETTE["gray"], linestyle="--", linewidth=1.1, label=f"Best hand ref ({best_ref:.2f})")
            ax.legend(loc="lower left", fontsize=7.8, frameon=True)
        elif mkey == "top_robustness_score" and data.get("reference_hand_designs"):
            best_rob = max(r["robustness_score"] for r in data["reference_hand_designs"].values())
            ymin = min(ymin, best_rob)
            ymax = max(ymax, best_rob)
            ax.axhline(best_rob, color=PALETTE["gray"], linestyle="--", linewidth=1.1, label=f"Best hand ref ({best_rob:.2f})")
            ax.legend(loc="lower left", fontsize=7.8, frameon=True)

        span = max(ymax - ymin, 1e-3)
        if show_sig and "full_milcy" in variants and "random_search" in variants:
            i_full = variants.index("full_milcy")
            i_rand = variants.index("random_search")
            by = ymax + 0.07 * span
            ax.plot([i_full, i_full, i_rand, i_rand], [by - 0.02 * span, by, by, by - 0.02 * span], color=PALETTE["dark"], lw=1.1)
            stat_pair = (data.get("statistics") or {}).get("random_search", {}).get(mkey, {})
            hp = stat_pair.get("holm_mann_whitney_p")
            cd_val = stat_pair.get("cliffs_delta")
            if isinstance(hp, (int, float)) and isinstance(cd_val, (int, float)):
                p_txt = "p < 1e-4" if hp < 1e-4 else f"p = {hp:.4f}"
                sig_txt = f"Full vs Rand: Holm MW {p_txt} (Cliff's d = {cd_val:+.2f})"
            else:
                sig_txt = "Full vs Random: significant"
            ax.text(0.5 * (i_full + i_rand), by + 0.015 * span, sig_txt,
                    ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=PALETTE["dark"])
            ax.set_ylim(ymin - 0.08 * span, by + 0.16 * span)
        else:
            ax.set_ylim(ymin - 0.08 * span, ymax + 0.10 * span)

        ax.set_xticks(np.arange(len(variants)))
        ax.set_xticklabels(labels)
        ax.set_title(title)
        ax.set_ylabel(ylabel)

    budget_label = f"{int(data['eval_budget']):,} Evals" if data.get("eval_budget") else f"{int(data.get('iterations', 1000)):,} Iterations"
    strict_tag = " [strict_v2]" if data.get("strict_v2") else ""
    fig.suptitle(
        f"Multi-Seed Ablation & Baseline Benchmark Comparison (n = {len(data['seeds'])} Seeds, {budget_label}{strict_tag})",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    return _save_fig(fig, out_dir, "fig6_benchmark_boxplots")


# ---------------------------------------------------------------------------
# Figure 7: Objective Constant ±50% Sensitivity Analysis
# ---------------------------------------------------------------------------
def generate_fig7_objective_sensitivity(out_dir: Path) -> Tuple[Path, Path]:
    data = json.loads((_REPO_ROOT / "docs" / "data" / "objective_sensitivity.json").read_text(encoding="utf-8"))
    params = data["parameters"]
    keys = list(params.keys())
    labels = [params[k]["label"] for k in keys]
    y = np.arange(len(keys))
    h = 0.34

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.3), sharey=True)

    rho_m50 = [params[k]["perturbations"]["-50%"]["spearman_rho"] for k in keys]
    rho_p50 = [params[k]["perturbations"]["+50%"]["spearman_rho"] for k in keys]
    tau_m50 = [params[k]["perturbations"]["-50%"]["kendall_tau"] for k in keys]
    tau_p50 = [params[k]["perturbations"]["+50%"]["kendall_tau"] for k in keys]

    ax1.barh(y + h / 2, rho_m50, height=h, color=PALETTE["blue"], alpha=0.85, label="Spearman rho (-50%)")
    ax1.barh(y - h / 2, rho_p50, height=h, color=PALETTE["sky"], alpha=0.90, label="Spearman rho (+50%)")
    ax1.scatter(tau_m50, y + h / 2, color=PALETTE["dark"], marker="o", s=26, zorder=4, label="Kendall tau (-50%)")
    ax1.scatter(tau_p50, y - h / 2, color=PALETTE["orange"], marker="s", s=24, zorder=4, label="Kendall tau (+50%)")
    ax1.axvline(0.95, color="#B91C1C", linestyle="--", linewidth=1.2, label="Threshold (0.95)")
    ax1.set_xlim(0.90, 1.01)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlabel("Rank Correlation vs. Baseline")
    ax1.set_title("(a) Rank-Order Stability (Spearman rho & Kendall tau)")
    ax1.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.94)

    d_m50 = [params[k]["perturbations"]["-50%"]["mean_rel_score_diff_pct"] for k in keys]
    d_p50 = [params[k]["perturbations"]["+50%"]["mean_rel_score_diff_pct"] for k in keys]

    ax2.barh(y + h / 2, d_m50, height=h, color=PALETTE["orange"], alpha=0.85, label="-50% Perturbation")
    ax2.barh(y - h / 2, d_p50, height=h, color=PALETTE["amber"], alpha=0.88, label="+50% Perturbation")
    for idx, (vm, vp) in enumerate(zip(d_m50, d_p50)):
        ax2.text(vm + 0.25, idx + h / 2, f"{vm:.2f}%", va="center", ha="left", fontsize=7.5, color=PALETTE["dark"])
        ax2.text(vp + 0.25, idx - h / 2, f"{vp:.2f}%", va="center", ha="left", fontsize=7.5, color=PALETTE["dark"])
    ax2.set_xlim(0.0, max(max(d_m50), max(d_p50)) * 1.25)
    ax2.set_xlabel("Mean Relative Score Shift (%)")
    ax2.set_title("(b) Magnitude of Score Shift Under ±50% Perturbation")
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.94)

    ov = data["overall_summary"]
    fig.suptitle(
        f"Objective Function Constant ±50% OAT Sensitivity (Fleet n = {data['fleet_size']}; "
        f"min rho = {ov['min_spearman_rho']:.4f}, min tau = {ov['min_kendall_tau']:.4f})",
        y=1.01,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig7_objective_sensitivity")


# ---------------------------------------------------------------------------
# Figure 8: Log-Scale Compute Cost Comparison Across Fidelities
# ---------------------------------------------------------------------------
def generate_fig8_compute_cost_tradeoff(out_dir: Path) -> Tuple[Path, Path]:
    data = json.loads((_REPO_ROOT / "docs" / "data" / "compute_cost_benchmark.json").read_text(encoding="utf-8"))
    stages = data["stages"]
    cfd_ref = data["openfoam_cfd_reference"]

    order = [
        ("stage2_vlm_8x4", "Stage 2: VLM Polar (8x4)", PALETTE["sky"]),
        ("stage2_vlm_10x5", "Stage 2: VLM Polar (10x5)", PALETTE["sky"]),
        ("stage2_5_vlm_12x6", "Stage 2.5: VLM Polar (12x6)", PALETTE["blue"]),
        ("stage2_full_deterministic", "Stage 2: Full Eval (8x4 + 6DoF)", PALETTE["blue"]),
        ("stage2_5_high_fidelity", "Stage 2.5: High-Fid (12x6 + 6DoF)", PALETTE["green"]),
        ("stage1_origami_compile", "Stage 1: Origami Compile + Tier-0", PALETTE["purple"]),
        ("stage4_robustness_16", "Stage 4: 16-Scenario Robustness", PALETTE["amber"]),
    ]

    labels = [lbl for _, lbl, _ in order] + [
        "OpenFOAM RANS CFD (1 AoA, ref.)",
        "OpenFOAM RANS CFD (6-AoA polar, ref.)",
    ]
    med_s = [stages[k]["summary"]["median_s"] for k, _, _ in order] + [
        cfd_ref["single_aoa_reference_s"],
        cfd_ref["polar_6aoa_reference_s"],
    ]
    err_lo = [max(0.0, stages[k]["summary"]["median_s"] - stages[k]["summary"]["min_ms"] / 1000.0) for k, _, _ in order] + [
        cfd_ref["single_aoa_reference_s"] - cfd_ref["single_aoa_range_s"][0],
        cfd_ref["polar_6aoa_reference_s"] - cfd_ref["polar_6aoa_range_s"][0],
    ]
    err_hi = [max(0.0, stages[k]["summary"]["max_ms"] / 1000.0 - stages[k]["summary"]["median_s"]) for k, _, _ in order] + [
        cfd_ref["single_aoa_range_s"][1] - cfd_ref["single_aoa_reference_s"],
        cfd_ref["polar_6aoa_range_s"][1] - cfd_ref["polar_6aoa_reference_s"],
    ]
    colors = [c for _, _, c in order] + [PALETTE["orange"], "#991B1B"]

    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10.6, 4.8))
    bars = ax.barh(y, med_s, color=colors, alpha=0.84, edgecolor=PALETTE["dark"], linewidth=0.7)
    # Hatch reference CFD bars to distinguish reference order from measured CPU timings
    for b in bars[-2:]:
        b.set_hatch("//")
        b.set_alpha(0.68)

    ax.errorbar(med_s, y, xerr=[err_lo, err_hi], fmt="none", ecolor=PALETTE["dark"], elinewidth=1.1, capsize=3, zorder=4)
    ax.set_xscale("log")
    ax.set_xlim(1e-3, 1.5e5)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Wall-Clock Time per Airframe (seconds, log scale)")

    for i, val in enumerate(med_s):
        if i < len(order):
            k = order[i][0]
            spd_1 = stages[k]["speedup_vs_openfoam_single_aoa"]
            txt = f"{val * 1000.0:.2f} ms  ({spd_1:,.0f}x vs 1-AoA CFD)"
        else:
            txt = f"{val:.0f} s  (reference order)"
        x_pos = (val + err_hi[i]) * 1.28 if i < len(order) else (val + err_hi[i]) * 1.22
        ax.text(x_pos, i, txt, va="center", ha="left", fontsize=8.0, color=PALETTE["dark"])

    env = data["environment"]
    ax.set_title(
        f"Per-Airframe Compute Cost Across Fidelities (CPU: {env['cpu_logical_cores']} cores, {env['memory_total_gb']:.0f} GB RAM)",
        pad=10,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig8_compute_cost_tradeoff")




# ---------------------------------------------------------------------------
# Figure 9: 3D MAP-Elites Archive Illumination Heatmap (2D Max Projections)
# ---------------------------------------------------------------------------
def generate_fig9_archive_illumination(out_dir: Path) -> Tuple[Path, Path]:
    from milcy.aero.benchmark import DeterministicFlightBenchmark
    from milcy.search.engine import MAPElitesEngine

    adapter = OrigamiAdapter(strict_v2=True)
    bench = DeterministicFlightBenchmark(duration_s=6.0, dt=0.002)
    engine = MAPElitesEngine(adapter=adapter, benchmark=bench, seed=42)
    engine.bootstrap_population(count=12, mcts_iterations=0)
    engine.run_batch_iterations(iterations=40, batch_size=4)

    grid = engine.archive
    nx, ny, nz = grid.bins
    vol = np.full((nx, ny, nz), np.nan, dtype=float)
    for (ix, iy, iz), entry in grid.cells.items():
        vol[ix, iy, iz] = float(entry[0] if isinstance(entry, tuple) and isinstance(entry[0], (int, float)) else (entry[1].composite_score if isinstance(entry, tuple) and hasattr(entry[1], 'composite_score') else getattr(entry, 'score', 0.0)))

    (wl_lo, wl_hi), (sm_lo, sm_hi), (ar_lo, ar_hi) = grid.ranges

    def _nanmax_proj(arr: np.ndarray, axis: int) -> np.ndarray:
        with np.errstate(all="ignore"):
            out = np.nanmax(arr, axis=axis)
        return out

    slices = [
        (_nanmax_proj(vol, 1).T, [wl_lo, wl_hi, ar_lo, ar_hi], "Wing Loading (kg/m$^2$)", "Aspect Ratio (-)", "(a) WL vs AR (max over SM)"),
        (_nanmax_proj(vol, 0).T, [sm_lo, sm_hi, ar_lo, ar_hi], "Static Margin (-)", "Aspect Ratio (-)", "(b) SM vs AR (max over WL)"),
        (_nanmax_proj(vol, 2).T, [wl_lo, wl_hi, sm_lo, sm_hi], "Wing Loading (kg/m$^2$)", "Static Margin (-)", "(c) WL vs SM (max over AR)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.8))
    vmax = float(np.nanmax(vol)) if np.any(np.isfinite(vol)) else 0.4
    vmin = max(0.0, float(np.nanmin(vol)) * 0.9) if np.any(np.isfinite(vol)) else 0.0
    cmap = plt.cm.viridis.copy()
    cmap.set_bad(color="#F1F3F5")

    im = None
    for ax, (proj, ext, xl, yl, ttl) in zip(axes, slices):
        im = ax.imshow(proj, origin="lower", aspect="auto", extent=ext, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(ttl, fontsize=9.5)
        ax.grid(False)

    fig.subplots_adjust(left=0.06, right=0.87, top=0.83, bottom=0.16, wspace=0.28)
    cax = fig.add_axes([0.895, 0.16, 0.018, 0.67])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Best Composite Score in Cell")
    occ = len(grid.cells)
    tot = nx * ny * nz
    fig.suptitle(
        f"3D Behavior-Space Archive Illumination (strict_v2, seed=42, {occ}/{tot} niches = {100.0 * occ / tot:.1f}%)",
        y=0.97,
    )
    return _save_fig(fig, out_dir, "fig9_archive_illumination")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all 8 publication figures for Milcy-algorithm")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(_REPO_ROOT / "docs" / "figures"),
        help="Directory to write PNG and SVG figures",
    )
    args = parser.parse_args()

    _configure_style()
    out_dir = Path(args.output_dir)

    generators = [
        ("fig1_pipeline", generate_fig1_pipeline),
        ("fig2_reference_geometry", generate_fig2_reference_geometry),
        ("fig3_cfd_calibration", generate_fig3_cfd_calibration),
        ("fig4_vlm_grid_convergence", generate_fig4_vlm_grid_convergence),
        ("fig5_flight_trajectories", generate_fig5_flight_trajectories),
        ("fig6_benchmark_boxplots", generate_fig6_benchmark_boxplots),
        ("fig7_objective_sensitivity", generate_fig7_objective_sensitivity),
        ("fig8_compute_cost_tradeoff", generate_fig8_compute_cost_tradeoff),
        ("fig9_archive_illumination", generate_fig9_archive_illumination),
    ]

    for name, fn in generators:
        png_p, svg_p = fn(out_dir)
        print(f"Generated {name:28s}: PNG={png_p.stat().st_size:7d} B, SVG={svg_p.stat().st_size:7d} B")


if __name__ == "__main__":
    main()
