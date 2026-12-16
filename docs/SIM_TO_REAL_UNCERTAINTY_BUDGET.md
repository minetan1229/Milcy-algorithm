# Sim-to-Real Integrated Uncertainty Budget & Pre-Registered Pass/Fail Criteria

Addresses peer-review item **9-1** (aligned with Issue #74 indoor flight test protocol). All distance sensitivities are propagated live through the 6DoF integrator on a `strict_v2`-passing, aeroelastically valid pure-A4 (80 g/m², 0.0 g ballast) glider.

- **Reference Airframe**: `rep_strict_v2_budget` (wingspan `150.8 mm`, mass `4.99 g`, `strict_v2=True`)
- **Nominal Mid-Speed (10 m/s) Glide Distance**: `7.82 m`
- **RSS Combined Uncertainty**: `±6.76 m` (`±86.4%`) → interval `[1.07, 14.58] m`
- **Conservative Linear-Sum Bound**: `±11.97 m` (`±152.9%`) → interval `[0.00, 19.79] m`

## Error Source Breakdown

| ID | Uncertainty Source | Input / Grounding | ΔD (m) | Relative (%) |
| --- | --- | --- | ---: | ---: |
| `u_num_cfd` | CFD numerical discretization (C_L GCI, C_D & C_m med/fine diff) | C_L ±0.90% (±0.02m), C_D ±3.58% (±0.03m), C_m_alpha ±37.1% (±0.75m) | ±0.75 | ±9.6% |
| `vlm_loao_cl_cd` | VLM-to-CFD LOAO lift & drag residuals (C_L, C_D) | ±cl_rmse=0.0292 (±2.67m), ±cd_rmse=0.0065 (±0.35m) | ±2.70 | ±34.5% |
| `vlm_loao_cm0` | VLM-to-CFD LOAO pitching-moment residual (C_m0) | ±cm_rmse=0.0069 (dominant pitch-trim sensitivity) | ±5.97 | ±76.3% |
| `added_mass_omission` | Anisotropic added-mass omission (default OFF vs ON) | D_ON=8.95m vs D_OFF=7.82m | ±1.12 | ±14.4% |
| `aeroelastic_wing_flex` | Quasi-static aeroelastic wing flex (benchmark flex vs rigid polar) | D_flex=7.70m vs D_rigid=7.82m | ±0.12 | ±1.6% |
| `ground_effect_wieselsberger` | Ground effect omission (Wieselsberger at approach h/b=1.0) | h/b=1.0 (shift=0.39%; launch h/b=9.9 negligible) | ±0.00 | ±0.0% |
| `hand_fold_springback` | Strict-v2-legal hand-fold crease springback (dihedral & winglet) | ±2.0 deg dihedral (±0.00m), ±5.0 deg winglet (±0.04m) | ±0.04 | ±0.5% |
| `launch_speed_jitter` | Indoor manual launch speed jitter | ±0.5 m/s around 10.0 m/s | ±0.35 | ±4.4% |
| `launch_pitch_jitter` | Indoor manual launch pitch jitter | ±3.0 deg around 0.0 deg | ±0.92 | ±11.8% |
| **RSS** | **Root-Sum-Square Combined** | Independent error sources | **±6.76** | **±86.4%** |
| **Linear** | **Conservative Worst-Case Sum** | Correlated / systematic bound | **±11.97** | **±152.9%** |

## Pre-Registered Indoor Flight-Test Pass/Fail Criteria

| Criterion | Metric | Pass Threshold | Failure Action |
| --- | --- | --- | --- |
| **SR-1** | Rank preservation (Spearman rho, predicted vs measured mean glide distance) | rho >= 0.60 and one-sided p < 0.05 across >= 8 airframes | Reject simulation ranking claim; recalibrate VLM/6DoF damping and CG model |
| **SR-2** | Absolute distance calibration coverage | >= 75% of airframes have measured mean distance within [D_sim - RSS_bound, D_sim + RSS_bound] | Attribute systematic bias to C_m0 / C_D0 calibration or added-mass term |
| **SR-3** | Elite vs hand-folded superiority | Top MAP-Elites group mean distance > hand-folded group mean distance (one-sided Mann-Whitney U p < 0.05, Cliff's delta >= 0.33) | Report null/negative real-world transfer honestly in main text and abstract |
| **SR-4** | Hand-foldability manufacturing yield | >= 80% of strict_v2-passing elite airframes successfully folded within ±2 mm chord/span tolerance | Tighten strict_v2 geometric thresholds (min panel width / gusset angle) |
