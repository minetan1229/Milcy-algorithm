# Milcy-algorithm Multi-Seed Ablation & Baseline Benchmark

Commit: `f1b72dd` | CFD Calibration: `1.3-openfoam-4param-map` | Seeds: [42, 43, 44, 45, 46, 47, 48, 49, 50, 51] | Iterations: 150 | Duration: 6.0s | Batch: 4 | MCTS: 12 | Grid: [6, 6, 6]

## Variant Comparison (Stage 2 + Stage 4 Robustness)

| Variant | Evals (mean) | Best Score (mean +/- std; med / IQR) | QD Score (mean +/- std; med / IQR) | Coverage (mean) | Stage 4 Robustness (mean +/- std; med / IQR) | p-val vs full (Best / QD / Rob) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `full_milcy` | 153.0 | 0.794 +/- 0.030 (0.808 / 0.037) | 6.091 +/- 1.036 (5.804 / 1.546) | 0.047 | 0.455 +/- 0.110 (0.495 / 0.133) | - |
| `no_surrogate` | 153.0 | 0.794 +/- 0.046 (0.793 / 0.036) | 6.421 +/- 0.708 (6.497 / 0.757) | 0.050 | 0.514 +/- 0.106 (0.491 / 0.092) | 0.4274 / 0.4727 / 0.4727 |
| `no_perturbation` | 153.0 | 0.788 +/- 0.033 (0.804 / 0.042) | 6.185 +/- 1.122 (6.243 / 1.618) | 0.045 | 0.457 +/- 0.058 (0.459 / 0.067) | 0.4727 / 0.9698 / 0.7913 |
| `no_mcts` | 155.1 | 0.827 +/- 0.050 (0.815 / 0.063) | 7.089 +/- 1.378 (7.118 / 1.770) | 0.057 | 0.572 +/- 0.140 (0.578 / 0.186) | 0.1859 / 0.1212 / 0.0539 |
| `random_search` | 151.4 | 0.697 +/- 0.075 (0.683 / 0.055) | 3.515 +/- 0.460 (3.511 / 0.434) | 0.065 | 0.650 +/- 0.113 (0.668 / 0.156) | 0.0073 / 0.0002 / 0.0022 |

## Hand-Designed Reference Baselines (Tier-0 Validated)

| Reference Design | Tier 0 Valid | Composite Score | Low Speed Dist (m) | Mid Speed Dist (m) | Stage 4 Robustness |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ref_classic_dart` | YES | 0.2509 | 5.14 | 8.74 | 0.5318 |
| `ref_balanced_glider` | YES | 0.6459 | 9.48 | 14.81 | 0.2884 |
| `ref_wide_glider` | YES | 0.6348 | 9.69 | 15.57 | 0.2408 |
