# Milcy-algorithm Multi-Seed Ablation & Baseline Benchmark

Commit: `e7ac26d` | CFD Calibration: `1.3-openfoam-4param-map` | Seeds: [42, 43, 44, 45, 46] | Iterations: 24 | Duration: 6.0s | Batch: 4 | MCTS: 12 | Grid: [6, 6, 6]

## Variant Comparison (Stage 2 + Stage 4 Robustness)

| Variant | Evals (mean) | Best Score (mean +/- std; med / IQR) | QD Score (mean +/- std; med / IQR) | Coverage (mean) | Stage 4 Robustness (mean +/- std; med / IQR) | p-val vs full (Best / QD / Rob) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `full_milcy` | 24.6 | 0.765 +/- 0.100 (0.727 / 0.117) | 3.403 +/- 0.882 (3.378 / 0.949) | 0.031 | 0.715 +/- 0.063 (0.709 / 0.086) | - |
| `no_surrogate` | 24.6 | 0.754 +/- 0.079 (0.752 / 0.099) | 2.787 +/- 0.433 (2.664 / 0.501) | 0.031 | 0.756 +/- 0.039 (0.774 / 0.060) | 0.9166 / 0.3095 / 0.2492 |
| `no_perturbation` | 24.6 | 0.765 +/- 0.100 (0.727 / 0.117) | 3.403 +/- 0.882 (3.378 / 0.949) | 0.031 | 0.715 +/- 0.063 (0.709 / 0.086) | 1.0000 / 1.0000 / 1.0000 |
| `no_mcts` | 23.4 | 0.877 +/- 0.029 (0.883 / 0.043) | 2.585 +/- 0.357 (2.615 / 0.141) | 0.026 | 0.728 +/- 0.023 (0.739 / 0.035) | 0.0952 / 0.1508 / 1.0000 |
| `random_search` | 24.2 | 0.703 +/- 0.062 (0.713 / 0.097) | 2.701 +/- 0.605 (2.569 / 0.450) | 0.032 | 0.663 +/- 0.062 (0.665 / 0.085) | 0.4206 / 0.3095 / 0.3095 |

## Hand-Designed Reference Baselines (Tier-0 Validated)

| Reference Design | Tier 0 Valid | Composite Score | Low Speed Dist (m) | Mid Speed Dist (m) | Stage 4 Robustness |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ref_classic_dart` | YES | 0.3610 | 5.18 | 11.16 | 0.2507 |
| `ref_balanced_glider` | YES | 0.5922 | 7.57 | 15.64 | 0.7369 |
| `ref_wide_glider` | YES | 0.2673 | 10.58 | 14.07 | 0.6115 |
