# Milcy-algorithm Multi-Seed Ablation & Baseline Benchmark

Commit: `c92ebb5` | CFD Calibration: `1.3-openfoam-4param-map` | Seeds: [42, 43, 44, 45, 46, 47, 48, 49, 50, 51] | Iterations: 150 | Duration: 6.0s | Batch: 4 | MCTS: 12 | Grid: [6, 6, 6]

## Variant Comparison (Stage 2 + Stage 4 Robustness)

| Variant | Evals (mean) | Best Score (mean +/- std; med / IQR) | QD Score (mean +/- std; med / IQR) | Coverage (mean) | Stage 4 Robustness (mean +/- std; med / IQR) | Holm-adjusted MW p vs full (Best / QD / Rob) | Cliff's delta vs full (Best / QD / Rob) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `full_milcy` | 153.0 | 0.801 +/- 0.028 (0.792 / 0.018) | 4.465 +/- 1.256 (4.133 / 1.592) | 0.032 | 0.534 +/- 0.079 (0.527 / 0.057) | - | - |
| `no_surrogate` | 153.0 | 0.780 +/- 0.033 (0.784 / 0.045) | 5.371 +/- 0.838 (5.350 / 1.061) | 0.041 | 0.501 +/- 0.134 (0.496 / 0.125) | 1.0000 / 0.4851 / 1.0000 | +0.380 / -0.520 / +0.100 |
| `no_perturbation` | 153.0 | 0.779 +/- 0.034 (0.794 / 0.056) | 4.554 +/- 0.839 (4.444 / 0.886) | 0.034 | 0.485 +/- 0.120 (0.497 / 0.081) | 1.0000 / 1.0000 / 1.0000 | +0.180 / -0.160 / +0.380 |
| `no_mcts` | 153.0 | 0.820 +/- 0.075 (0.804 / 0.039) | 5.658 +/- 1.441 (6.103 / 2.382) | 0.044 | 0.563 +/- 0.096 (0.553 / 0.133) | 1.0000 / 0.7118 / 1.0000 | +0.040 / -0.460 / -0.300 |
| `random_search` | 151.4 | 0.699 +/- 0.074 (0.684 / 0.042) | 3.071 +/- 0.456 (3.034 / 0.567) | 0.050 | 0.665 +/- 0.083 (0.665 / 0.156) | 0.0911 / 0.0339 / 0.0339 | +0.700 / +0.800 / -0.800 |

## Hand-Designed Reference Baselines (Tier-0 Validated)

| Reference Design | Tier 0 Valid | Composite Score | Low Speed Dist (m) | Mid Speed Dist (m) | Stage 4 Robustness |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ref_classic_dart` | YES | 0.2502 | 5.07 | 8.72 | 0.5310 |
| `ref_balanced_glider` | YES | 0.6282 | 9.02 | 14.81 | 0.2880 |
| `ref_wide_glider` | YES | 0.6237 | 9.24 | 15.69 | 0.2403 |
