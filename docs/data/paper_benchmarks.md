# Milcy-algorithm Multi-Seed Ablation & Baseline Benchmark

Commit: `1082502` | CFD Calibration: `1.3-openfoam-4param-map` | Seeds: [42, 43, 44, 45, 46, 47, 48, 49, 50, 51] | Iterations: 150 | Duration: 6.0s | Batch: 4 | MCTS: 12 | Grid: [6, 6, 6]

## Variant Comparison (Stage 2 + Stage 4 Robustness)

| Variant | Evals (mean) | Best Score (mean +/- std; med / IQR) | QD Score (mean +/- std; med / IQR) | Coverage (mean) | Stage 4 Robustness (mean +/- std; med / IQR) | Holm-adjusted MW p vs full (Best / QD / Rob) | Cliff's delta vs full (Best / QD / Rob) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `full_milcy` | 153.0 | 0.791 +/- 0.019 (0.796 / 0.019) | 7.028 +/- 1.275 (6.503 / 1.854) | 0.052 | 0.538 +/- 0.093 (0.540 / 0.051) | - | - |
| `no_surrogate` | 153.0 | 0.776 +/- 0.043 (0.767 / 0.035) | 7.627 +/- 1.312 (7.426 / 2.135) | 0.063 | 0.486 +/- 0.123 (0.439 / 0.119) | 0.6810 / 1.0000 / 1.0000 | +0.480 / -0.320 / +0.320 |
| `no_perturbation` | 153.0 | 0.784 +/- 0.013 (0.784 / 0.012) | 6.565 +/- 0.998 (6.273 / 0.779) | 0.050 | 0.501 +/- 0.057 (0.488 / 0.086) | 1.0000 / 1.0000 / 1.0000 | +0.280 / +0.180 / +0.240 |
| `no_mcts` | 153.0 | 0.798 +/- 0.061 (0.795 / 0.031) | 8.107 +/- 1.849 (7.967 / 2.563) | 0.069 | 0.568 +/- 0.128 (0.531 / 0.235) | 1.0000 / 0.6810 / 1.0000 | -0.080 / -0.480 / -0.040 |
| `random_search` | 151.4 | 0.699 +/- 0.074 (0.684 / 0.042) | 3.542 +/- 0.543 (3.620 / 0.687) | 0.068 | 0.665 +/- 0.083 (0.665 / 0.156) | 0.0728 / 0.0022 / 0.0397 | +0.720 / +1.000 / -0.780 |

## Hand-Designed Reference Baselines (Tier-0 Validated)

| Reference Design | Tier 0 Valid | Composite Score | Low Speed Dist (m) | Mid Speed Dist (m) | Stage 4 Robustness |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ref_classic_dart` | YES | 0.2502 | 5.07 | 8.72 | 0.5310 |
| `ref_balanced_glider` | YES | 0.6282 | 9.02 | 14.81 | 0.2880 |
| `ref_wide_glider` | YES | 0.6237 | 9.24 | 15.69 | 0.2403 |
