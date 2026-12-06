# Milcy-algorithm Multi-Seed Ablation & Baseline Benchmark

Commit: `a791377` | CFD Calibration: `1.3-openfoam-4param-map` | Seeds: [42, 43, 44, 45, 46] | Iterations: 24 | Duration: 6.0s | Batch: 4 | MCTS: 12 | Grid: [6, 6, 6]

## Variant Comparison (Stage 2 + Stage 4 Robustness)

| Variant | Evals (mean) | Best Score (mean +/- std; med / IQR) | QD Score (mean +/- std; med / IQR) | Coverage (mean) | Stage 4 Robustness (mean +/- std; med / IQR) | p-val vs full (Best / QD / Rob) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `full_milcy` | 24.6 | 0.867 +/- 0.108 (0.827 / 0.128) | 3.854 +/- 1.039 (3.793 / 1.167) | 0.031 | 0.715 +/- 0.063 (0.709 / 0.086) | - |
| `no_surrogate` | 24.6 | 0.858 +/- 0.086 (0.855 / 0.116) | 3.131 +/- 0.449 (2.979 / 0.536) | 0.031 | 0.756 +/- 0.039 (0.774 / 0.060) | 0.9166 / 0.4206 / 0.2492 |
| `no_perturbation` | 24.6 | 0.867 +/- 0.108 (0.827 / 0.128) | 3.854 +/- 1.039 (3.793 / 1.167) | 0.031 | 0.715 +/- 0.063 (0.709 / 0.086) | 1.0000 / 1.0000 / 1.0000 |
| `no_mcts` | 23.4 | 0.977 +/- 0.031 (0.985 / 0.048) | 2.846 +/- 0.398 (2.925 / 0.273) | 0.026 | 0.728 +/- 0.023 (0.739 / 0.035) | 0.0952 / 0.1508 / 1.0000 |
| `random_search` | 24.2 | 0.782 +/- 0.066 (0.748 / 0.106) | 2.966 +/- 0.618 (2.844 / 0.460) | 0.032 | 0.683 +/- 0.063 (0.713 / 0.060) | 0.4206 / 0.2222 / 0.6905 |

## Hand-Designed Reference Baselines (Tier-0 Validated)

| Reference Design | Tier 0 Valid | Composite Score | Low Speed Dist (m) | Mid Speed Dist (m) | Stage 4 Robustness |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ref_classic_dart` | YES | 0.3610 | 5.18 | 11.16 | 0.2507 |
| `ref_balanced_glider` | YES | 0.6737 | 7.57 | 15.64 | 0.7369 |
| `ref_wide_glider` | YES | 0.2888 | 10.58 | 14.07 | 0.6115 |
