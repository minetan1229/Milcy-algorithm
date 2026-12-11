# Milcy-algorithm Multi-Seed Ablation & Baseline Benchmark

Commit: `eb1fc47` | CFD Calibration: `1.3-openfoam-4param-map` | Seeds: [42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61] | Iterations: 1000 | Duration: 6.0s | Batch: 4 | MCTS: 12 | Grid: [6, 6, 6]

## Variant Comparison (Stage 2 + Stage 4 Robustness)

| Variant | Evals (mean) | Best Score (mean +/- std; med / IQR) | QD Score (mean +/- std; med / IQR) | Coverage (mean) | Stage 4 Robustness (mean +/- std; med / IQR) | p-val vs full (Best / QD / Rob) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `full_milcy` | 1003.0 | 1.044 +/- 0.040 (1.039 / 0.059) | 20.576 +/- 1.580 (20.606 / 1.971) | 0.143 | 0.667 +/- 0.056 (0.673 / 0.101) | - |
| `no_surrogate` | 1003.0 | 1.001 +/- 0.064 (0.998 / 0.059) | 20.950 +/- 1.851 (21.167 / 2.909) | 0.155 | 0.681 +/- 0.045 (0.690 / 0.076) | 0.0133 / 0.4094 / 0.4570 |
| `no_perturbation` | 1003.0 | 1.060 +/- 0.034 (1.064 / 0.046) | 20.804 +/- 1.532 (20.970 / 2.400) | 0.146 | 0.667 +/- 0.038 (0.672 / 0.048) | 0.1806 / 0.4570 / 0.7353 |
| `no_mcts` | 1005.7 | 1.061 +/- 0.038 (1.070 / 0.061) | 20.638 +/- 1.527 (20.854 / 1.136) | 0.147 | 0.668 +/- 0.035 (0.671 / 0.046) | 0.1719 / 0.4903 / 0.9031 |
| `random_search` | 991.6 | 0.864 +/- 0.065 (0.849 / 0.101) | 11.751 +/- 1.118 (11.529 / 1.808) | 0.155 | 0.643 +/- 0.053 (0.654 / 0.068) | < 1e-4 / < 1e-4 / 0.1556 |

### Multiplicity-Corrected & Paired Effect Sizes (vs `full_milcy`)

> **Metric Hierarchy:** Primary = `qd_score`, `best_score`; Secondary = `coverage`, `top_robustness_score`.

| Variant | Holm-Adj MW p (Best / QD / Rob) | Paired Wilcoxon p (Best / QD / Rob) | Cliff's delta (Best / QD / Rob) | Coverage (Holm MW p / Wilcoxon p / Cliff's d) |
| :--- | :---: | :---: | :---: | :---: |
| `full_milcy` | - | - | - | - |
| `no_surrogate` | 0.1598 / 1.0000 / 1.0000 | 0.0107 / 0.4304 / 0.3488 | +0.460 / -0.155 / -0.140 | 0.1309 / 0.0285 / -0.475 |
| `no_perturbation` | 1.0000 / 1.0000 / 1.0000 | 0.0973 / 0.6742 / 0.9273 | -0.250 / -0.140 / +0.065 | 1.0000 / 0.5064 / -0.185 |
| `no_mcts` | 1.0000 / 1.0000 / 1.0000 | 0.1429 / 0.7285 / 0.7012 | -0.255 / -0.130 / +0.025 | 1.0000 / 0.2004 / -0.260 |
| `random_search` | < 1e-4 / < 1e-4 / 1.0000 | < 1e-4 / < 1e-4 / 0.1327 | +0.995 / +1.000 / +0.265 | 0.0318 / 0.0037 / -0.562 |


### Bootstrap 95% Confidence Intervals for Variant Means (2,000 resamples)

| Variant | Best Score 95% CI | QD Score 95% CI | Coverage 95% CI | Stage 4 Robustness 95% CI |
| :--- | :---: | :---: | :---: | :---: |
| `full_milcy` | [1.027, 1.061] | [19.929, 21.247] | [0.138, 0.149] | [0.641, 0.690] |
| `no_surrogate` | [0.970, 1.026] | [20.147, 21.725] | [0.148, 0.161] | [0.661, 0.699] |
| `no_perturbation` | [1.045, 1.074] | [20.150, 21.434] | [0.141, 0.150] | [0.650, 0.683] |
| `no_mcts` | [1.045, 1.077] | [19.938, 21.273] | [0.143, 0.153] | [0.653, 0.683] |
| `random_search` | [0.837, 0.891] | [11.255, 12.238] | [0.150, 0.159] | [0.619, 0.665] |

## Hand-Designed Reference Baselines (Tier-0 Validated)

| Reference Design | Tier 0 Valid | Composite Score | Low Speed Dist (m) | Mid Speed Dist (m) | Stage 4 Robustness |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ref_classic_dart` | YES | 0.2502 | 5.07 | 8.72 | 0.5310 |
| `ref_balanced_glider` | YES | 0.6282 | 9.02 | 14.81 | 0.2880 |
| `ref_wide_glider` | YES | 0.6237 | 9.24 | 15.69 | 0.2403 |
