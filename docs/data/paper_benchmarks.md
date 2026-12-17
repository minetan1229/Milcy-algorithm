# Milcy-algorithm Multi-Seed Ablation & Baseline Benchmark

Commit: `61fbdc6` | CFD Calibration: `1.3-openfoam-4param-map` | Seeds: [42, 43, 44, 45, 46, 47, 48, 49, 50, 51] | Eval Budget: 150 (bootstrap-inclusive) | Duration: 6.0s | Batch: 4 | MCTS: 12 | Strict v2: True | Grid: [6, 6, 6]

## Variant Comparison (Stage 2 + Stage 4 Robustness)

| Variant | Evals (mean) | Best Score (mean +/- std; med / IQR) | QD Score (mean +/- std; med / IQR) | Coverage (mean) | Stage 4 Robustness (mean +/- std; med / IQR) | p-val vs full (Best / QD / Rob) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cma_me` | 150.0 | 0.324 +/- 0.008 (0.323 / 0.010) | 4.396 +/- 0.622 (4.462 / 0.591) | 0.075 | 0.371 +/- 0.044 (0.378 / 0.031) | 0.0006 / 0.0006 / 0.9698 |
| `full_milcy` | 150.0 | 0.293 +/- 0.016 (0.287 / 0.014) | 2.844 +/- 0.588 (2.849 / 0.833) | 0.050 | 0.386 +/- 0.050 (0.372 / 0.076) | - |
| `cma_es` | 150.0 | 0.323 +/- 0.007 (0.324 / 0.006) | 3.890 +/- 0.307 (3.941 / 0.285) | 0.066 | 0.358 +/- 0.042 (0.360 / 0.049) | 0.0008 / 0.0008 / 0.1859 |
| `no_surrogate` | 150.0 | 0.273 +/- 0.009 (0.276 / 0.011) | 2.064 +/- 0.330 (2.011 / 0.115) | 0.038 | 0.399 +/- 0.084 (0.375 / 0.137) | 0.0017 / 0.0036 / 0.9698 |
| `no_perturbation` | 150.0 | 0.289 +/- 0.016 (0.286 / 0.007) | 2.389 +/- 0.576 (2.497 / 0.731) | 0.043 | 0.369 +/- 0.062 (0.366 / 0.068) | 0.5452 / 0.1405 / 0.7054 |
| `no_mcts` | 150.0 | 0.297 +/- 0.016 (0.294 / 0.025) | 2.666 +/- 0.375 (2.675 / 0.520) | 0.046 | 0.365 +/- 0.040 (0.366 / 0.064) | 0.6232 / 0.5708 / 0.5708 |
| `random_search` | 150.0 | 0.000 +/- 0.000 (0.000 / 0.000) | 0.000 +/- 0.000 (0.000 / 0.000) | 0.000 | 0.000 +/- 0.000 (0.000 / 0.000) | < 1e-4 / < 1e-4 / < 1e-4 |

### Multiplicity-Corrected & Paired Effect Sizes (vs `full_milcy`)

> **Metric Hierarchy:** Primary = `qd_score`, `best_score`; Secondary = `coverage`, `top_robustness_score`.

| Variant | Holm-Adj MW p (Best / QD / Rob) | Paired Wilcoxon p (Best / QD / Rob) | Cliff's delta (Best / QD / Rob) | Coverage (Holm MW p / Wilcoxon p / Cliff's d) |
| :--- | :---: | :---: | :---: | :---: |
| `cma_me` | 0.0117 / 0.0117 / 1.0000 | 0.0020 / 0.0020 / 0.4316 | -0.920 / -0.920 / +0.020 | 0.0138 / 0.0039 / -0.890 |
| `full_milcy` | - | - | - | - |
| `cma_es` | 0.0138 / 0.0138 / 1.0000 | 0.0020 / 0.0020 / 0.1602 | -0.900 / -0.900 / +0.360 | 0.0312 / 0.0078 / -0.810 |
| `no_surrogate` | 0.0256 / 0.0469 / 1.0000 | 0.0039 / 0.0039 / 0.6250 | +0.840 / +0.780 / +0.020 | 0.0469 / 0.0039 / +0.750 |
| `no_perturbation` | 1.0000 / 1.0000 / 1.0000 | 0.2500 / 0.0840 / 0.1641 | +0.170 / +0.400 / +0.110 | 1.0000 / 0.0625 / +0.370 |
| `no_mcts` | 1.0000 / 1.0000 / 1.0000 | 0.7695 / 0.6953 / 0.2754 | -0.140 / +0.160 / +0.160 | 1.0000 / 0.3047 / +0.230 |
| `random_search` | 0.0015 / 0.0015 / 0.0015 | 0.0020 / 0.0020 / 0.0020 | +1.000 / +1.000 / +1.000 | 0.0014 / 0.0020 / +1.000 |

### Bootstrap 95% Confidence Intervals for Variant Means (2,000 resamples)

| Variant | Best Score 95% CI | QD Score 95% CI | Coverage 95% CI | Stage 4 Robustness 95% CI |
| :--- | :---: | :---: | :---: | :---: |
| `cma_me` | [0.319, 0.328] | [4.013, 4.752] | [0.069, 0.082] | [0.345, 0.395] |
| `full_milcy` | [0.285, 0.303] | [2.511, 3.198] | [0.045, 0.056] | [0.357, 0.415] |
| `cma_es` | [0.319, 0.327] | [3.707, 4.058] | [0.062, 0.070] | [0.333, 0.380] |
| `no_surrogate` | [0.267, 0.278] | [1.871, 2.267] | [0.035, 0.041] | [0.352, 0.451] |
| `no_perturbation` | [0.280, 0.299] | [2.033, 2.707] | [0.037, 0.049] | [0.333, 0.405] |
| `no_mcts` | [0.288, 0.307] | [2.453, 2.870] | [0.043, 0.050] | [0.342, 0.387] |
| `random_search` | [0.000, 0.000] | [0.000, 0.000] | [0.000, 0.000] | [0.000, 0.000] |

## Hand-Designed Reference Baselines (Tier-0 Validated)

| Reference Design | Tier 0 Valid | Composite Score | Low Speed Dist (m) | Mid Speed Dist (m) | Stage 4 Robustness |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ref_classic_dart` | YES | 0.2110 | 4.95 | 7.69 | 0.2105 |
| `ref_balanced_glider` | YES | 0.2253 | 5.26 | 8.10 | 0.3359 |
| `ref_wide_glider` | YES | 0.2285 | 5.73 | 8.75 | 0.4811 |
