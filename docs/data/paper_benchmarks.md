# Milcy-algorithm Multi-Seed Ablation & Baseline Benchmark

Commit: `4ec6839` | CFD Calibration: `1.3-openfoam-4param-map` | Seeds: [42, 43, 44, 45, 46, 47, 48, 49, 50, 51] | Eval Budget: 150 (bootstrap-inclusive) | Duration: 6.0s | Batch: 4 | MCTS: 12 | Strict v2: True | Grid: [6, 6, 6]

## Variant Comparison (Stage 2 + Stage 4 Robustness)

| Variant | Evals (mean) | Best Score (mean +/- std; med / IQR) | QD Score (mean +/- std; med / IQR) | Coverage (mean) | Stage 4 Robustness (mean +/- std; med / IQR) | p-val vs full (Best / QD / Rob) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cma_me` | 150.0 | 0.278 +/- 0.005 (0.276 / 0.008) | 3.992 +/- 0.449 (4.002 / 0.704) | 0.076 | 0.275 +/- 0.034 (0.266 / 0.047) | 0.3075 / 0.0003 / 0.7337 |
| `full_milcy` | 150.0 | 0.274 +/- 0.007 (0.275 / 0.006) | 2.815 +/- 0.503 (2.987 / 0.451) | 0.052 | 0.292 +/- 0.067 (0.269 / 0.062) | - |
| `cma_es` | 150.0 | 0.282 +/- 0.004 (0.284 / 0.005) | 3.813 +/- 0.541 (3.817 / 0.809) | 0.071 | 0.270 +/- 0.045 (0.290 / 0.067) | 0.0013 / 0.0017 / 0.5708 |
| `no_surrogate` | 150.0 | 0.260 +/- 0.012 (0.265 / 0.018) | 1.935 +/- 0.454 (1.866 / 0.691) | 0.038 | 0.299 +/- 0.060 (0.294 / 0.065) | 0.0058 / 0.0022 / 0.5205 |
| `no_perturbation` | 150.0 | 0.274 +/- 0.007 (0.275 / 0.006) | 2.707 +/- 0.507 (2.866 / 0.759) | 0.050 | 0.291 +/- 0.075 (0.269 / 0.069) | 0.8797 / 0.7912 / 0.9397 |
| `no_mcts` | 150.0 | 0.276 +/- 0.004 (0.276 / 0.002) | 2.534 +/- 0.425 (2.531 / 0.340) | 0.047 | 0.288 +/- 0.056 (0.276 / 0.056) | 0.7337 / 0.1405 / 0.9097 |
| `random_search` | 150.0 | 0.000 +/- 0.000 (0.000 / 0.000) | 0.000 +/- 0.000 (0.000 / 0.000) | 0.000 | 0.000 +/- 0.000 (0.000 / 0.000) | < 1e-4 / < 1e-4 / < 1e-4 |

### Multiplicity-Corrected & Paired Effect Sizes (vs `full_milcy`)

> **Metric Hierarchy:** Primary = `qd_score`, `best_score`; Secondary = `coverage`, `top_robustness_score`.

| Variant | Holm-Adj MW p (Best / QD / Rob) | Paired Wilcoxon p (Best / QD / Rob) | Cliff's delta (Best / QD / Rob) | Coverage (Holm MW p / Wilcoxon p / Cliff's d) |
| :--- | :---: | :---: | :---: | :---: |
| `cma_me` | 1.0000 / 0.0063 / 1.0000 | 0.1934 / 0.0020 / 0.6250 | -0.280 / -0.960 / +0.100 | 0.0052 / 0.0020 / -0.970 |
| `full_milcy` | - | - | - | - |
| `cma_es` | 0.0224 / 0.0273 / 1.0000 | 0.0059 / 0.0039 / 0.3223 | -0.860 / -0.840 / +0.160 | 0.0158 / 0.0039 / -0.880 |
| `no_surrogate` | 0.0753 / 0.0330 / 1.0000 | 0.0098 / 0.0039 / 0.6953 | +0.740 / +0.820 / -0.180 | 0.0592 / 0.0039 / +0.760 |
| `no_perturbation` | 1.0000 / 1.0000 / 1.0000 | 0.3750 / 0.1953 / 1.0000 | +0.050 / +0.080 / -0.030 | 1.0000 / 0.2500 / +0.140 |
| `no_mcts` | 1.0000 / 1.0000 / 1.0000 | 0.3750 / 0.2324 / 1.0000 | -0.100 / +0.400 / -0.040 | 1.0000 / 0.3281 / +0.380 |
| `random_search` | 0.0015 / 0.0015 / 0.0015 | 0.0020 / 0.0020 / 0.0020 | +1.000 / +1.000 / +1.000 | 0.0014 / 0.0020 / +1.000 |

### Bootstrap 95% Confidence Intervals for Variant Means (2,000 resamples)

| Variant | Best Score 95% CI | QD Score 95% CI | Coverage 95% CI | Stage 4 Robustness 95% CI |
| :--- | :---: | :---: | :---: | :---: |
| `cma_me` | [0.275, 0.280] | [3.733, 4.253] | [0.071, 0.082] | [0.255, 0.295] |
| `full_milcy` | [0.270, 0.277] | [2.504, 3.093] | [0.047, 0.057] | [0.258, 0.335] |
| `cma_es` | [0.280, 0.284] | [3.512, 4.136] | [0.065, 0.077] | [0.244, 0.295] |
| `no_surrogate` | [0.253, 0.267] | [1.667, 2.202] | [0.033, 0.044] | [0.263, 0.334] |
| `no_perturbation` | [0.269, 0.278] | [2.415, 2.997] | [0.045, 0.056] | [0.251, 0.338] |
| `no_mcts` | [0.273, 0.278] | [2.286, 2.778] | [0.042, 0.051] | [0.256, 0.323] |
| `random_search` | [0.000, 0.000] | [0.000, 0.000] | [0.000, 0.000] | [0.000, 0.000] |

## Hand-Designed Reference Baselines (Tier-0 Validated)

| Reference Design | Tier 0 Valid | Composite Score | Low Speed Dist (m) | Mid Speed Dist (m) | Stage 4 Robustness |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ref_classic_dart` | YES | 0.2043 | 4.85 | 7.55 | 0.2105 |
| `ref_balanced_glider` | YES | 0.2163 | 5.12 | 7.92 | 0.3357 |
| `ref_wide_glider` | YES | 0.2176 | 5.56 | 8.51 | 0.4008 |
