# Milcy-algorithm Multi-Seed Ablation & Baseline Benchmark

Commit: `badee80` | CFD Calibration: `1.3-openfoam-4param-map` | Seeds: [42, 43, 44, 45, 46] | Iterations: 150 | Duration: 6.0s | Batch: 4 | MCTS: 12 | Grid: [6, 6, 6]

## Variant Comparison (Stage 2 + Stage 4 Robustness)

| Variant | Evals (mean) | Best Score (mean +/- std; med / IQR) | QD Score (mean +/- std; med / IQR) | Coverage (mean) | Stage 4 Robustness (mean +/- std; med / IQR) | p-val vs full (Best / QD / Rob) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `full_milcy` | 153.0 | 0.802 +/- 0.016 (0.806 / 0.013) | 4.666 +/- 0.896 (4.601 / 0.565) | 0.034 | 0.462 +/- 0.061 (0.420 / 0.092) | - |
| `no_surrogate` | 153.0 | 0.804 +/- 0.035 (0.817 / 0.048) | 4.404 +/- 0.491 (4.431 / 0.347) | 0.031 | 0.436 +/- 0.126 (0.463 / 0.154) | 0.6905 / 0.4206 / 1.0000 |
| `no_perturbation` | 153.0 | 0.808 +/- 0.033 (0.819 / 0.062) | 4.564 +/- 0.381 (4.606 / 0.610) | 0.033 | 0.442 +/- 0.104 (0.432 / 0.141) | 0.8413 / 0.8413 / 1.0000 |
| `no_mcts` | 153.6 | 0.817 +/- 0.075 (0.813 / 0.047) | 4.053 +/- 1.021 (4.388 / 1.260) | 0.033 | 0.592 +/- 0.070 (0.603 / 0.052) | 0.6905 / 0.2222 / 0.0317 |
| `random_search` | 151.4 | 0.726 +/- 0.048 (0.694 / 0.071) | 4.386 +/- 0.881 (4.074 / 1.039) | 0.069 | 0.702 +/- 0.045 (0.721 / 0.014) | 0.0159 / 0.5476 / 0.0079 |

## Hand-Designed Reference Baselines (Tier-0 Validated)

| Reference Design | Tier 0 Valid | Composite Score | Low Speed Dist (m) | Mid Speed Dist (m) | Stage 4 Robustness |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ref_classic_dart` | YES | 0.2502 | 5.08 | 8.71 | 0.4746 |
| `ref_balanced_glider` | YES | 0.6287 | 9.10 | 14.78 | 0.2889 |
| `ref_wide_glider` | YES | 0.6420 | 9.24 | 15.62 | 0.2372 |
