# Milcy-algorithm Multi-Seed Ablation & Baseline Benchmark

Commit: `a9191a9` | CFD Calibration: `1.3-openfoam-4param-map` | Seeds: [42, 43, 44, 45, 46, 47, 48, 49, 50, 51] | Iterations: 150 | Duration: 6.0s | Batch: 4 | MCTS: 12 | Grid: [6, 6, 6]

## Variant Comparison (Stage 2 + Stage 4 Robustness)

| Variant | Evals (mean) | Best Score (mean +/- std; med / IQR) | QD Score (mean +/- std; med / IQR) | Coverage (mean) | Stage 4 Robustness (mean +/- std; med / IQR) | p-val vs full (Best / QD / Rob; raw) | Holm-adj p vs full (Best / QD / Rob) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `full_milcy` | 153.0 | 0.804 +/- 0.044 (0.810 / 0.023) | 4.842 +/- 1.353 (4.456 / 1.393) | 0.034 | 0.512 +/- 0.132 (0.505 / 0.043) | - | - |
| `no_surrogate` | 153.0 | 0.799 +/- 0.045 (0.790 / 0.033) | 4.681 +/- 1.003 (4.886 / 1.073) | 0.035 | 0.487 +/- 0.151 (0.464 / 0.123) | 0.5708 / 0.9097 / 0.4727 | 1.0000 / 1.0000 / 1.0000 |
| `no_perturbation` | 153.0 | 0.795 +/- 0.040 (0.799 / 0.034) | 4.964 +/- 0.852 (4.937 / 0.885) | 0.037 | 0.462 +/- 0.094 (0.481 / 0.109) | 0.3447 / 0.7337 / 0.2413 | 1.0000 / 1.0000 / 1.0000 |
| `no_mcts` | 155.1 | 0.810 +/- 0.025 (0.812 / 0.009) | 5.151 +/- 1.390 (4.652 / 1.465) | 0.038 | 0.550 +/- 0.099 (0.538 / 0.130) | 0.2730 / 0.4274 / 0.6776 | 1.0000 / 1.0000 / 1.0000 |
| `random_search` | 151.4 | 0.697 +/- 0.075 (0.683 / 0.055) | 3.071 +/- 0.435 (3.062 / 0.596) | 0.050 | 0.650 +/- 0.113 (0.668 / 0.156) | 0.0046 / 0.0006 / 0.0211 | 0.0505 / 0.0070 / 0.2113 |

## Hand-Designed Reference Baselines (Tier-0 Validated)

| Reference Design | Tier 0 Valid | Composite Score | Low Speed Dist (m) | Mid Speed Dist (m) | Stage 4 Robustness |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ref_classic_dart` | YES | 0.2509 | 5.14 | 8.74 | 0.5318 |
| `ref_balanced_glider` | YES | 0.6459 | 9.48 | 14.81 | 0.2884 |
| `ref_wide_glider` | YES | 0.6348 | 9.69 | 15.57 | 0.2408 |
