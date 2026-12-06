# Milcy-algorithm Multi-Seed Ablation & Baseline Benchmark

Commit: `ab6fdd7` | CFD Calibration: `1.3-openfoam-4param-map` | Seeds: [42, 43, 44, 45, 46] | Iterations: 24 | Duration: 6.0s | Batch: 4 | MCTS: 12 | Grid: [6, 6, 6]

## Variant Comparison (Stage 2 + Stage 4 Robustness)

| Variant | Evals (mean) | Best Score (mean +/- std; med / IQR) | QD Score (mean +/- std; med / IQR) | Coverage (mean) | Stage 4 Robustness (mean +/- std; med / IQR) | p-val vs full (Best / QD / Rob) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `full_milcy` | 26.2 | 0.651 +/- 0.019 (0.649 / 0.023) | 2.406 +/- 0.437 (2.431 / 0.558) | 0.021 | 0.473 +/- 0.256 (0.313 / 0.442) | - |
| `no_surrogate` | 26.6 | 0.639 +/- 0.057 (0.650 / 0.064) | 1.876 +/- 0.633 (1.789 / 0.838) | 0.016 | 0.584 +/- 0.239 (0.738 / 0.383) | 1.0000 / 0.2222 / 0.4206 |
| `no_perturbation` | 26.2 | 0.651 +/- 0.019 (0.649 / 0.023) | 2.288 +/- 0.390 (2.227 / 0.210) | 0.020 | 0.473 +/- 0.256 (0.313 / 0.442) | 1.0000 / 0.5284 / 1.0000 |
| `no_mcts` | 25.0 | 0.686 +/- 0.113 (0.655 / 0.118) | 1.828 +/- 0.832 (1.729 / 0.483) | 0.019 | 0.636 +/- 0.184 (0.716 / 0.065) | 1.0000 / 0.1508 / 0.4206 |
| `random_search` | 26.2 | 0.660 +/- 0.017 (0.659 / 0.018) | 1.998 +/- 0.512 (2.195 / 0.564) | 0.018 | 0.563 +/- 0.243 (0.720 / 0.446) | 0.4206 / 0.1508 / 1.0000 |

## Hand-Designed Reference Baselines (Tier-0 Validated)

| Reference Design | Tier 0 Valid | Composite Score | Low Speed Dist (m) | Mid Speed Dist (m) | Stage 4 Robustness |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ref_classic_dart` | YES | 0.3120 | 5.25 | 9.09 | 0.4712 |
| `ref_balanced_glider` | YES | 0.5742 | 10.35 | 15.38 | 0.2387 |
| `ref_wide_glider` | YES | 0.4354 | 10.65 | 14.97 | 0.1795 |
