# Milcy-algorithm Multi-Seed Ablation & Baseline Benchmark

Commit: `36353a1` | CFD Calibration: `1.3-openfoam-4param-map` | Seeds: [42, 43, 44, 45, 46, 47, 48, 49, 50, 51] | Iterations: 150 | Duration: 6.0s | Batch: 4 | MCTS: 12 | Grid: [6, 6, 6]

## Variant Comparison (Stage 2 + Stage 4 Robustness)

| Variant | Evals (mean) | Best Score (mean +/- std; med / IQR) | QD Score (mean +/- std; med / IQR) | Coverage (mean) | Stage 4 Robustness (mean +/- std; med / IQR) | p-val vs full (Best / QD / Rob) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `full_milcy` | 147.4 | 0.810 +/- 0.096 (0.815 / 0.125) | 4.852 +/- 1.278 (4.985 / 1.812) | 0.035 | 0.583 +/- 0.179 (0.667 / 0.177) | - |
| `no_surrogate` | 148.6 | 0.762 +/- 0.062 (0.743 / 0.073) | 4.262 +/- 1.208 (3.832 / 1.962) | 0.030 | 0.575 +/- 0.187 (0.671 / 0.323) | 0.2730 / 0.2413 / 0.5708 |
| `no_perturbation` | 149.6 | 0.832 +/- 0.110 (0.816 / 0.167) | 4.709 +/- 1.375 (4.658 / 1.733) | 0.032 | 0.638 +/- 0.147 (0.700 / 0.057) | 0.7623 / 0.9097 / 0.2897 |
| `no_mcts` | 148.4 | 0.894 +/- 0.093 (0.925 / 0.098) | 5.695 +/- 1.383 (5.547 / 1.937) | 0.038 | 0.678 +/- 0.082 (0.710 / 0.031) | 0.0376 / 0.2123 / 0.1212 |
| `random_search` | 147.5 | 0.682 +/- 0.023 (0.678 / 0.036) | 3.150 +/- 0.349 (3.113 / 0.283) | 0.025 | 0.585 +/- 0.182 (0.692 / 0.285) | 0.0028 / 0.0058 / 0.6232 |

## Hand-Designed Reference Baselines (Tier-0 Validated)

| Reference Design | Tier 0 Valid | Composite Score | Low Speed Dist (m) | Mid Speed Dist (m) | Stage 4 Robustness |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ref_classic_dart` | YES | 0.3120 | 5.25 | 9.09 | 0.4712 |
| `ref_balanced_glider` | YES | 0.5742 | 10.35 | 15.38 | 0.2387 |
| `ref_wide_glider` | YES | 0.4354 | 10.65 | 14.97 | 0.1795 |
