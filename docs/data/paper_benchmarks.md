# Milcy-algorithm Multi-Seed Ablation & Baseline Benchmark

Commit: `72168f0` | CFD Calibration: `1.3-openfoam-4param-map` | Seeds: [42, 43, 44, 45, 46, 47, 48, 49, 50, 51] | Iterations: 150 | Duration: 6.0s | Batch: 4 | MCTS: 12 | Grid: [6, 6, 6]

## Variant Comparison (Stage 2 + Stage 4 Robustness)

| Variant | Evals (mean) | Best Score (mean +/- std; med / IQR) | QD Score (mean +/- std; med / IQR) | Coverage (mean) | Stage 4 Robustness (mean +/- std; med / IQR) | p-val vs full (Best / QD / Rob) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `full_milcy` | 149.0 | 0.817 +/- 0.039 (0.801 / 0.061) | 4.590 +/- 0.674 (4.769 / 0.898) | 0.031 | 0.596 +/- 0.123 (0.544 / 0.229) | - |
| `no_surrogate` | 149.1 | 0.782 +/- 0.032 (0.791 / 0.045) | 4.645 +/- 0.897 (4.768 / 0.855) | 0.034 | 0.592 +/- 0.128 (0.594 / 0.200) | 0.1041 / 0.9097 / 1.0000 |
| `no_perturbation` | 146.7 | 0.825 +/- 0.081 (0.795 / 0.028) | 4.905 +/- 1.574 (4.565 / 1.700) | 0.033 | 0.576 +/- 0.108 (0.577 / 0.202) | 0.6776 / 1.0000 / 0.4727 |
| `no_mcts` | 148.4 | 0.831 +/- 0.051 (0.808 / 0.089) | 4.945 +/- 0.950 (5.050 / 1.200) | 0.034 | 0.658 +/- 0.089 (0.676 / 0.087) | 0.5708 / 0.4727 / 0.5205 |
| `random_search` | 147.5 | 0.738 +/- 0.034 (0.732 / 0.052) | 3.727 +/- 0.304 (3.717 / 0.267) | 0.028 | 0.513 +/- 0.125 (0.481 / 0.084) | 0.0010 / 0.0036 / 0.1620 |

## Hand-Designed Reference Baselines (Tier-0 Validated)

| Reference Design | Tier 0 Valid | Composite Score | Low Speed Dist (m) | Mid Speed Dist (m) | Stage 4 Robustness |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ref_classic_dart` | YES | 0.2507 | 5.08 | 8.73 | 0.2288 |
| `ref_balanced_glider` | YES | 0.6174 | 8.80 | 14.73 | 0.3654 |
| `ref_wide_glider` | YES | 0.5993 | 8.73 | 14.83 | 0.3014 |
