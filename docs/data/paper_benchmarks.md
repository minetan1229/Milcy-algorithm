# Milcy-algorithm Multi-Seed Ablation & Baseline Benchmark

- **Git Commit:** `9e574e5daf7b` | **Seeds:** `[42, 43, 44, 45, 46, 47, 48, 49, 50, 51]` | **Iterations:** `60` | **Duration:** `6.0s`
- **Archive AR Range:** `[0.62, 1.25]` (aligned to portrait-A4 reachable AR `[0.632, 1.210]`)

## Reference Hand-Designed Baselines

| Reference Design | Composite Score | Low-Speed Dist (m) | Mid-Speed Dist (m) | Stage-4 Robustness | Valid |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ref_classic_dart` | 0.0385 | 5.61 | 10.77 | 0.3978 | 1 |
| `ref_balanced_glider` | 0.5901 | 8.38 | 14.17 | 0.7634 | 1 |
| `ref_wide_glider` | 0.2117 | 10.92 | 13.59 | 0.2016 | 1 |

## Multi-Seed Ablation & Baseline Comparison

| Variant | Best Score (mean +/- std) | QD Score (mean +/- std) | Stage-4 (mean) | Coverage | Phys Evals | Wall (s) | p_Holm (Best) | p_Holm_global (Best) | Cliff's d (Best) | A12 (Best) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `full_milcy` | 0.818 +/- 0.105 | 5.155 +/- 1.339 | 0.702 | 0.048 | 73.3 | 1.68 | - | - | - | - |
| `no_surrogate` | 0.749 +/- 0.106 | 4.445 +/- 0.980 | 0.701 | 0.048 | 72.9 | 1.68 | 0.6938 | 1.0000 | +0.370 | 0.685 |
| `no_mcts` | 0.808 +/- 0.122 | 5.031 +/- 1.422 | 0.654 | 0.050 | 74.4 | 1.61 | 1.0000 | 1.0000 | +0.060 | 0.530 |
| `no_trim` | 0.773 +/- 0.106 | 5.110 +/- 1.337 | 0.713 | 0.048 | 60.8 | 1.70 | 1.0000 | 1.0000 | +0.260 | 0.630 |
| `no_perturbation` | 0.765 +/- 0.138 | 5.128 +/- 1.562 | 0.690 | 0.059 | 60.7 | 1.54 | 1.0000 | 1.0000 | +0.200 | 0.600 |
| `random_search` | 0.721 +/- 0.093 | 4.644 +/- 0.825 | 0.645 | 0.056 | 73.3 | 1.72 | 0.3201 | 0.9603 | +0.500 | 0.750 |
