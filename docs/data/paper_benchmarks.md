# Milcy-algorithm Multi-Seed Ablation & Baseline Benchmark

- **Git Commit:** `1f3e3f182a69` | **Seeds:** `[42, 43, 44, 45, 46, 47, 48, 49, 50, 51]` | **Iterations:** `60` | **Duration:** `6.0s`
- **Archive AR Range:** `[0.62, 1.25]` (aligned to portrait-A4 reachable AR `[0.632, 1.210]`)

## Reference Hand-Designed Baselines

| Reference Design | Composite Score | Low-Speed Dist (m) | Mid-Speed Dist (m) | Stage-4 Robustness | Valid |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ref_classic_dart` | 0.0306 | 5.22 | 9.05 | 0.4003 | 1 |
| `ref_balanced_glider` | 0.5189 | 9.02 | 13.85 | 0.4352 | 1 |
| `ref_wide_glider` | 0.1881 | 10.47 | 12.56 | 0.1988 | 1 |

## Multi-Seed Ablation & Baseline Comparison

| Variant | Best Score (mean +/- std) | QD Score (mean +/- std) | Stage-4 (mean) | Coverage | Phys Evals | Wall (s) | p_Holm (Best) | p_Holm_global (Best) | Cliff's d (Best) | A12 (Best) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `full_milcy` | 0.878 +/- 0.115 | 5.949 +/- 1.271 | 0.482 | 0.046 | 74.1 | 1.64 | - | - | - | - |
| `no_surrogate` | 0.777 +/- 0.157 | 4.605 +/- 1.770 | 0.420 | 0.039 | 72.5 | 1.64 | 0.4849 | 1.0000 | +0.420 | 0.710 |
| `no_mcts` | 0.838 +/- 0.092 | 5.551 +/- 1.367 | 0.391 | 0.044 | 74.9 | 1.56 | 1.0000 | 1.0000 | +0.240 | 0.620 |
| `no_trim` | 0.850 +/- 0.118 | 5.921 +/- 1.273 | 0.500 | 0.046 | 61.1 | 1.63 | 1.0000 | 1.0000 | +0.210 | 0.605 |
| `no_perturbation` | 0.873 +/- 0.156 | 5.764 +/- 1.522 | 0.449 | 0.062 | 60.0 | 1.50 | 1.0000 | 1.0000 | +0.020 | 0.510 |
| `random_search` | 0.765 +/- 0.086 | 5.257 +/- 1.051 | 0.490 | 0.053 | 74.1 | 1.69 | 0.1560 | 0.4681 | +0.580 | 0.790 |
