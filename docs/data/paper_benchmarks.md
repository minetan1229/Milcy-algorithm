# Milcy-algorithm Multi-Seed Ablation & Baseline Benchmark

- **Git Commit:** `6c4c3c6247f7` | **Seeds:** `[42, 43, 44, 45, 46, 47, 48, 49, 50, 51]` | **Iterations:** `250` | **Duration:** `6.0s`
- **Archive AR Range:** `[0.62, 1.25]` (aligned to portrait-A4 reachable AR `[0.632, 1.210]`)

## Reference Hand-Designed Baselines

| Reference Design | Composite Score | Low-Speed Dist (m) | Mid-Speed Dist (m) | Stage-4 Robustness | Valid |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ref_classic_dart` | 0.4405 | 5.03 | 10.53 | 0.1794 | 1 |
| `ref_balanced_glider` | 0.9963 | 6.96 | 15.52 | 0.7611 | 1 |
| `ref_wide_glider` | 0.4517 | 9.71 | 14.40 | 0.7316 | 1 |

## Multi-Seed Ablation & Baseline Comparison

| Variant | Best Score (mean +/- std) | QD Score (mean +/- std) | Stage-4 (mean) | Coverage | Phys Evals | Wall (s) | p_Holm (Best) | Cliff's d (Best) | A12 (Best) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `full_milcy` | 1.380 +/- 0.071 | 25.261 +/- 3.852 | 0.673 | 0.128 | 242.9 | 22.46 | - | - | - |
| `no_surrogate` | 1.379 +/- 0.093 | 26.056 +/- 2.656 | 0.667 | 0.140 | 240.6 | 22.77 | 1.0000 | +0.000 | 0.500 |
| `no_perturbation` | 1.376 +/- 0.084 | 25.881 +/- 3.780 | 0.705 | 0.131 | 241.9 | 12.36 | 1.0000 | +0.000 | 0.500 |
| `random_search` | 1.360 +/- 0.092 | 43.645 +/- 3.256 | 0.673 | 0.357 | 242.9 | 21.23 | 1.0000 | +0.220 | 0.610 |
