# Milcy-algorithm Multi-Seed Ablation & Baseline Benchmark

- **Git Commit:** `f14fe5c0d338` | **Seeds:** `[42, 43, 44, 45, 46, 47, 48, 49, 50, 51]` | **Iterations:** `60` | **Duration:** `6.0s`
- **Archive AR Range:** `[0.62, 1.25]` (aligned to portrait-A4 reachable AR `[0.632, 1.210]`)

## Reference Hand-Designed Baselines

| Reference Design | Composite Score | Low-Speed Dist (m) | Mid-Speed Dist (m) | Stage-4 Robustness | Valid |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ref_classic_dart` | 0.4685 | 5.15 | 11.02 | 0.2398 | 1 |
| `ref_balanced_glider` | 0.9481 | 7.20 | 15.70 | 0.7643 | 1 |
| `ref_wide_glider` | 0.4368 | 9.97 | 14.41 | 0.7350 | 1 |

## Multi-Seed Ablation & Baseline Comparison

| Variant | Best Score (mean +/- std) | QD Score (mean +/- std) | Stage-4 (mean) | Coverage | Phys Evals | Wall (s) | p_Holm (Best) | Cliff's d (Best) | A12 (Best) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `full_milcy` | 1.226 +/- 0.108 | 11.314 +/- 1.966 | 0.760 | 0.074 | 60.7 | 12.07 | - | - | - |
| `no_surrogate` | 1.161 +/- 0.075 | 10.677 +/- 2.304 | 0.720 | 0.071 | 60.9 | 12.30 | 0.4859 | +0.380 | 0.690 |
| `no_perturbation` | 1.237 +/- 0.104 | 11.269 +/- 1.744 | 0.757 | 0.071 | 60.3 | 6.60 | 0.9454 | -0.090 | 0.455 |
| `random_search` | 1.259 +/- 0.112 | 16.136 +/- 1.329 | 0.664 | 0.161 | 60.7 | 11.17 | 0.9454 | -0.200 | 0.400 |
