# Milcy-algorithm Multi-Seed Ablation & Baseline Benchmark

- **Git Commit:** `ae1af3335995` | **Seeds:** `[42, 43, 44, 45, 46, 47, 48, 49, 50, 51]` | **Iterations:** `60` | **Duration:** `4.0s`
- **Archive AR Range:** `[0.62, 1.25]` (aligned to portrait-A4 reachable AR `[0.632, 1.210]`)

## Reference Hand-Designed Baselines

| Reference Design | Composite Score | Low-Speed Dist (m) | Mid-Speed Dist (m) | Stage-4 Robustness | Valid |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ref_classic_dart` | 0.4720 | 5.17 | 11.14 | 0.2404 | 1 |
| `ref_balanced_glider` | 0.9439 | 7.23 | 16.04 | 0.8257 | 1 |
| `ref_wide_glider` | 0.4267 | 10.13 | 14.68 | 0.7361 | 1 |

## Multi-Seed Ablation & Baseline Comparison

| Variant | Best Score (mean +/- std) | QD Score (mean +/- std) | Stage-4 (mean) | Coverage | Phys Evals | Wall (s) | p_Holm (Best) | Cliff's d (Best) | A12 (Best) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `full_milcy` | 1.219 +/- 0.115 | 12.828 +/- 2.274 | 0.759 | 0.081 | 61.1 | 6.97 | - | - | - |
| `no_surrogate` | 1.181 +/- 0.069 | 11.792 +/- 2.002 | 0.783 | 0.075 | 60.5 | 9.48 | 1.0000 | +0.140 | 0.570 |
| `no_perturbation` | 1.218 +/- 0.112 | 13.356 +/- 2.121 | 0.758 | 0.081 | 60.7 | 3.45 | 1.0000 | +0.050 | 0.525 |
| `random_search` | 1.270 +/- 0.112 | 16.360 +/- 1.512 | 0.658 | 0.162 | 61.1 | 5.77 | 1.0000 | -0.240 | 0.380 |
