# Milcy-algorithm Multi-Seed Ablation & Baseline Benchmark

- **Git Commit:** `870711cfe3c1` | **Seeds:** `[42, 43, 44, 45, 46, 47, 48, 49, 50, 51]` | **Iterations:** `250` | **Duration:** `6.0s`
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
| `full_milcy` | 1.443 +/- 0.039 | 41.007 +/- 4.275 | 0.696 | 0.220 | 238.2 | 28.98 | - | - | - |
| `no_surrogate` | 1.381 +/- 0.062 | 41.880 +/- 2.960 | 0.729 | 0.242 | 241.7 | 27.16 | 0.0340 | +0.680 | 0.840 |
| `no_perturbation` | 1.432 +/- 0.036 | 42.196 +/- 2.501 | 0.713 | 0.222 | 239.8 | 17.07 | 0.4961 | +0.190 | 0.595 |
| `random_search` | 1.360 +/- 0.092 | 43.464 +/- 3.165 | 0.673 | 0.355 | 238.2 | 26.22 | 0.0903 | +0.540 | 0.770 |
