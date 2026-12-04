# Milcy-algorithm Multi-Seed Ablation & Baseline Benchmark

- **Git Commit:** `d1e6835a915f` | **Seeds:** `[42, 43, 44, 45, 46]` | **Iterations:** `24` | **Duration:** `4.0s`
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
| `full_milcy` | 1.165 +/- 0.101 | 7.169 +/- 1.172 | 0.772 | 0.051 | 25.8 | 2.62 | - | - | - |
| `no_surrogate` | 1.158 +/- 0.140 | 6.611 +/- 1.156 | 0.760 | 0.050 | 26.0 | 2.73 | 1.0000 | -0.040 | 0.480 |
| `no_perturbation` | 1.167 +/- 0.098 | 7.237 +/- 1.475 | 0.773 | 0.051 | 26.0 | 1.55 | 1.0000 | -0.040 | 0.480 |
| `random_search` | 1.086 +/- 0.166 | 7.536 +/- 2.075 | 0.604 | 0.081 | 25.8 | 2.30 | 1.0000 | +0.280 | 0.640 |
