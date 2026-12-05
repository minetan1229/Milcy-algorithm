# Milcy-algorithm Multi-Seed Ablation & Baseline Benchmark

Seeds: [42, 43, 44, 45, 46, 47, 48, 49, 50, 51] | Iterations: 80 | Bootstrap: 4 | Duration: 6.0s
Provenance: git=`99d82aa3c7c3` | Python 3.11.2 | NumPy 2.1.3 | SciPy 1.15.2 | Wall: 208.24s

## Ablation & Search Baselines

| Variant | Best (mean +/- std) | Best (median / IQR) | QD (mean +/- std) | QD (median / IQR) | Coverage (mean) | p-val Best (Holm) | p-val QD (Holm) | Cliff's d (Best / QD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `full_milcy` | 1.437 +/- 0.026 | 1.439 / 0.021 | 11.489 +/- 1.888 | 10.765 / 2.466 | 0.053 | - | - | - |
| `no_surrogate` | 1.412 +/- 0.086 | 1.422 / 0.073 | 12.763 +/- 1.943 | 12.549 / 3.039 | 0.062 | 0.6776 (1.0000) | 0.0757 (0.2270) | +0.12 / -0.48 |
| `no_perturbation` | 1.437 +/- 0.026 | 1.439 / 0.021 | 11.489 +/- 1.888 | 10.765 / 2.466 | 0.053 | 1.0000 (1.0000) | 1.0000 (1.0000) | +0.00 / +0.00 |
| `random_search` | 1.467 +/- 0.037 | 1.471 / 0.025 | 10.046 +/- 1.459 | 9.493 / 2.396 | 0.054 | 0.0539 (0.1617) | 0.1212 (0.2424) | -0.52 / +0.42 |

## Reference Hand-Designed Baselines

| Reference Design | Composite Score | Low-Speed Dist (m) | Mid-Speed Dist (m) | Valid |
| :--- | :---: | :---: | :---: | :---: |
| `ref_classic_dart` | 0.417 | 4.87 | 9.59 | 1 |
| `ref_balanced_glider` | 0.977 | 5.79 | 13.94 | 1 |
| `ref_wide_glider` | 1.209 | 7.51 | 17.22 | 1 |
