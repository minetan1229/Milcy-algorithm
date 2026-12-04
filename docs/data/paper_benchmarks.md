# Milcy-algorithm Multi-Seed Ablation & Baseline Benchmark

Seeds: [42, 43, 44, 45, 46] | Iterations: 24 | Duration: 4.0s

| Variant | Best Score (mean +/- std) | QD Score (mean +/- std) | Coverage (mean) | p-val vs full (Best) |
| :--- | :---: | :---: | :---: | :---: |
| `full_milcy` | 1.374 +/- 0.044 | 6.355 +/- 0.857 | 0.030 | - |
| `no_surrogate` | 1.374 +/- 0.044 | 6.789 +/- 1.513 | 0.034 | 1.0000 |
| `no_perturbation` | 1.374 +/- 0.044 | 6.355 +/- 0.857 | 0.030 | 1.0000 |
| `random_search` | 1.226 +/- 0.270 | 5.031 +/- 1.527 | 0.030 | 0.6664 |
