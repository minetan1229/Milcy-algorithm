# Milcy-algorithm Multi-Seed Ablation & Baseline Benchmark

Seeds: [42, 43, 44, 45, 46, 47, 48, 49, 50, 51] | Iterations: 60 | Duration: 4.0s

| Variant | Best Score (mean +/- std) | QD Score (mean +/- std) | Coverage (mean) | p-val vs full (Best) |
| :--- | :---: | :---: | :---: | :---: |
| `full_milcy` | 1.215 +/- 0.077 | 8.990 +/- 1.046 | 0.054 | - |
| `no_surrogate` | 1.251 +/- 0.100 | 8.715 +/- 1.009 | 0.055 | 0.3847 |
| `no_perturbation` | 1.215 +/- 0.077 | 8.990 +/- 1.046 | 0.054 | 1.0000 |
| `random_search` | 1.050 +/- 0.099 | 5.803 +/- 1.056 | 0.045 | 0.0022 |
