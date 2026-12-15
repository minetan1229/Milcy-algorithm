# Issue #146 [5-1] Elite vs. Control OpenFOAM CFD Audit Report

- **Source / Provenance**: Archived from GitHub Issue `#146` comment (`minetan1229`, `2026-12-14T21:54:11Z`, evaluated against `main` HEAD `4e0ecfd`, `tools/verify_elites_with_cfd.py` 20-case OpenFOAM audit).
- **Paired cases**: Elite = 10, Control = 10 (missing = 0)
- **Verdict (`alpha=0.05`)**: `systematic_error_shift_without_ld_inflation`
- **Overall VLM vs CFD**: L/D Spearman $\rho=0.693$ ($p=0.000701$), Kendall $\tau=0.463$, RMSE($C_L$)=0.0378, RMSE($C_D$)=0.0124, RMSE($C_m$)=0.0039

## Signed Error (VLM - CFD): Reward-Hacking Bias Test

| Metric | Elite Mean | Control Mean | Diff (E - C) | MWU p | Welch p | Perm p | Cohen d |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cl` | +0.0035 | +0.0135 | -0.0099 | 0.005795 | 0.5777 | 0.9999 | -0.258 |
| `cd` | -0.0043 | -0.0046 | +0.0003 | 0.162 | 0.9578 | 0.5694 | +0.024 |
| `cm_pitch` | -0.0038 | -0.0026 | -0.0013 | 0.005795 | 0.2229 | 0.2647 | -0.583 |
| `ld` | +0.7240 | +1.2943 | -0.5703 | 0.07566 | 0.2634 | 0.4779 | -0.533 |
| `ld_rel` | +0.1609 | +520797.1670 | -520797.0061 | 0.1212 | 0.3434 | 0.4679 | -0.447 |

## Absolute Error |VLM - CFD|: Accuracy Degradation Test

| Metric | Elite Mean | Control Mean | Diff (E - C) | MWU p | Welch p | Perm p | Cohen d |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cl` | 0.0035 | 0.0203 | -0.0168 | 0.3847 | 0.3336 | 0.4699 | -0.457 |
| `cd` | 0.0043 | 0.0110 | -0.0067 | 0.03121 | 0.156 | 0.0312 | -0.692 |
| `cm_pitch` | 0.0038 | 0.0033 | +0.0005 | 0.01402 | 0.4592 | 0.5516 | +0.344 |
| `ld` | 0.7240 | 1.2943 | -0.5703 | 0.07566 | 0.2634 | 0.4704 | -0.533 |
| `ld_rel` | 0.1609 | 520797.1670 | -520797.0061 | 0.1212 | 0.3434 | 0.4763 | -0.447 |

## Analytical Notes

- **No L/D reward hacking**: Elite signed $L/D$ bias (`+0.7240`) is smaller than Control (`+1.2943`, Diff `-0.5703`, MWU $p=0.07566$, Welch $p=0.2634$, Perm $p=0.4779$, Cohen's $d=-0.533$).
- **Higher drag accuracy on elites**: Absolute $C_D$ error is significantly smaller for Elites (`0.0043`) than Controls (`0.0110`, Diff `-0.0067`, MWU $p=0.03121$, Perm $p=0.0312$, $d=-0.692$).
- **Small $C_m$ shift**: Elite absolute $C_m$ error (`0.0038`) slightly exceeds Control (`0.0033`, Diff `+0.0005`, MWU $p=0.01402$; Welch $p=0.4592$, Perm $p=0.5516$), which triggers the conservative `systematic_error_shift_without_ld_inflation` label. The shift magnitude (`0.0005–0.0013`) is within the order of CFD discretization uncertainty $u_{\text{num}}(C_m) \approx \pm 0.0007$ and below the 21-case calibration RMSE (`0.0045`).
- **`ld_rel` control outlier**: The Control mean `+520797.1670` resulted from a near-zero CFD $L/D$ control case hitting the legacy `1.0e-6` denominator floor in `tools/verify_elites_with_cfd.py` (rank-based MWU $p=0.1212$ is unaffected). A `0.5` denominator floor and median reporting have been added to `tools/verify_elites_with_cfd.py` to prevent future mean/Welch distortion.
