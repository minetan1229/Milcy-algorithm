# Paper Verification, Validation, and Scope/Limitations Guide

本ドキュメントは `Milcy-algorithm` の研究成果を学術論文としてまとめる際に明示すべき **物理モデルの仮定・意図的トレードオフ（Limitations & Scope）**、**CFD 数値検証（Verification）手順**、**多シード比較・アブレーション再現手順**、および **A4 実機 Sim-to-Real 検証プロトコル** を定義します。

## 1. 意図的設計トレードオフと Limitations & Scope

論文本文の Methodology / Limitations 節では、以下の多忠実度設計および既知の幾何・CFD 制約を明示的に記述してください。

1. **多忠実度空力分離（3D VLM + OpenFOAM 4パラメータ校正）**
   - Stage 2 の 3D VLM（`milcy/aero/vlm.py`）は機体軸 `-X` 固定の後流（body-axis trailing wake）と Trefftz 面誘導抗力を用いて高速評価し、低アスペクト比・低レイノルズ数（$Re \approx 10^4\text{--}10^5$）の粘性・前縁剥離渦効果は `milcy/aero/aero_model.py`（SSOT）と `config/cfd_calibration.json` により補正します。
   - 動安定微係数（$C_{m_q}, C_{l_p}, C_{n_r}, C_{m_{\dot{\alpha}}}$）はストリップ理論と経験ベースライン（`milcy/aero/vlm.py`, `milcy/cfd/calibration.py`）に基づく近似であり、強制振動 CFD による直接同定ではないことを明記してください。
2. **準静的空力弾性（Representatively Loaded Elastica）**
   - `milcy/aero/benchmark.py` の `compute_aeroelastic_flex` は $10\text{ m/s}$ 射出時の代表荷重に対する非伸縮エラスティカ（Cosserat 追従荷重モデル、`milcy/aero/aeroelastic.py`）を用いて翼端たわみ比・実効上反角増加・投影翼幅短縮（foreshortening）による誘導抗力増加・剛性ペナルティを評価します。
   - 連成流体構造相互作用（FSI）や翼ねじり（空力弾性ウォッシュアウト）、テーパー翼の断面剛性分布は今後の拡張課題（Limitations）として明示してください。
3. **評価ステージ分離とサロゲート利用**
   - Stage 2 は無風水平射出（$6 / 10\text{ m/s}$, 高度 $1.5\text{ m}$）＋モデル摂動ワーストケース（CVaR/Minimax 的ゲート）を用い、Dryden 乱流・射出ジッター・手折り非対称性・重心ズレは Stage 4（`milcy/eval/robustness.py`）で独立検証します。
   - SAIL 型 RBF/GP サロゲート（`milcy/search/surrogate.py`）は候補事前選別のみに使用し、アーカイブ登録は全件物理シミュレーション実測値のみで行います。
4. **剛体折り紙表現におけるエレボン・トリムスリット近似（`ISS-102` 隔離トレードオフ）**
   - 無尾翼紙飛行機の縦トリム（$C_{m_0} > 0$）を実現する後縁指先カールを、`milcy/origami/compiler.py` および `adapter.py` では剛体パネル回転（`allow_elevon_slit=True`）で近似しています。これにより後縁エレボン端（$L_e = 47.52\text{ mm}$）に剛体ポリゴン上の微小スリット（$\delta_e = 2.0^\circ$ で `1.66 mm`）が生じますが、実機ではハサミを用いず指先の弾性反りで折る意図的近似であることを明記してください。
5. **CFD 用 STL の重畳閉角柱エンベロープ（`ISS-105 Part B` 隔離トレードオフ）**
   - `milcy/cfd/stl_export.py` は `snappyHexMesh` の外部流体レイキャスト向けに各折紙面を独立した薄肉閉角柱として押し出し重畳させる意図的設計（`fold_count=4` で 35 独立シェル・166 重畳ペア）であり、単一水密 CSG 多様体ではありません。この非多様体トポロジーが境界層プリズム層生成の制約（Fine 格子でも $y^+_{\max} = 26.82$、$C_m$ の格子依存性 `27.81%`）の一因になり得る点を Limitations として明記し、単一 CSG 多様体化＋$y^+ \le 1$ 細分化を次期 CFD 課題として位置づけてください。
6. **縦向き A4 非切断折り紙文法の到達可能アスペクト比領域（`ISS-404` 隔離トレードオフ）**
   - 縦向き A4 用紙（$W/H = 210/297 = 0.707$）を切断せずキール・ノーズを折る現行パラメトリック文法（`ParametricOrigamiConfig`）の到達可能アスペクト比は **`[0.632, 1.210]`** に幾何学的に上限拘束されます。`AR > 1.25` の高アスペクト比グライダー探索には横向き A4 文法等の v2 文法拡張が必要です。

## 2. CFD 数値検証（Verification）チェックリスト

OpenFOAM 校正（`tools/calibrate_from_openfoam.py`）およびエリート機体スポット監査（`tools/verify_elites_with_cfd.py`）を論文へ掲載する際は、以下を記録・添付してください。

- **SSOT パリティ**: `tools/calibrate_from_openfoam.py` は各機体の `vlm_x_ac_rel`（$\mathrm{d}C_m/\mathrm{d}C_L$）を算出し、`CFDCalibrationPoint` へ渡すことで 6DoF と同一の `cm_vortex` 腕長を使用します。
- **収束ゲート**: `parse_openfoam_force_coeffs` の `converged == 1.0`（末尾 25% 区間の標準偏差 $\sigma_{C_D} < 0.015$, $\sigma_{C_L} < 0.03$）を満たすケースのみ校正に採用します。
- **薄肉 STL と厚み感度**: 既定 STL 厚みは `0.0008 m`（`0.8 mm`）。論文では `0.4 mm / 0.8 mm / 2.0 mm` 等の厚み感度解析を付録へ記載してください。
- **格子収束性（GCI）と $y^+$ の正直開示**: `kOmegaSSTLM`（Langtry-Menter $\gamma\text{-}\tilde{Re}_{\theta t}$）遷移モデルの理想要件は壁面 $y^+ \lesssim 1$ です。従来の $\alpha=6^\circ$ 格子研究に加え、新しい $\alpha=12^\circ$ Phase B の 3 格子結果、GCI の前提、`simpleFoam` / `pimpleFoam` 比較、および `checkMesh` の失敗を併記してください。力係数の履歴収束をメッシュ品質や物理モデルの妥当性と同一視しないでください。
- **パラメータ識別性**: `fit_parsimonious_cfd_calibration` が返す `active_bound_count == 0` であること、および全機体グループ交差検証（`cv_cl_rmse`, `cv_cd_rmse`, `cv_cm_rmse`, `cv_ld_spearman_rho`）と未見機体ホールドアウト全 5 指標を報告してください。

## 3. 多シード比較・アブレーション実験の再現

```bash
python tools/run_paper_benchmarks.py \\
  --seeds 42,43,44,45,46,47,48,49,50,51 \\
  --iterations 60 \\
  --duration-s 6.0 \\
  --output-dir docs/data
```

`full_milcy` / `no_surrogate` / `no_perturbation` / `random_search` および定番手設計ベースライン 3 機体の平均・標準偏差・中央値・IQR・Mann-Whitney U 検定結果が `docs/data/paper_benchmarks.json` および `docs/data/paper_benchmarks.md` へ出力されます。

## 4. A4 実機 Sim-to-Real 検証プロトコル

`tools/generate_printable_a4.py` により出力した A4 展開図（同一紙種・例: 100 gsm 上質紙、繊維目方向 `grain_angle_deg` を統一）を用い、以下の手順で実機検証を実施してください。

1. **比較機体（最低 5 機体）**: Milcy 発見エリート上位 3 機体 + 定番手設計ベースライン 2 機体（クラシックダーツ、標準グライダー）。
2. **投射条件**: 屋内無風環境（体育館等）、投射高さ $1.5\text{ m}$、水平投射（簡易ゴムカタパルトまたは一定初速ランチャー推奨）、各機体 $N \ge 10$ 回投射。
3. **計測項目**: 滞空時間 $t_{\text{flight}}$ [s]、水平飛行距離 $D$ [m]、有効滑空比 $D / h_0$、墜落・ロール発散の有無。
4. **評価指標**: シミュレーション順位（`composite_score`, `distance_m`）と実測中央値の Spearman 順位相関係数 $\rho$、およびエリート機 vs 定番機の Mann-Whitney U 検定。

## 5. 取得済み OpenFOAM V&V・再校正・多シード実測データ (`docs/data/`)

以下の実測データをリポジトリに固定済みです。

### 5.1 既存 $\alpha=6^\circ$ 格子収束性（GCI）・壁面 $y^+$ (`docs/data/cfd_vv_report.json`)

以下は従来の $\alpha=6^\circ$ 検証結果です。追加の $\alpha=12^\circ$ Phase B 結果は後段に別記します。代表機体 `cal_balanced_ballast12`（$U = 8.0\text{ m/s}, t = 0.8\text{ mm}$, `kOmegaSSTLM`）:

| 格子 | セル数 | 壁面平均 $y^+$ | 壁面最大 $y^+$ | $C_L$ | $C_D$ | $C_m$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Coarse `(32×22×22, L4-5)` | 91,934 | 13.18 | 36.49 | 0.14292 | 0.02828 | -0.00735 |
| Medium `(48×32×32, L5-6)` | 321,619 | 4.84 | 28.78 | 0.13685 | 0.03123 | -0.00476 |
| Fine `(56×38×38, L5-6, 14層)` | 490,209 | 3.84 | 26.82 | 0.13450 | 0.03102 | -0.00373 |
| y+ Refined `(L6-7, 14層, ISS-506)` | 1,120,378 | 4.48 | 21.08 | 0.14243 | 0.03083 | -0.00751 |

- **Medium vs Fine の全 3 係数相対差および形式次数仮定 GCI（$p = 2.0, F_s = 1.25$）**:
  - $C_D$: 相対差 **0.65%**（$\text{GCI}_{\text{fine}}$ = `2.52%`、ただし振動収束 $R = (f_2 - f_1)/(f_3 - f_2) = -0.0688 < 0$）
  - $C_L$: 相対差 **1.74%**（$\text{GCI}_{\text{fine}}$ = `6.72%`）
  - $C_m$: 相対差 **27.81%**（$\text{GCI}_{\text{fine}}$ = `107.15%`、**未収束水準**）
- **従来研究の制約**: 細・中格子比 $r_{21} = 1.1508$ は ASME V&V 20 推奨下限（$r \ge 1.3$）を下回っています。記載した `gci_fine_pct` は観測収束次数 $p_{\text{obs}}$ ではなく仮定形式次数 $p = 2.0$・安全率 $F_s = 1.25$ による便宜的近似であり、$C_D$ は振動収束（$R = -0.0688 < 0$）、$C_L$/$C_m$ は $r_{21} = 1.1508$ の小ささから Celik (2008) 方程式に正の $p_{\text{obs}}$ 解を持ちません。
- Fine 格子でも **`yplus_avg = 3.84`, `yplus_max = 26.82`** であり、理想要件 $y^+ \lesssim 1$ を満たしていません。低 $Re_c \sim 1.3 \times 10^5$ の層流剥離泡・遷移領域における $y^+$ 未達（および重畳 STL トポロジーによるプリズム層制約）が $C_m$ の大きな格子依存性の一因となるため、境界層プリズム細分化が必要です。
- **壁面 $y^+$ 細分化感度確認（`grid_yplus_refined`, `ISS-506`）**: 表面細分化 `(6 7)`・`featureAngle 120`・`minThickness 5e-6`・14 層（`1,120,378` セル、層被覆率 `65.6%` / 平均 `5.88` 層）により、`yplus_max` は `26.82 → 21.08`（`-21.4%`）、`yplus_min` は `0.00874` まで低減したが、重畳マルチシェル STL 上で約 34% の面が層崩壊するため `yplus_avg = 4.485` に留まりました。

**ISS-M03 Phase B: $\alpha=12^\circ$ 格子検証・非定常比較** (`docs/data/cfd_vv_phase_b_report.json`)

代表機体 `cal_balanced_ballast12`（$U=8\text{ m/s}$、`kOmegaSSTLM`、OpenFOAM-v2512）の 3 格子結果:

| 格子 | 解像度 | セル数 | $y^+_{avg}/y^+_{max}$ | $C_L$ | $C_D$ | $C_{m,pitch}$ | `checkMesh` |
| :--- | :---: | ---: | :---: | ---: | ---: | ---: | :---: |
| Coarse | `32×22×22` | 52,801 | 22.29 / 49.62 | 0.35897 | 0.08900 | -0.03565 | 2 checks failed |
| Medium | `48×32×32` | 324,570 | 5.03 / 30.05 | 0.35128 | 0.08692 | -0.03131 | 2 checks failed |
| Fine | `66×44×44` | 1,699,780 | 5.08 / 18.48 | 0.35403 | 0.08704 | -0.03324 | 3 checks failed |

- 格子比は $r_{21}=1.7366$, $r_{32}=1.8318$（いずれも 1.3 以上）。ただし $C_L$, $C_D$, $C_{m,pitch}$ はすべて振動的（$p_{obs}$ は算出不能）であり、報告 GCI は仮定 $p=2$, 安全率 $F_s=3$ に基づく推定値（Fine: $C_L$ 1.153%, $C_D$ 0.2116%, $C_{m,pitch}$ 8.6417%）です。漸近収束が実証された結果とは扱わず、特にモーメントの格子依存性に注意してください。
- $\alpha=12^\circ$ の Medium 格子 steady `simpleFoam` は $(C_L,C_D,C_{m,pitch})=(0.351284,0.086920,-0.031314)$、同じ格子の非定常 `pimpleFoam` は $(0.352472,0.087122,-0.031703)$（差 $\Delta=(+0.001188,+0.000202,-0.000388)$）。PIMPLE は要求 0.5 s に対し 0.500063 s まで（最大 $Co=5$、1,611 サンプル、8 MPI ranks）で、短時間比較としては近いものの、長時間・統計的な非定常検証を示すものではありません。
- **Phase B メッシュ品質の制約**: coarse/medium/fine の `checkMesh` はすべて失敗（それぞれ 2/2/3 件）。Fine は最大 skewness `4.2781` に加え、小 determinant と concave cells を報告します。steady/PIMPLE が共有する Medium 格子も `mesh_ok=false`（2 件失敗）です。係数履歴の収束判定はメッシュ品質の合格を意味せず、Fine でも $y^+_{avg}=5.08$, $y^+_{max}=18.48$ と $y^+\le1$ の理想要件を満たしていません。

### 5.2 STL 厚み感度解析 (`docs/data/cfd_vv_report.json`)
- `0.4 mm`: $C_D = 0.02952, C_L = 0.13953, C_m = -0.00401$
- `0.8 mm`（採用値）: $C_D = 0.03123, C_L = 0.13685, C_m = -0.00476$（`0.4 mm` との差 $\Delta C_D = +0.0017$）
- `2.0 mm`（旧設定）: $C_D = 0.04275, C_L = 0.14913, C_m = -0.01035$（鈍頭バイアスにより $C_D$ が +37% 過大評価）

### 5.3 5 機体 15 ケース OpenFOAM 再校正（低 AR 未カバー域あり: `docs/data/openfoam_calibration_report.json`, `config/cfd_calibration.json`）
- 全 15 ケースが収束（`skipped_unconverged_count = 0`）。ただし実測 AR は `[0.940, 1.181]` にとどまり、縦向き A4 の到達可能域 `[0.632, 1.210]` のうち低 AR 帯 `[0.63, 0.99]` は未カバーです。`cal_glider_high_ar` は上反角 55° のウィングレットで水平投影翼幅が短く、実測 AR は約 `0.995`（旧 ID は維持）です。
- 校正前 → 校正後（15 ケース）: $C_L$ RMSE `0.01436 → 0.00872`、$C_D$ RMSE `0.01755 → 0.00400`、$C_m$ RMSE `0.003252 → 0.003227`、$L/D$ Spearman $\rho$ `0.900 → 0.950`、$C_m$ 符号一致率 `0.80 → 0.80`。交差検証は $C_L/C_D/C_m$ RMSE `0.00879/0.00433/0.00349`、$L/D$ $\rho=0.9393$。
- 未見機体ホールドアウト（`cal_dart_narrow_no_winglet`, 3 点）: $C_L/C_D/C_m$ RMSE `0.0173/0.0046/0.0023`（未丸め `0.01732/0.00459/0.00229`）、$C_m$ 符号一致率 `100.0%`、$L/D$ $\rho=0.500$。同定値は `polhamus_kv=1.1455`, `cd0_form_offset=0.01179`, `oswald_efficiency_cap=0.5971`, `x_ac_shift_c=+0.00075`; `active_bound_count=0`。
- **残存する CFD・実験上の Limitations**: 低 AR 未カバー域の追加校正、Phase B で失敗した `checkMesh` 品質項目の解消、$y^+\le1$ を目指す境界層メッシュ改善、0.5 s を超える非定常検証、および A4 実機 Sim-to-Real 飛行検証が残っています。Phase B の GCI は格子比要件を満たす一方で振動的・仮定次数ベースであり、漸近収束の実証ではありません。

### 5.4 多シード基準ベンチマーク（10 シード × 60 反復: `docs/data/paper_benchmarks.json`, `docs/data/paper_benchmarks.md`）
- シード `42..51`、60 反復、実物理評価予算は約 61 回/シード、アーカイブ AR は `[0.62, 1.25]`。参照手設計機の Composite Score は `ref_classic_dart=0.4685`, `ref_balanced_glider=0.9481`, `ref_wide_glider=0.4368`（すべて `valid=1`）。
- **主要結果（平均 ± 標準偏差）**:

| Variant | Best Score | QD Score | Stage-4 robustness | Coverage | Phys. evals | Wall (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `full_milcy` | 1.226 ± 0.108 | 11.314 ± 1.966 | 0.760 ± 0.022 | 0.074 | 60.7 | 12.07 |
| `no_surrogate` | 1.161 ± 0.075 | 10.677 ± 2.304 | 0.720 ± 0.139 | 0.071 | 60.9 | 12.30 |
| `no_perturbation` | 1.237 ± 0.104 | 11.269 ± 1.744 | 0.757 ± 0.031 | 0.071 | 60.3 | 6.60 |
| `random_search` | 1.259 ± 0.112 | 16.136 ± 1.329 | 0.664 ± 0.133 | 0.161 | 60.7 | 11.17 |

- **統計的解釈と Limitations**: Holm 補正後、`full_milcy` は `random_search` より Stage-4 robustness が高く（平均 `0.760` vs `0.664`, $p_{\text{Holm}}=0.002306$, Cliff's $\delta=+0.90$, $\hat{A}_{12}=0.95$）、一方 QD Score は `random_search` が高い（`16.136` vs `11.314`, $p_{\text{Holm}}=0.000738$）。Best Score の差は有意でありません（$p_{\text{Holm}}=0.94535$）。`no_surrogate` / `no_perturbation` と `full_milcy` の Best/QD/Stage-4 の差も有意ではありません（各 variant の補正 $p$ はそれぞれ `0.4859/1.0/1.0`、`0.9454/1.0/1.0`）。Random search の Coverage は記述統計上高いものの、Coverage の有意差検定はこのレポートにありません。10 シード・約 61 評価/シードの条件であるため、効果の一般化にはより大きい評価予算・追加シードが必要です。
