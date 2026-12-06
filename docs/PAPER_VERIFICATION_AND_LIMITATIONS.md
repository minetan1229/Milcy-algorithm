# Paper Verification, Validation, and Scope/Limitations Guide

本ドキュメントは `Milcy-algorithm` の研究成果を学術論文としてまとめる際に明示すべき **物理モデルの仮定・意図的トレードオフ（Limitations & Scope）**、**CFD 数値検証（Verification）手順**、**多シード比較・アブレーション再現手順**、および **A4 実機 Sim-to-Real 検証プロトコル** を定義します。

## 1. 意図的設計トレードオフと Limitations & Scope

論文本文の Methodology / Limitations 節では、以下の多忠実度設計を明示的に記述してください。

1. **多忠実度空力分離（3D VLM + OpenFOAM 4パラメータ校正）**
   - Stage 2 の 3D VLM（`milcy/aero/vlm.py`）は機体軸 `-X` 固定の後流（body-axis trailing wake）と Trefftz 面誘導抗力を用いて高速評価し、低アスペクト比・低レイノルズ数（$Re \approx 10^4\text{--}10^5$）の粘性・前縁剥離渦効果は `milcy/aero/aero_model.py`（SSOT）と `config/cfd_calibration.json` により補正します。
   - 動安定微係数（$C_{m_q}, C_{l_p}, C_{n_r}, C_{m_{\dot{\alpha}}}$）はストリップ理論と経験ベースライン（`milcy/aero/vlm.py`, `milcy/cfd/calibration.py`）に基づく近似であり、強制振動 CFD による直接同定ではないことを明記してください。
2. **準静的空力弾性（Representatively Loaded Elastica）**
   - `milcy/aero/benchmark.py` の `compute_aeroelastic_flex` は $10\text{ m/s}$ 射出時の代表荷重に対する非伸縮エラスティカ（Cosserat 追従荷重モデル、`milcy/aero/aeroelastic.py`）を用いて翼端たわみ比・実効上反角増加・投影翼幅短縮（foreshortening）による誘導抗力増加・剛性ペナルティを評価します。
   - 連成流体構造相互作用（FSI）や翼ねじり（空力弾性ウォッシュアウト）、テーパー翼の断面剛性分布は今後の拡張課題（Limitations）として明示してください。
3. **評価ステージ分離とサロゲート利用**
   - Stage 2 は無風水平射出（$6 / 10\text{ m/s}$, 高度 $1.5\text{ m}$）＋モデル摂動ワーストケース（対称 $\Delta C_{m0}=\pm 0.005$・重み $w=0.25$ のパレート最適 CVaR/Minimax ゲート、`TO-004`）を用い、Dryden 乱流・射出ジッター・手折り非対称性・重心ズレは Stage 4（`milcy/eval/robustness.py`）で独立検証します。
   - SAIL 型 RBF/GP サロゲート（`milcy/search/surrogate.py`）は候補事前選別のみに使用し、アーカイブ登録は全件物理シミュレーション実測値のみで行います。

## 2. CFD 数値検証（Verification）チェックリスト

OpenFOAM 校正（`tools/calibrate_from_openfoam.py`）およびエリート機体スポット監査（`tools/verify_elites_with_cfd.py`）を論文へ掲載する際は、以下を記録・添付してください。

- **SSOT パリティ**: `tools/calibrate_from_openfoam.py` は各機体の `vlm_x_ac_rel`（$\mathrm{d}C_m/\mathrm{d}C_L$）を算出し、`CFDCalibrationPoint` へ渡すことで 6DoF と同一の `cm_vortex` 腕長を使用します。
- **収束ゲート**: `parse_openfoam_force_coeffs` の `converged == 1.0`（末尾 25% 区間の標準偏差 $\sigma_{C_D} < 0.015$, $\sigma_{C_L} < 0.03$）を満たすケースのみ校正に採用します。
- **薄肉 STL と厚み感度**: 既定 STL 厚みは `0.0008 m`（`0.8 mm`）。論文では `0.4 mm / 0.8 mm / 2.0 mm` 等の厚み感度解析を付録へ記載してください。
- **格子収束性（GCI）と $y^+$**: `kOmegaSSTLM` 遷移モデル使用時は `checkMesh` 品質・壁面 $y^+ \lesssim 1$・粗/中/密 3 格子の GCI、および高迎え角（$\alpha \ge 12^\circ$）での `simpleFoam` vs `pimpleFoam` 比較を提示してください。
- **パラメータ識別性**: `fit_parsimonious_cfd_calibration` が返す `active_bound_count == 0` であること、および全機体グループ交差検証（`cv_cl_rmse`, `cv_cd_rmse`, `cv_cm_rmse`, `cv_ld_spearman_rho`）を報告してください。

## 3. 多シード比較・アブレーション実験の再現

```bash
python tools/run_paper_benchmarks.py \
  --seeds 42,43,44,45,46,47,48,49,50,51 \
  --iterations 60 \
  --output-dir output/paper_benchmarks
```

`full_milcy` / `no_surrogate` / `no_perturbation` / `no_mcts` / `random_search` および定番手設計ベースライン 3 機体の平均・標準偏差・中央値・IQR・Mann-Whitney U 検定結果が `paper_benchmarks.json` および `paper_benchmarks.md` へ出力されます。

## 4. A4 実機 Sim-to-Real 検証プロトコル

`tools/prepare_field_test_kit.py --prepare`（内部で `tools/generate_printable_a4.py` を呼び出し）により出力した 1:1 原寸 A4 展開図（純粋 A4 標準コピー用紙 `80 g/m²`・繊維目縦目 `grain_angle_deg = 0°`・完全無バラスト `0.0 g`・無切断 4-Valent ガセット折り線 `gap = 0.000 mm`）を用い、以下の手順で実機検証を実施し、計測 CSV を `tools/prepare_field_test_kit.py --analyze` で集計してください。

1. **比較機体（最低 5 機体）**: Milcy 発見エリート上位 3 機体 + 定番手設計ベースライン 2 機体（クラシックダーツ、標準グライダー）。
2. **投射条件**: 屋内無風環境（体育館等）、投射高さ $1.5\text{ m}$、水平投射（簡易ゴムカタパルトまたは一定初速ランチャー推奨）、各機体 $N \ge 10$ 回投射。
3. **計測項目**: 滞空時間 $t_{\text{flight}}$ [s]、水平飛行距離 $D$ [m]、有効滑空比 $D / h_0$、墜落・ロール発散の有無。
4. **評価指標**: シミュレーション順位（`composite_score`, `distance_m`）と実測中央値の Spearman 順位相関係数 $\rho$、およびエリート機 vs 定番機の Mann-Whitney U 検定。

## 5. 取得済み OpenFOAM V&V・再校正・多シード実測データ (`docs/data/`)

以下の実測データをリポジトリに固定済みです。

### 5.1 格子収束性（GCI）・壁面 $y^+$ (`docs/data/cfd_vv_report.json`)
代表機体 `cal_balanced_ballast12`（$U = 8.0\text{ m/s}, \alpha = 6^\circ, t = 0.8\text{ mm}$, `kOmegaSSTLM`）:

| 格子 | セル数 | 壁面平均 $y^+$ | 壁面最大 $y^+$ | $C_L$ | $C_D$ | $C_m$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Coarse `(32×22×22, L4-5, 8層)` | 91,934 | 13.18 | 36.49 | 0.14292 | 0.02828 | -0.00735 |
| Medium `(48×32×32, L5-6, 12層)` | 321,619 | 4.84 | 28.78 | 0.13685 | 0.03123 | -0.00476 |
| Fine `(56×38×38, L5-6, 14層)` | 490,209 | 3.84 | 26.82 | 0.13450 | 0.03102 | -0.00373 |

- Medium vs Fine の相対差および GCI:
  - $C_D$: 相対差 **0.65%**（$\text{GCI}_{\text{fine}} = 2.52\%$）
  - $C_L$: 相対差 **1.74%**（$\text{GCI}_{\text{fine}} = 6.72\%$）
  - $C_m$: 相対差 **27.81%**（$\text{GCI}_{\text{fine}} = 107.15\%$）。絶対差としては $|\Delta C_m| = 0.00103$（等価空力中心ズレ $|\Delta x_{\text{ac}}/c| \approx |\Delta C_m / C_L| \approx 0.77\%$）でありゼロ近傍分母により相対 GCI が増幅しているが、ピッチングモーメントの格子収束は未達である。
- **検証上の制約・未達事項（§2 チェックリストとの照合）**:
  - 格子細分化比は $r_{21} = 1.1508$ であり ASME V&V 20 推奨下限（$r \ge 1.3$）未満、かつ `surf_levels`（`L4-5` → `L5-6`）・境界層数（`8 → 12 → 14` 層）の変化が非相似であるため、GCI 推定には保守的制約がある。
  - Fine 格子でも壁面平均 $y^+ = 3.84$・壁面最大 $y^+ = 26.82$ であり、`kOmegaSSTLM` 遷移モデルの厳密要件（壁面 $y^+ \lesssim 1$）を満たしていない。
  - `checkMesh` の詳細品質指標ログ、および高迎え角（$\alpha \ge 12^\circ$）における非定常 `pimpleFoam` と定常 `simpleFoam`（$\alpha = 12^\circ$: $C_L = 0.3454, C_D = 0.0857, C_m = -0.0292$）の比較は未取得（残存 V&V 課題）。

### 5.2 STL 厚み感度解析 (`docs/data/cfd_vv_report.json`)
- `0.4 mm`: $C_D = 0.02952, C_L = 0.13953, C_m = -0.00401$
- `0.8 mm`（採用値）: $C_D = 0.03123, C_L = 0.13685, C_m = -0.00476$（`0.4 mm` との差 $\Delta C_D = +0.00171$）
- `2.0 mm`（旧設定）: $C_D = 0.04275, C_L = 0.14913, C_m = -0.01035$（鈍頭バイアスにより $C_D$ が +36.9% 過大評価）

### 5.3 5 機体 15 ケース OpenFOAM 再校正 (`docs/data/openfoam_calibration_report.json`, `config/cfd_calibration.json`)
- 全 15 ケース完全収束（`skipped_unconverged_count = 0`、ソルバー実行反復 `end_time = 250` ※スクリプト既定 `400` ではない）。3D VLM 自体の低 AR ダウンウォッシュ二重減衰を防ぐため `low_ar_cl_alpha_blend = 0.0`・MAP 正則化 `reg_weight = 0.10` を採用し、全 4 パラメータの境界張り付き（`active_bound_count = 0`）を完全に解消。
- 校正前（Raw VLM）→ 校正後（15 ケース学習・5-fold 機体グループ CV）:
  - $C_L$ RMSE: `0.0109` → **`0.0069`**（5-fold CV: `0.0069`）
  - $C_D$ RMSE: `0.0170` → **`0.0048`**（5-fold CV: `0.0052`）
  - $C_m$ RMSE: `0.0035` → **`0.0025`**（5-fold CV: `0.0028`）
  - $L/D$ Spearman $\rho$: `0.879` → **`0.932`**（5-fold CV: `0.932`）
  - $C_m$ 符号一致率: `86.7%` → **`100.0%`**
- **未見機体ホールドアウト検証（`leave_one_airframe_out_holdout`, $N=3$）の全 5 指標**:
  - `cl_rmse = 0.0118`（Raw VLM `0.0109` より悪化）、`cd_rmse = 0.0045`、`cm_rmse = 0.0032`、`ld_spearman_rho = 0.500`（3 点中順位入れ替わりあり）、`cm_sign_agreement = 100.0%`。
- **アスペクト比外挿ギャップ（Limitations）**: 校正に用いた 5 機体のアスペクト比は `[0.995, 1.181]` に集中しており、MAP-Elites 探索範囲 `[0.75, 1.85]` に対して狭い（校正範囲外の低/高 AR 領域では外挿リスクが存在する）。
- 同定パラメータ: `polhamus_kv = 1.135`、`cd0_form_offset = 0.0111`、`oswald_efficiency_cap = 0.597`、`x_ac_shift_c = +0.0140`。

### 5.4 多シード基準ベンチマーク (`docs/data/paper_benchmarks.json`, `docs/data/paper_benchmarks.md`)
- 純粋 A4 80g/m²・無バラスト・厳格無切断 4-Valent ガセット物理上で実行した 5 シード（42–46）・24 反復・`duration_s = 6.0` の基準比較結果を `docs/data/paper_benchmarks.md` に保存済み（論文掲載用の大規模統計比較は 10 シード・60 反復以上で再実行可能）。
### 5.5 純粋 A4 80g/m²・無バラスト・厳格無切断 4-Valent 機体の Live OpenFOAM v1912 スポット検証 (`docs/data/cfd_80gsm_uncut_verification.json`)
`ISS-801`（4-Valent 剛体ガセット無切断、`allow_elevon_slit = False`）および `ISS-802`（純粋 A4 80g/m²・`nose_ballast_g = 0.0`）適用後の新参照 2 機体（`ref_classic_dart`, `ref_balanced_glider`）について、OpenFOAM v1912（`blockMesh` → `snappyHexMesh` → `checkMesh` → `simpleFoam`, `kOmegaSSTLM`, `endTime = 300`, $U = 8.0\text{ m/s}$, $\alpha \in \{4^\circ, 8^\circ\}$）を実機実行し、同一ジオメトリ・条件での校正済み VLM 予測と比較した（全 4 ケース収束）。

| 機体 | $\alpha$ | セル数 | 壁面平均/最大 $y^+$ | CFD $C_L$ | VLM $C_L$ | CFD $C_D$ | VLM $C_D$ | CFD $L/D$ | VLM $L/D$ | CFD $C_m$ | VLM $C_m$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ref_classic_dart` (`AR=1.006`) | $4^\circ$ | 51,104 | 23.6 / 49.7 | 0.1213 | 0.1032 | 0.0166 | 0.0251 | 7.31 | 4.12 | -0.0144 | -0.0061 |
| `ref_classic_dart` (`AR=1.006`) | $8^\circ$ | 51,104 | 24.4 / 49.6 | 0.2497 | 0.2204 | 0.0431 | 0.0433 | 5.80 | 5.09 | -0.0257 | -0.0142 |
| `ref_balanced_glider` (`AR=0.921`) | $4^\circ$ | 51,880 | 23.3 / 48.3 | 0.1090 | 0.0939 | 0.0195 | 0.0262 | 5.59 | 3.59 | -0.0076 | +0.0015 |
| `ref_balanced_glider` (`AR=0.921`) | $8^\circ$ | 51,880 | 24.7 / 49.5 | 0.2310 | 0.2032 | 0.0434 | 0.0431 | 5.33 | 4.72 | -0.0099 | +0.0011 |

- **全体一致指標（4 ケース）**:
  - `rmse_cl = 0.0234`、`rmse_cd = 0.0054`、`rmse_cm_pitch = 0.0101`、`rmse_l_over_d = 1.94`
  - **単調性・静安定勾配の一致**: 両機体とも $4^\circ \to 8^\circ$ で $C_L$ は単調増加（`cl_monotonic_agree = true`）、ピッチングモーメント勾配 $\Delta C_m / \Delta \alpha < 0$（静安定方向）も CFD・VLM ともに 2/2 機体で符号一致（`cm_slope_sign_agree = true`）。また `ref_classic_dart`（$\Delta C_m = -0.0113$）が `ref_balanced_glider`（$\Delta C_m = -0.0023$）より強い静安定性を持つ序列も再現された。
- **解像度・$y^+$ に関する誠実な制約開示（VM-Constrained Mesh Caveat）**:
  - 本スポット検証は VM 計算資源制約（2 コア / 6.6 GiB RAM / 3.9 GiB `/tmp`）下で `block_res = (32, 22, 22)`・`surf_levels = (4, 5)`・`n_layers = 6`（約 5.1 万〜5.2 万セル）の粗〜中解像度メッシュにより実行している。
  - 壁面 $y^+$ は平均 `23.3–24.7`・最大 `48.3–49.7` であり、`kOmegaSSTLM` 遷移モデルの厳密な壁面解像要件（$y^+ \lesssim 1$）を大きく超過している（特に $\alpha = 4^\circ$ での CFD $C_D$ 低下と VLM $C_D$ との乖離には粗格子・高 $y^+$ による摩擦抗力過小評価が寄与し得る）。したがって本データは精密な壁面解像ベンチマークではなく、新 80g/m²・無切断 4-Valent 機体に対する方向性・静安定符号の実機スポット検証として位置付ける（精密な $y^+ \lesssim 1$ / GCI / `pimpleFoam` 検証には `tools/run_openfoam_vv_suite.py` を多コア計算機上で実行すること）。
