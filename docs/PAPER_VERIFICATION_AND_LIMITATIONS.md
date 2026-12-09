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
  --iterations 150 \
  --output-dir docs/data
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

### 5.1 格子収束性（ASME GCI）・壁面 $y^+$・非定常 `pimpleFoam` 比較 (`docs/data/cfd_vv_report.json`)
代表機体 `cal_balanced_ballast12`（純粋 A4 80g/m²・無バラスト・厳格無切断 4-Valent 仕様、$U = 8.0\text{ m/s}, \alpha = 6^\circ, t = 0.8\text{ mm}$, `kOmegaSSTLM`, OpenFOAM v1912, `--np 2 --decomp-method hierarchical`）における 3 格子 GCI・$y^+$ 精細化検証結果:

| 格子 | セル数 | 壁面平均 $y^+$ | 壁面最大 $y^+$ | $C_L$ | $C_D$ | $C_m$ | 状態 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `grid_coarse_asme` `(36×24×24, L4-5, 8層)` | 63,450 | 21.00 | 47.60 | 0.19779 | 0.03334 | -0.01746 | 収束 (`converged=1.0`) |
| `grid_medium_asme` `(50×34×34, L5-6, 12層)` | 377,878 | 4.49 | 28.69 | 0.16180 | 0.03328 | -0.00263 | 収束 (`converged=1.0`) |
| `grid_yplus_refined` `(48×32×32, L6-7, 14層)` | 1,155,538 | 4.27 | 39.13 | 0.16234 | 0.03213 | -0.00419 | 収束（実行可能な最大解像度, 1227.7 s） |
| `grid_fine_asme` `(68×46×46, L6-7, 14層)` | 1,515,216 | - | - | - | - | - | 失敗（負体積セル 2 個により `SIGFPE`） |

- **ASME V&V 20-2009 GCI 評価（`grid_coarse_asme` / `grid_medium_asme` / `grid_yplus_refined`）**:
  - 格子細分化比は $r_{32} = 1.8126 \ge 1.3$、$r_{21} = 1.4515 \ge 1.3$ と ASME 推奨下限を満たす。
  - $C_L$: Medium vs Fine 相対差 **0.3324%**（振動収束 $R = -0.0150$, $F_s = 3.0$, $\text{GCI}_{\text{fine}} = \mathbf{0.9011\%}$）
  - $C_D$: Medium vs Fine 相対差 **3.5781%**（**発散 `divergent`** $R = 17.245 \ge 1.0$。ASME V&V 20-2009 上は Richardson 外挿・GCI 算出は無効であり、旧記録の参考値 $\text{GCI}_{\text{fine}} = 9.6986\%$ は発散系列に対する形式値に過ぎない）
  - **格子相似性・`checkMesh` 品質の制約開示**: 3 格子組は `grid_medium_asme`（背景 `50×34×34`, `featureAngle=60`）から `grid_yplus_refined`（背景 `48×32×32`, `featureAngle=120`）へ背景格子およびスナップ条件が変化しており厳密な幾何相似を満たさない。また採択した 3 格子すべてで `checkMesh` は `mesh_ok = false`（最大歪度 `max skewness = 11.07–19.07`）である。なお OpenFOAM v2512 による $\alpha = 12^\circ$・最大 1,699,780 セル 3 格子および `pimpleFoam` 比較は `docs/data/cfd_vv_phase_b_report.json` に別途記録済み（こちらも `mesh_ok = false`）。
  - $C_m$: Medium vs Fine 相対差 **37.1335%**（振動収束 $R = -0.1048$, $F_s = 3.0$, $\text{GCI}_{\text{fine}} = \mathbf{100.6516\%}$）。絶対差としては $|\Delta C_m| = 0.00156$（等価空力中心ズレ $|\Delta x_{\text{ac}}/c| \approx 0.96\%$）でありゼロ近傍分母により相対 GCI が増幅しているが、ピッチングモーメントの単調格子収束は未達である。
- **150 万セル超での失敗原因と実行可能最大解像度**:
  - `grid_fine_asme`（1,515,216 セル）は OOM ではなく、`snappyHexMesh` による薄肉 0.8 mm エッジ近傍への 14 層付加時に負体積セル 2 個（`min = -2.028734e-11`, `max non-orthogonality = 132.86°`, `Failed 9 mesh checks`）が発生し、`simpleFoam` rank 1 が iteration 10 で `SIGFPE`（exit 136）終了した（150 万セル級での単調収束解および厳密な全面 $y^+ \lesssim 1$ 解は未取得）。
  - 本 VM 環境（2 コア / 7.8 GiB RAM / 3.9 GiB `/tmp`）で収束完走した最大解像度は `grid_yplus_refined`（**1,155,538 セル**、`checkMesh`: `max non-orthogonality = 65.00°`、`max skewness = 19.07`、`yplus_min = 0.027`、`yplus_avg = 4.274`、`yplus_max = 39.127`）である。115 万セル超でも薄肉折り目・前縁エッジ近傍の層崩壊により平均 $y^+ = 4.27$・最大 $y^+ = 39.13$ が残存し、`kOmegaSSTLM` の厳密要件（$y^+ \lesssim 1$）は完全には満たされない。
- **高迎え角 $\alpha = 12^\circ$ 定常 `simpleFoam` vs 非定常 `pimpleFoam` 比較（`a12_steady_vv` / `a12_pimple_unsteady`）**:
  - 同一 334,063 セルメッシュ（$U = 8.0\text{ m/s}, \alpha = 12^\circ$）において、`simpleFoam` 収束場からウォームスタートした `pimpleFoam`（`endTime = 0.20 s`, `maxCo = 5.0`, `wall_s = 3336.53 s`, 末尾 50% の 464 ステップ平均）との差分は以下の通り極めて小さく、$\alpha = 12^\circ$ までの定常 RANS 近似の妥当性が確認された:
    - 定常 `simpleFoam`: $C_L = 0.36688$, $C_D = 0.08993$, $C_m = -0.01172$（平均 $y^+ = 4.81$）
    - 非定常 `pimpleFoam`: $C_L = 0.36712$, $C_D = 0.08998$, $C_m = -0.01163$（平均 $y^+ = 4.81$, $\sigma_{C_L} = 4.2\times 10^{-6}, \sigma_{C_D} = 7.8\times 10^{-7}$）
    - 差分（`pimple - steady`）: $\Delta C_L = \mathbf{+0.000232}$、$\Delta C_D = \mathbf{+0.000052}$、$\Delta C_m = \mathbf{+0.000085}$。
- **参考（旧 3 格子ベースライン, 後方互換記録）**:
  - `grid_coarse`（91,934 セル, 壁面最大 $y^+ = 36.49$）、`grid_medium`（321,619 セル, 壁面最大 $y^+ = 28.78$）、`grid_fine`（490,209 セル, 壁面最大 $y^+ = 26.82$, $r_{21} = 1.1508$）における $C_m$ 相対差は **27.81%**（$\text{GCI}_{\text{fine}} = 107.15\%$）であり、`cfd_vv_report.json` に併記している。

### 5.2 STL 厚み感度解析 (`docs/data/cfd_vv_report.json`)
- *注記（ジオメトリ由来）*: 本厚み感度スイープ（`0.8 mm`: $C_L = 0.13685$）は `ISS-801`/`ISS-802` 適用前のベースラインジオメトリ（`grid_medium` 系統）で計測された値であり、Section 5.1 の厳格無切断 80g/m² ジオメトリ（`grid_medium_asme`: $C_L = 0.16180$）とは別ジオメトリである。
- `0.4 mm`: $C_D = 0.02952, C_L = 0.13953, C_m = -0.00401$
- `0.8 mm`（採用値）: $C_D = 0.03123, C_L = 0.13685, C_m = -0.00476$（`0.4 mm` との差 $\Delta C_D = +0.00171$）
- `2.0 mm`（旧設定）: $C_D = 0.04275, C_L = 0.14913, C_m = -0.01035$（鈍頭バイアスにより $C_D$ が +36.9% 過大評価）

### 5.3 7 機体 21 ケース OpenFOAM 再校正（低 AR 拡張込み）(`docs/data/openfoam_calibration_report.json`, `config/cfd_calibration.json`)
- 既存 5 機体 15 ケース（各ケースの同一ジオメトリ VLM 値を保持）に低アスペクト比 Tier-0 適合 2 機体（`cal_low_ar_dart_070`: $\text{AR}=0.703$, `cal_low_ar_dart_080`: $\text{AR}=0.796$）× 3 条件（計 6 ケース）の Live OpenFOAM v1912 実行結果を追加し、計 **7 機体 21 ケース**で再校正を実施（`skipped_unconverged_count = 0`, `end_time = 250`, `refit_mode = live_low_ar_expansion_21case_refit`）。
- 3D VLM 自体の低 AR ダウンウォッシュ二重減衰を防ぐため `low_ar_cl_alpha_blend = 0.0`・MAP 正則化 `reg_weight = 0.10` を採用し、全 4 パラメータの境界張り付き（`active_bound_count = 0`）を完全に解消。
- *注記（混在データセット開示）*: 本 21 ケースは `ISS-801`/`ISS-802` 適用前の既存 5 機体 15 ケース（旧ジオメトリ CFD 実測値＋$e_{\text{VLM}}=0.95$ フォールバック分解）と、適用後の厳格無切断 80g/m² 低 AR 2 機体 6 ケースを統合したハイブリッド校正データである。
- 校正前（Raw VLM）→ 校正後（21 ケース学習・**7-fold Leave-One-Airframe-Out CV**；`evaluate_calibration_kfold` 既定 `k_folds=None` による全 7 機体 LOO 評価、`TO-04`）:
  - $C_L$ RMSE: `0.0185` → **`0.0125`**（7-fold LOO CV: `0.0126`）
  - $C_D$ RMSE: `0.0174` → **`0.0035`**（7-fold LOO CV: `0.0036`）
  - $C_m$ RMSE: `0.0040` → **`0.0042`**（7-fold LOO CV: `0.0045`）
  - $L/D$ Spearman $\rho$: `0.818` → **`0.819`**（7-fold LOO CV: `0.805`）
  - $C_m$ 符号一致率: `76.2%` → **`76.2%`**（ホールドアウトでは `100.0%`）
- *境界射影仕様（`TO-08`）*: `milcy/origami/layout.py`（`compute_origami_layout_params`）は範囲外の連続・離散設計パラメータを合法 A4 設計ボックスへ射影（box projection / clamping）する仕様を採用しており、探索変異や外部呼び出し時の表現型連続性を保証している。
- **未見機体ホールドアウト検証（`leave_one_airframe_out_holdout`, `cal_dart_narrow_no_winglet`, $N=3$）の全 5 指標**:
  - `cl_rmse = 0.0115`、`cd_rmse = 0.0043`、`cm_rmse = 0.0021`、`ld_spearman_rho = 0.500`、`cm_sign_agreement = 100.0%`。
- **アスペクト比カバレッジと外挿範囲**: 低 AR 2 機体の追加により校正データの実測 AR 範囲は `[0.995, 1.181]` から **`[0.703, 1.181]`** へと拡張され、縦置き A4 到達可能範囲 `[0.632, 1.210]` の大半をカバーした（MAP-Elites 探索範囲は到達可能包絡線に整合する `[0.65, 1.25]` へ再校正済みであり、高 AR 側の未検証外挿をほぼ解消した）。
- 同定パラメータ: `polhamus_kv = 1.1696`、`cd0_form_offset = 0.0113`、`oswald_efficiency_cap = 0.5861`、`x_ac_shift_c = +0.0061`。

### 5.4 多シード基準ベンチマーク (`docs/data/paper_benchmarks.json`, `docs/data/paper_benchmarks.md`)
21 ケース再校正後の `config/cfd_calibration.json`（`1.3-openfoam-4param-map`）、厳密二次エラスティカ翼幅短縮 `(z_tip/L)^2`（`TO-01`）、到達可能 A4 境界 `[0.00, 0.40] × [0.65, 1.25]`（`TO-06`）、一様ボックス `random_search`（`TO-05`）、`mcts_iterations = 36`（`TO-07`）、タイムアウト崖撤廃（`TO-09`）、および `SeedSequence` 独立 Stage 4 シード（`AUDIT-03`）上で再実行した **10 シード（42–51）・150 反復・`duration_s = 6.0`** の実測結果:

| Variant | Evals (mean) | Best Score (mean ± std; med / IQR) | QD Score (mean ± std; med / IQR) | Coverage | Stage 4 Robustness (mean ± std; med / IQR) | Holm $p$ vs `full_milcy` (Best / QD / Rob) | Cliff's $\delta$ (Best / QD / Rob) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `full_milcy` | 146.7 | **0.779 ± 0.024** (0.788 / 0.022) | **5.855 ± 0.988** (5.980 / 1.666) | 0.046 | 0.535 ± 0.077 (0.522 / 0.068) | - | - |
| `no_surrogate` | 147.5 | 0.771 ± 0.011 (0.770 / 0.011) | 6.841 ± 1.178 (6.877 / 1.599) | 0.059 | 0.557 ± 0.094 (0.541 / 0.097) | 0.5338 / 0.5122 / 1.0000 | +0.44 / -0.50 / -0.10 |
| `no_perturbation` | 149.2 | 0.769 ± 0.018 (0.769 / 0.023) | 6.025 ± 0.980 (5.867 / 1.194) | 0.050 | 0.513 ± 0.056 (0.526 / 0.080) | 0.7435 / 1.0000 / 1.0000 | +0.36 / -0.14 / +0.10 |
| `no_mcts` | 147.8 | 0.832 ± 0.080 (0.806 / 0.065) | 7.654 ± 1.462 (7.552 / 2.348) | 0.066 | 0.682 ± 0.092 (0.727 / 0.098) | 0.5296 / 0.1020 / **0.0311** | -0.48 / -0.68 / -0.80 |
| `random_search` | 144.3 | 0.660 ± 0.089 (0.658 / 0.046) | 3.020 ± 0.905 (2.815 / 0.807) | 0.064 | 0.589 ± 0.138 (0.642 / 0.072) | **0.0361** / **0.0030** / 0.5338 | +0.78 / +0.98 / -0.46 |

- **手設計参照ベースライン（Tier-0 適合, 80g/m²・無バラスト・無切断）**:
  - `ref_classic_dart`: Composite `0.251`（Low `5.08 m` / Mid `8.70 m`, Stage 4 Robustness `0.254`）
  - `ref_balanced_glider`: Composite `0.599`（Low `8.80 m` / Mid `14.20 m`, Stage 4 Robustness `0.353`）
  - `ref_wide_glider`: Composite `0.590`（Low `8.73 m` / Mid `14.47 m`, Stage 4 Robustness `0.296`）
- `full_milcy` は一様ボックス `random_search` に対して、全 12 ペア検定（4 変種 × 3 指標）に対する Holm-Bonferroni 多重比較補正後でも Best Score（`0.779 ± 0.024` vs `0.660 ± 0.089`, raw $p = 0.0036$, $p_{\text{Holm}} = 0.0361$, Cliff's $\delta = +0.78$）および QD Score（`5.855 ± 0.988` vs `3.020 ± 0.905`, raw $p = 0.0002$, $p_{\text{Holm}} = 0.0030$, Cliff's $\delta = +0.98$）の両方で統計的に有意に優位であり、手設計最良機 `ref_balanced_glider`（`0.599`）を大きく上回る。
- **アブレーション結果の誠実開示**: 150 反復予算下では `no_surrogate`・`no_perturbation` は `full_milcy` に対して統計的有意差を示さず（全 $p_{\text{Holm}} \ge 0.5122$）、さらに `no_mcts` は `mcts_iterations = 36` としても Stage 4 Robustness で `full_milcy` を有意に上回った（`0.682 ± 0.092` vs `0.535 ± 0.077`, $p_{\text{Holm}} = 0.0311$, Cliff's $\delta = -0.80$）。これは現行 MCTS ブートストラップのヒューリスティック評価が初期シードを狭域へ偏らせていることを示す重要な負のアブレーション知見であり、MCTS 報酬関数の再設計が今後の課題であることを明記する。

### 5.5 純粋 A4 80g/m²・無バラスト・厳格無切断 4-Valent 機体の Live OpenFOAM v1912 スポット検証 (`docs/data/cfd_80gsm_uncut_verification.json`)
`ISS-801`（4-Valent 剛体ガセット無切断、`allow_elevon_slit = False`）および `ISS-802`（純粋 A4 80g/m²・`nose_ballast_g = 0.0`）適用後の新参照 2 機体（`ref_classic_dart`, `ref_balanced_glider`）について、OpenFOAM v1912（`blockMesh` → `snappyHexMesh` → `checkMesh` → `simpleFoam`, `kOmegaSSTLM`, `endTime = 300`, $U = 8.0\text{ m/s}$, $\alpha \in \{4^\circ, 8^\circ\}$）を実機実行し、同一ジオメトリ・条件での校正済み VLM 予測と比較した（全 4 ケース収束）。

| 機体 | $\alpha$ | セル数 | 壁面平均/最大 $y^+$ | CFD $C_L$ | VLM $C_L$ | CFD $C_D$ | VLM $C_D$ | CFD $L/D$ | VLM $L/D$ | CFD $C_m$ | VLM $C_m$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ref_classic_dart` (`AR=1.006`) | $4^\circ$ | 51,104 | 23.6 / 49.7 | 0.1213 | 0.1033 | 0.0166 | 0.0253 | 7.31 | 4.08 | -0.0144 | -0.0062 |
| `ref_classic_dart` (`AR=1.006`) | $8^\circ$ | 51,104 | 24.4 / 49.6 | 0.2497 | 0.2208 | 0.0431 | 0.0440 | 5.80 | 5.02 | -0.0257 | -0.0134 |
| `ref_balanced_glider` (`AR=0.921`) | $4^\circ$ | 51,880 | 23.3 / 48.3 | 0.1090 | 0.0940 | 0.0195 | 0.0265 | 5.59 | 3.56 | -0.0076 | +0.0009 |
| `ref_balanced_glider` (`AR=0.921`) | $8^\circ$ | 51,880 | 24.7 / 49.5 | 0.2310 | 0.2037 | 0.0434 | 0.0436 | 5.33 | 4.67 | -0.0099 | +0.0001 |

- **全体一致指標（4 ケース、HEAD `v1.3-openfoam-4param-map` VLM 同期済み）**:
  - `rmse_cl = 0.0231`、`rmse_cd = 0.0056`、`rmse_cm_pitch = 0.0099`、`rmse_l_over_d = 1.98`（なお 4 ケースとも `checkMesh.mesh_ok = false` である）
  - **単調性・静安定勾配の一致**: 両機体とも $4^\circ \to 8^\circ$ で $C_L$ は単調増加（`cl_monotonic_agree = true`）、ピッチングモーメント勾配 $\Delta C_m / \Delta \alpha < 0$（静安定方向）も CFD・VLM ともに 2/2 機体で符号一致（`cm_slope_sign_agree = true`）。また `ref_classic_dart`（$\Delta C_m = -0.0113$）が `ref_balanced_glider`（$\Delta C_m = -0.0023$）より強い静安定性を持つ序列も再現された。
- **解像度・$y^+$ に関する誠実な制約開示（VM-Constrained Mesh Caveat）**:
  - 本スポット検証は VM 計算資源制約（2 コア / 6.6 GiB RAM / 3.9 GiB `/tmp`）下で `block_res = (32, 22, 22)`・`surf_levels = (4, 5)`・`n_layers = 6`（約 5.1 万〜5.2 万セル）の粗〜中解像度メッシュにより実行している。
  - 壁面 $y^+$ は平均 `23.3–24.7`・最大 `48.3–49.7` であり、`kOmegaSSTLM` 遷移モデルの厳密な壁面解像要件（$y^+ \lesssim 1$）を大きく超過している（特に $\alpha = 4^\circ$ での CFD $C_D$ 低下と VLM $C_D$ との乖離には粗格子・高 $y^+$ による摩擦抗力過小評価が寄与し得る）。したがって本データは精密な壁面解像ベンチマークではなく、新 80g/m²・無切断 4-Valent 機体に対する方向性・静安定符号の実機スポット検証として位置付ける（精密な $y^+ \lesssim 1$ / GCI / `pimpleFoam` 検証には `tools/run_openfoam_vv_suite.py` を多コア計算機上で実行すること）。
