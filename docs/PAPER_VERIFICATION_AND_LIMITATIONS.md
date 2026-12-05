# Paper Verification, Validation, and Scope/Limitations Guide

本ドキュメントは `Milcy-algorithm` の研究成果を学術論文としてまとめる際に明示すべき **物理モデルの仮定・意図的トレードオフ（Limitations & Scope）**、**CFD 数値検証（Verification）手順**、**多シード比較・アブレーション再現手順**、および **A4 実機 Sim-to-Real 検証プロトコル** を定義します。

## 1. 意図的設計トレードオフと Limitations & Scope

論文本文の Methodology / Limitations 節では、以下の多忠実度設計を明示的に記述してください。

1. **多忠実度空力分離（3D VLM + OpenFOAM 4パラメータ校正）**
   - Stage 2 の 3D VLM（`milcy/aero/vlm.py`）は機体軸 `-X` 固定の後流（body-axis trailing wake）と Trefftz 面誘導抗力を用いて高速評価し、低アスペクト比・低レイノルズ数（$Re \approx 10^4\text{--}10^5$）の粘性・前縁剥離渦効果は `milcy/aero/aero_model.py`（SSOT）と `config/cfd_calibration.json` により補正します。
   - 6DoF 積分器（`milcy/aero/flight_6dof.py` + IEEE-754 厳密等価 C99 `ctypes` カーネル `milcy/aero/_flight_6dof_c99.c`）は Wieselsberger 地面効果（$k_{\text{GE}} \ge 0.35$、受動性保証）、滑らか着地沈下速度ペナルティ（$v_y \in [-4.0, -2.2]\text{ m/s}$）、および Polhamus 渦揚力を含む厳密非線形トリム角 $C_m(\alpha_{\text{trim}})=0$（`milcy/aero/benchmark.py`）を組み込んでいます。
   - 動安定微係数（$C_{m_q}, C_{l_p}, C_{n_r}, C_{m_{\dot{\alpha}}}$）はストリップ理論と経験ベースライン（`milcy/aero/vlm.py`, `milcy/cfd/calibration.py`）に基づく近似であり、強制振動 CFD による直接同定ではないことを明記してください。
2. **準静的空力弾性（Representatively Loaded Elastica & Swept-Delta Torsion Box）**
   - `milcy/aero/benchmark.py` の `compute_aeroelastic_assessment` / `compute_aeroelastic_flex` は $10\text{ m/s}$ 射出時の代表荷重に対する非伸縮エラスティカ（Cosserat 追従荷重モデル、`milcy/aero/aeroelastic.py`）を用いて翼端たわみ比・実効上反角増加・投影翼幅短縮（foreshortening）による誘導抗力増加を評価します。
   - ねじり発散速度 $V_{\text{div}}$ は後退デルタ翼の曲げ–ねじり連成 washout 安定化（Diederich–Budiansky）および折畳み前縁の多層半閉断面トーションボックス剛性を組み込み、座屈・ねじり発散（$V_{\text{div}} / V < 1.0$）・投擲時キール座屈は Stage 2/2.5/4 共通でハード失格化します。
   - 完全連成非定常流体構造相互作用（FSI）は今後の拡張課題（Limitations）として明示してください。
3. **2 紙種モード分離（`pure_a4_80gsm` vs `clip_ballast`）**
   - `ParametricOrigamiConfig.paper_mode` により、完全無改造 A4 80 gsm 折紙のみを許可する `pure_a4_80gsm`（`nose_ballast_g == 0.0`, `paper_gsm == 80.0` を厳格強制）と、ペーパークリップ等の機首バラストを許容する `clip_ballast`（既定・後方互換）を明示的に分離しています。
4. **評価ステージ分離とサロゲート利用**
   - Stage 2 は無風水平射出（$6 / 10\text{ m/s}$, 高度 $1.5\text{ m}$）＋モデル摂動ワーストケース（CVaR/Minimax 的ゲート）を用い、Dryden 乱流・射出ジッター・手折り非対称性・重心ズレは Stage 4（`milcy/eval/robustness.py`）で独立検証します。
   - SAIL 型 RBF/GP サロゲート（`milcy/search/surrogate.py`）は候補事前選別のみに使用し、アーカイブ登録は全件物理シミュレーション実測値のみで行います。

## 2. CFD 数値検証（Verification）チェックリスト

OpenFOAM 校正（`tools/calibrate_from_openfoam.py`）およびエリート機体スポット監査（`tools/verify_elites_with_cfd.py`）を論文へ掲載する際は、以下を記録・添付してください。

- **SSOT パリティ**: `tools/calibrate_from_openfoam.py` は各機体の `vlm_x_ac_rel`（$\mathrm{d}C_m/\mathrm{d}C_L$）を算出し、`CFDCalibrationPoint` へ渡すことで 6DoF と同一の `cm_vortex` 腕長を使用します。
- **収束ゲート**: `parse_openfoam_force_coeffs` の `converged == 1.0`（末尾 25% 区間の標準偏差 $\sigma_{C_D} < 0.015$, $\sigma_{C_L} < 0.03$）を満たすケースのみ校正に採用します。
- **薄肉 STL と厚み感度**: 既定 STL 厚みは `0.0008 m`（`0.8 mm`）。論文では `0.4 mm / 0.8 mm / 2.0 mm` 等の厚み感度解析を付録へ記載してください。
- **格子収束性（ASME V&V 20 GCI）と $y^+ \le 1$**: `milcy/cfd/openfoam_case.py` の `build_asme_vv20_grid_presets`（$r_{32}, r_{21} \ge 1.3$・$y^+ \le 1$ 境界層第 1 層設計）、`compute_asme_vv20_gci`（Celik et al. 2008）、`parse_checkmesh_log`、`recommended_solver_for_alpha`（$|\alpha| \ge 12^\circ$ で非定常 `pimpleFoam`）を用いて検証し、`collect_cfd_provenance` で再現性メタデータを記録します。
- **パラメータ識別性とネスト交差検証**: `fit_parsimonious_cfd_calibration` が返す `active_bound_count == 0` であること、およびハイパーパラメータ・リークのないネスト Leave-One-Airframe-Out CV（`evaluate_calibration_nested_loocv`）を報告してください。

## 3. 多シード比較・アブレーション・報酬感度分析の再現

```bash
python tools/run_paper_benchmarks.py \
  --seeds 42,43,44,45,46,47,48,49,50,51 \
  --iterations 80 \
  --bootstrap-count 4 \
  --mcts-iterations 16 \
  --batch-size 8 \
  --output-dir docs/data

python tools/run_reward_sensitivity.py \
  --iterations 48 \
  --bootstrap-count 4 \
  --mcts-iterations 16 \
  --output docs/data/reward_sensitivity_report.json
```

`full_milcy` / `no_surrogate` / `no_perturbation` / `random_search` および定番手設計ベースライン 3 機体の平均・標準偏差・中央値・IQR・95% ブートストラップ信頼区間・Mann-Whitney U（Holm-Bonferroni 補正付き）・対応あり Wilcoxon 符号順位検定・Cliff's $\delta$ 効果量が `paper_benchmarks.json` / `.md` へ出力されます。

## 4. A4 実機 Sim-to-Real 検証プロトコル（TD-05：後日実測予定）

屋内実機投擲試験（`TD-05`）はユーザー方針により本ソフトウェア検証フェーズ後の実機実験として実施します。`tools/generate_printable_a4.py` により出力した A4 展開図（同一紙種・例: 80 gsm または 100 gsm 上質紙、繊維目方向 `grain_angle_deg` を統一）を用い、以下の手順で実施してください。

1. **比較機体（最低 5 機体）**: Milcy 発見エリート上位 3 機体 + 定番手設計ベースライン 2 機体（クラシックダーツ、標準グライダー）。
2. **投射条件**: 屋内無風環境（体育館等）、投射高さ $1.5\text{ m}$、水平投射（簡易ゴムカタパルトまたは一定初速ランチャー推奨）、各機体 $N \ge 10$ 回投射。
3. **計測項目**: 滞空時間 $t_{\text{flight}}$ [s]、水平飛行距離 $D$ [m]、有効滑空比 $D / h_0$、墜落・ロール発散の有無。
4. **評価指標**: シミュレーション順位（`composite_score`, `distance_m`）と実測中央値の Spearman 順位相関係数 $\rho$、およびエリート機 vs 定番機の Mann-Whitney U 検定。

## 5. 取得済み OpenFOAM V&V・再校正・10 シード統計・報酬感度実測データ (`docs/data/`)

以下の実測データをリポジトリに固定済みです。

### 5.1 格子収束性（GCI）・壁面 $y^+$・`pimpleFoam` 検証 (`docs/data/cfd_vv_report.json`)
代表機体 `cal_balanced_ballast12`（$U = 8.0\text{ m/s}, \alpha = 6^\circ, t = 0.8\text{ mm}$, `kOmegaSSTLM`）:

| 格子（高解像度ベースライン） | セル数 | 壁面平均 $y^+$ | $C_L$ | $C_D$ | $C_m$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Coarse `(32×22×22, L4-5)` | 91,934 | 13.18 | 0.14292 | 0.02828 | -0.00735 |
| Medium `(48×32×32, L5-6)` | 321,619 | 4.84 | 0.13685 | 0.03123 | -0.00476 |
| Fine `(56×38×38, L5-6, 14層)` | 490,209 | 3.84 | 0.13450 | 0.03102 | -0.00373 |

- **ASME V&V 20 パイプライン実実行検証 (`OpenFOAM-1912`, `asme_vv20_3grid_smoke` / `pimplefoam_a12_smoke`)**:
  - 3 格子（`1,748 / 5,994 / 30,692 cells`）で **`r32 = 1.5080 >= 1.3`・`r21 = 1.7236 >= 1.3`** の ASME V&V 20 細分化比・`checkMesh` 品質パーサ・$C_L/C_D/C_m$ 全 GCI 算出、および $\alpha = 12^\circ$ 非定常 `pimpleFoam` 実行（`rc = 0`）を実バイナリで実証済みです。
  - **検証限界（Limitations として明記必須）**: 高解像度ベースライン 3 格子（92k–490k セル）では $r_{21} = 1.1508 < 1.3$・平均 $y^+ = 3.84$・ゼロ近傍 $C_m$ の相対 $\text{GCI}_{\text{fine}} = 107.15\%$ が残存しています。本番論文掲載に向けた $y^+ \le 1$・$r_{21} \ge 1.3$ フル解像度再計算および強制振動 CFD による動安定微係数同定は計算資源依存の今後の課題です。

### 5.2 STL 厚み感度解析 (`docs/data/cfd_vv_report.json`)
- `0.4 mm`: $C_D = 0.02951, C_L = 0.13954, C_m = -0.00402$
- `0.8 mm`（採用値）: $C_D = 0.03123, C_L = 0.13685, C_m = -0.00476$（`0.4 mm` との差 $\Delta C_D = +0.0017$）
- `2.0 mm`（旧設定）: $C_D = 0.04279, C_L = 0.14906, C_m = -0.01038$（鈍頭バイアスにより $C_D$ が +37% 過大評価）

### 5.3 5 機体 15 ケース OpenFOAM 再校正 (`docs/data/openfoam_calibration_report.json`, `config/cfd_calibration.json`)
- 全 15 ケース完全収束（`skipped_unconverged_count = 0`、`active_bound_count = 0`）。
- 校正前（Raw VLM）→ 校正後: $C_L$ RMSE `0.0109 -> 0.0069`、$C_D$ RMSE `0.0170 -> 0.0048`、$C_m$ RMSE `0.0035 -> 0.0025`、$L/D$ Spearman $\rho$ `0.879 -> 0.932`、$C_m$ 符号一致率 `86.7% -> 100.0%`。
- **未見機体ホールドアウトの限界**: 5 機体規模での Leave-One-Airframe-Out では $C_L$ RMSE `0.0118`・$L/D$ Spearman $\rho = 0.500$ に留まるため、拡張 $AR$ スイート（`extended_ar_calibration_suite`）およびリークなしネスト LOOCV（`evaluate_calibration_nested_loocv`）を整備済みです。

### 5.4 10 シード基準ベンチマーク (`docs/data/paper_benchmarks.json`, `docs/data/paper_benchmarks.md`)
10 シード（`42–51`）・80 反復・`config/milcy_map_elites.yaml` SSOT（$6\text{ s}$, `dt=0.002`, `perturbation_weight=0.25`, `clip_ballast` モード、C99 6DoF アクセラレータ有効）の実測結果:

| Variant | Best (mean ± std) | Best 95% CI | QD (mean ± std) | Coverage | p-val Best (Holm) | p-val QD (Holm) | Cliff's $\delta$ (Best / QD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `full_milcy` | **1.437 ± 0.026** | [1.420, 1.451] | **11.489 ± 1.888** | 0.053 | - | - | - |
| `no_surrogate` | 1.412 ± 0.086 | [1.358, 1.458] | 12.763 ± 1.943 | 0.062 | 0.6776 (1.0000) | 0.0757 (0.2270) | +0.12 / -0.48 |
| `no_perturbation` | 1.437 ± 0.026 | [1.420, 1.451] | 11.489 ± 1.888 | 0.053 | 1.0000 (1.0000) | 1.0000 (1.0000) | +0.00 / +0.00 |
| `random_search` | 1.467 ± 0.037 | [1.446, 1.488] | 10.046 ± 1.459 | 0.054 | 0.0539 (0.1617) | 0.1212 (0.2424) | -0.52 / +0.42 |

- **3 参照手設計ベースライン（全件有効 `valid == 1.0`）**: `ref_classic_dart = 0.417`（4.87 m / 9.59 m）、`ref_balanced_glider = 0.977`（5.79 m / 13.94 m）、`ref_wide_glider = 1.209`（7.51 m / 17.22 m）。`full_milcy` の Best 平均（`1.437`）は最良手設計ベースラインを **+18.9%** 上回りました。
- **統計的解釈（有利・不利双方の誠実な報告）**:
  - `full_milcy` は `random_search` に対して **QD スコア（多様性×性能）で優位**（`11.489` vs `10.046`、対応あり Wilcoxon $p = 0.0371$、Cliff's $\delta = +0.42$；Holm 補正 Mann-Whitney $p_{\text{adj}} = 0.2424$）。
  - 一方、80 反復予算における単一 Best スコアでは広域ランダム変異（`mutation_rate=0.85`）を行う `random_search`（`1.467`）が `full_milcy`（`1.437`）を僅差で上回り（$\delta = -0.52$、$p_{\text{adj}} = 0.1617$）、`no_surrogate` は UCB 事前選別による活用バイアスがないぶん QD カバレッジ（`12.763`）で微増しました（`full_milcy` は Best 分散 `std = 0.026` vs `0.086` と約 3.3 倍安定）。

### 5.5 報酬定数の系統的感度分析 (`docs/data/reward_sensitivity_report.json`)
主要 5 報酬・ペナルティ定数（`perturbation_weight`, `stiffness_decay`, `flight_time_exp`, `ld_exp`, `landing_penalty_slope`）を各 ±20% 摂動した全 10 シナリオにおける候補ランキング安定性:
- **Spearman 順位相関 $\rho$**: 最小 **`0.9396`** / 平均 **`0.9841`**
- **Kendall 順位相関 $\tau$**: 最小 **`0.8205`** / 平均 **`0.9513`**
- **Top-1 設計維持率**: **`100.0%`**（全 10 シナリオで同一の Top-1 設計を維持）
- **Top-3 形態記述子の最大変動幅**: アスペクト比 `0.052`、翼面荷重 `0.023 kg/m^2`、静安定余裕 `0.070`（±20% 報酬摂動に対し上位設計群の物理形態は極めて頑健）
