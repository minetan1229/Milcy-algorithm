# Paper Verification, Validation, and Scope/Limitations Guide

本ドキュメントは `Milcy-algorithm` の研究成果を学術論文としてまとめる際に明示すべき **物理モデルの仮定・意図的トレードオフ（Limitations & Scope）**、**CFD 数値検証（Verification）手順**、**多シード比較・アブレーション再現手順**、および **A4 実機 Sim-to-Real 検証プロトコル** を定義します。

## 1. 意図的設計トレードオフと Limitations & Scope

論文本文の Methodology / Limitations 節では、以下の多忠実度設計を明示的に記述してください。

1. **多忠実度空力分離（3D VLM + OpenFOAM 4パラメータ校正）**
   - Stage 2 の 3D VLM（`milcy/aero/vlm.py`）は機体軸 `-X` 固定の後流（body-axis trailing wake）と Trefftz 面誘導抗力を用いて高速評価し、低アスペクト比・低レイノルズ数（$Re \approx 10^4\text{--}10^5$）の粘性・前縁剥離渦効果は `milcy/aero/aero_model.py`（SSOT）と `config/cfd_calibration.json` により補正します。
   - 動安定微係数（$C_{m_q}, C_{l_p}, C_{n_r}, C_{m_{\dot{\alpha}}}$）はストリップ理論と経験ベースライン（`milcy/aero/vlm.py`, `milcy/cfd/calibration.py`）に基づく近似であり、強制振動 CFD による直接同定ではないことを明記してください。
   - 6DoF RK4 積分器（`milcy/aero/flight_6dof.py`）は Pure NumPy/CuPy 実装に加え、任意のオンデマンド C99 `ctypes` 加速層（`milcy/aero/_flight_6dof_c99.py`, `-O3 -std=c99 -fno-fast-math -ffp-contract=off`、CPU スカラー経路と bit-exact 一致・`gcc` 不在時自動フォールバック）を備えています。
2. **準静的空力弾性（Representatively Loaded Elastica）**
   - `milcy/aero/benchmark.py` の `compute_aeroelastic_flex` は $10\text{ m/s}$ 射出時の代表荷重に対する非伸縮エラスティカ（Cosserat 追従荷重モデル、`milcy/aero/aeroelastic.py`）を用いて翼端たわみ比・実効上反角増加・投影翼幅短縮（foreshortening）による誘導抗力増加・剛性ペナルティを評価します。
   - 単層一様等価剛性 `EI`（構造係数 `k_struct <= 1.5`）と `3.5g` 過渡荷重キャップは互いに較正された保守近似であり、純粋 A4 80g/m² 無バラスト空間では `tip_ratio <= 0.60` ゲートにより特に `fold_count = 3, 4` の薄翼候補の多くが棄却され、到達可能領域が比較的高剛性・低〜中アスペクト比側へ絞られます。連成流体構造相互作用（FSI）や翼ねじり（空力弾性ウォッシュアウト）、テーパー翼の断面剛性分布 $EI(z)$ は今後の拡張課題（Limitations）として明示してください。
3. **評価ステージ分離とサロゲート利用**
   - Stage 2 は無風水平射出（$6 / 10\text{ m/s}$, 高度 $1.5\text{ m}$）＋モデル摂動 3 ワーストケース（低速失速/抗力側 $\Delta C_{m0}=-0.005$、高速ズーム/トリム側 $\Delta C_{m0}=+0.005$ に左右対称ロール・ヨートリム摂動 $\pm 0.0035 / \pm 0.0009$・$\pm 4^\circ$ を組み合わせた 3 ケース、重み $w=0.25$ の CVaR/Minimax ゲート、`TO-004`）を用い、Dryden 乱流・射出ジッター・手折り非対称性・重心ズレは Stage 4（`milcy/eval/robustness.py`）で独立検証します。
   - SAIL 型 RBF/GP サロゲート（`milcy/search/surrogate.py`）は候補事前選別のみに使用し、アーカイブ登録は全件物理シミュレーション実測値のみで行います。
4. **確定済み数値・探索設計トレードオフ（Option A 固定）**
   - **VLM 微小面ガード（`TO-02`）**: `milcy/aero/vlm.py` の `3 mm` 絶対最小翼弦・ウィングレット下限を維持し、手折り不能な極小面（例: `0.5 mm`）の不要パネル化を防止します。
   - **失速後ブレンド・空力弾性ゲート（`TO-04`, `TO-05`）**: `milcy/aero/aero_model.py` の OpenFOAM 校正連動 Polhamus＋失速モデル、および `milcy/aero/aeroelastic.py` の一様 `EI`・`tip_ratio <= 0.60` ゲートを維持します。
   - **探索・評価契約（`TO-06`, `TO-07`, `TO-08`）**: 物理評価回数基準のベンチマーク予算・現行 `random_search` 比較・MAP-Elites の `eps` ヒステリシス（`milcy/search/grid.py`）を維持し、V&V 欠損時は全体停止せず `None`/`invalid` を明示返却する契約（`tools/run_openfoam_vv_suite.py`）を採用します。

## 2. CFD 数値検証（Verification）チェックリスト

OpenFOAM 校正（`tools/calibrate_from_openfoam.py`）およびエリート機体スポット監査（`tools/verify_elites_with_cfd.py`）を論文へ掲載する際は、以下を記録・添付してください。

- **SSOT パリティ**: `tools/calibrate_from_openfoam.py` は各機体の `vlm_x_ac_rel`（$\mathrm{d}C_m/\mathrm{d}C_L$）を算出し、`CFDCalibrationPoint` へ渡すことで 6DoF と同一の `cm_vortex` 腕長を使用します。
- **収束ゲート**: `parse_openfoam_force_coeffs` の `converged == 1.0`（末尾 25% 区間の標準偏差 $\sigma_{C_D} < 0.005$, $\sigma_{C_L} < 0.02$, $\sigma_{C_m} < 0.015$）を満たすケースのみ校正に採用します。
- **薄肉 STL と厚み感度**: 既定 STL 厚みは `0.0008 m`（`0.8 mm`）。論文では `0.4 mm / 0.8 mm / 2.0 mm` 等の厚み感度解析を付録へ記載してください。
- **格子収束性（GCI）と $y^+$**: `kOmegaSSTLM` 遷移モデル使用時は `checkMesh` 品質・壁面 $y^+ \lesssim 1$・粗/中/密 3 格子の GCI、および高迎え角（$\alpha \ge 12^\circ$）での `simpleFoam` vs `pimpleFoam` 比較を提示してください。
- **パラメータ識別性**: `fit_parsimonious_cfd_calibration` が返す `active_bound_count == 0` であること、および全機体グループ交差検証（`cv_cl_rmse`, `cv_cd_rmse`, `cv_cm_rmse`, `cv_ld_spearman_rho`）を報告してください。

## 3. 多シード比較・アブレーション実験の再現

```bash
python tools/run_paper_benchmarks.py \
  --seeds 42,43,44,45,46,47,48,49,50,51 \
  --iterations 150 \
  --workers 2 \
  --output-dir docs/data
```

`full_milcy` / `no_surrogate` / `no_perturbation` / `no_mcts` / `random_search` および定番手設計ベースライン 3 機体の平均・標準偏差・中央値・IQR・Mann-Whitney U 検定（Holm-Bonferroni 補正）・Cliff's $\delta$ が `paper_benchmarks.json` および `paper_benchmarks.md` へ出力されます。

## 4. A4 実機 Sim-to-Real 検証プロトコル

`tools/prepare_field_test_kit.py --prepare`（内部で `tools/generate_printable_a4.py` を呼び出し）により出力した 1:1 原寸 A4 展開図（純粋 A4 標準コピー用紙 `80 g/m²`・繊維目縦目 `grain_angle_deg = 0°`・完全無バラスト `0.0 g`・無切断 4-Valent ガセット折り線 `gap = 0.000 mm`）を用い、以下の手順で実機検証を実施し、計測 CSV を `tools/prepare_field_test_kit.py --analyze` で集計してください。

1. **比較機体（最低 4 vs 4 設計＝8 機体、推奨 6 vs 6 以上）**: 従来の 3 vs 2 設計構成では両側 Mann-Whitney U 検定の数学的最小 $p$ 値が $2 / \binom{5}{2} = 0.2000 > 0.05$ となり $\alpha = 0.05$ の有意水準へ原理的に到達不能（試行単位のプールは擬似反復により偽陽性率が 55% 超へ膨張）であるため、有意差検定を行う本試験では最低 4 vs 4 設計（最小両側 $p = 0.0286$、推奨 6 vs 6 で最小 $p = 0.0022$）を採用する（`prepare_field_test_kit.py` の既定 5 機体構成はパイロット確認・順位相関チェック用として位置付ける）。
2. **投射条件**: 屋内無風環境（体育館等）、投射高さ $1.5\text{ m}$、水平投射（簡易ゴムカタパルトまたは一定初速ランチャー推奨）、各機体 $N \ge 10$ 回投射。複数初速（例: $6\text{ m/s}$ と $10\text{ m/s}$）を用いる場合は必ず速度層別解析を実施し、シンプソンのパラドックスによる相関反転を防止する。
3. **計測項目**: 滞空時間 $t_{\text{flight}}$ [s]、水平飛行距離 $D$ [m]、有効滑空比 $D / h_0$、墜落・ロール発散の有無。
4. **評価指標**: 各機体の設計単位集計（中央値・IQR・Q25・CVaR20）を用いた設計レベル両側 Mann-Whitney U 検定、速度層別 Spearman 順位相関係数 $\rho$（複数速度プーリング時は機体単位集約により反復測定擬似反復を排除）、距離・滞空時間 MAE/RMSE、および速度スケーリング比（`tools/analyze_sim_to_real.py` / `tools/prepare_field_test_kit.py --analyze` で算出）。

## 5. 取得済み OpenFOAM V&V・再校正・多シード実測データ (`docs/data/`)

以下の実測データをリポジトリに固定済みです。

### 5.1 格子収束性（ASME GCI）・壁面 $y^+$・非定常 `pimpleFoam` 比較 (`docs/data/cfd_vv_report.json`)
代表機体 `cal_balanced_ballast12`（純粋 A4 80g/m²・無バラスト・厳格無切断 4-Valent 仕様、$U = 8.0\text{ m/s}, \alpha = 6^\circ, t = 0.8\text{ mm}$, `kOmegaSSTLM`, OpenFOAM v1912, `--np 2 --decomp-method hierarchical`）における 3 格子 GCI・$y^+$ 精細化検証結果:

| 格子 | セル数 | 壁面平均 $y^+$ | 壁面最大 $y^+$ | $C_L$ | $C_D$ | $C_m$ | 状態 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `grid_coarse_asme` `(36×24×24, L4-5, 8層)` | 63,450 | 21.00 | 47.60 | 0.19779 | 0.03334 | -0.01746 | 収束 (`converged=1.0`; `checkMesh mesh_ok=false`, `max_skewness=3.46`) |
| `grid_medium_asme` `(50×34×34, L5-6, 12層)` | 377,878 | 4.49 | 28.69 | 0.16180 | 0.03328 | -0.00263 | 収束 (`converged=1.0`; `checkMesh mesh_ok=false`, `max_skewness=11.07`) |
| `grid_yplus_refined` `(48×32×32, L6-7, 14層)` | 1,155,538 | 4.27 | 39.13 | 0.16234 | 0.03213 | -0.00419 | 収束（実行可能な最大解像度, 1227.7 s; `checkMesh mesh_ok=false`, `max_skewness=19.07`） |
| `grid_fine_asme` `(68×46×46, L6-7, 14層)` | 1,515,216 | - | - | - | - | - | 失敗（負体積セル 2 個により `SIGFPE`） |

- **ASME V&V 20-2009 GCI 評価（`grid_coarse_asme` / `grid_medium_asme` / `grid_yplus_refined`）**:
  - 格子細分化比は $r_{32} = 1.8126 \ge 1.3$、$r_{21} = 1.4515 \ge 1.3$ と ASME 推奨下限を満たす。
  - $C_L$: Medium vs Fine 相対差 **0.3324%**（振動収束 $R = -0.0150$, $F_s = 3.0$, $\text{GCI}_{\text{fine}} = \mathbf{0.9011\%}$）
  - $C_D$: Medium vs Fine 相対差 **3.5781%**（発散的 $R = 17.245 \ge 1$ のため ASME GCI・Richardson 外挿値は未定義 `null`；単調格子収束未達）
  - $C_m$: Medium vs Fine 相対差 **37.1335%**（振動収束 $R = -0.1048$, $F_s = 3.0$, $\text{GCI}_{\text{fine}} = \mathbf{100.6516\%}$）。絶対差としては $|\Delta C_m| = 0.00156$（等価空力中心ズレ $|\Delta x_{\text{ac}}/c| \approx 0.96\%$）でありゼロ近傍分母により相対 GCI が増幅しているが、ピッチングモーメントの単調格子収束は未達である。
- **150 万セル超での失敗原因・STL 構造限界・遷移モデル境界条件**:
  - `grid_fine_asme`（1,515,216 セル）は OOM ではなく、薄肉 0.8 mm の非単一多様体（独立閉プリズム重ね合わせ）STL のエッジ近傍へ `snappyHexMesh` が 14 層付加する際に負体積セル 2 個（`min = -2.028734e-11`, `max non-orthogonality = 132.86°`, `Failed 9 mesh checks`）が発生し、`simpleFoam` rank 1 が iteration 10 で `SIGFPE`（exit 136）終了した（150 万セル級での単調収束解、水密単一多様体 CSG 化による `checkMesh mesh_ok=true`、および厳密な全面 $y^+ \lesssim 1$ 解は未取得であり v2 課題）。
  - 本 VM 環境（2 コア / 7.8 GiB RAM / 3.9 GiB `/tmp`）で収束完走した最大解像度は `grid_yplus_refined`（**1,155,538 セル**、`checkMesh`: `max non-orthogonality = 65.00°`、`max skewness = 19.07`、`yplus_min = 0.027`、`yplus_avg = 4.274`、`yplus_max = 39.127`）である。115 万セル超でも薄肉折り目・前縁エッジ近傍の層崩壊により平均 $y^+ = 4.27$・最大 $y^+ = 39.13$ が残存し、`kOmegaSSTLM` + `nutLowReWallFunction` の厳密要件（$y^+ \lesssim 1$）を満たさないバッファ層バイアス（摩擦抗力・遷移位置の系統誤差）が残る。また流入乱流強度は風洞級の `Tu = 1.0%`（$Re_{\theta t,\text{in}} \approx 584$）に固定されており、無風屋内（`Tu ~ 0.2%`, $Re_{\theta t,\text{in}} \approx 1061$）への外挿時には遷移位置の差異に留意を要する。
- **高迎え角 $\alpha = 12^\circ$ 定常 `simpleFoam` vs 非定常 `pimpleFoam` 比較（`a12_steady_vv` / `a12_pimple_unsteady`）**:
  - 同一 334,063 セルメッシュ（$U = 8.0\text{ m/s}, \alpha = 12^\circ$）において、`simpleFoam` 収束場からウォームスタートした `pimpleFoam`（`endTime = 0.20 s`, `maxCo = 5.0`, `wall_s = 3336.53 s`, 末尾 50% の 464 ステップ平均）との差分は以下の通り極めて小さく、短時間（`0.20 s`）のウォームスタート近接比較においては定常 RANS と整合した（ただし長時間・統計的非定常検証ではなく、平均 $y^+ = 4.81$ の制約下にある）:
    - 定常 `simpleFoam`: $C_L = 0.36688$, $C_D = 0.08993$, $C_m = -0.01172$（平均 $y^+ = 4.81$）
    - 非定常 `pimpleFoam`: $C_L = 0.36712$, $C_D = 0.08998$, $C_m = -0.01163$（平均 $y^+ = 4.81$, $\sigma_{C_L} = 4.2\times 10^{-6}, \sigma_{C_D} = 7.8\times 10^{-7}$）
    - 差分（`pimple - steady`）: $\Delta C_L = \mathbf{+0.000232}$、$\Delta C_D = \mathbf{+0.000052}$、$\Delta C_m = \mathbf{+0.000085}$。
- **参考（旧 3 格子ベースライン, 後方互換記録）**:
  - `grid_coarse`（91,934 セル, 壁面最大 $y^+ = 36.49$）、`grid_medium`（321,619 セル, 壁面最大 $y^+ = 28.78$）、`grid_fine`（490,209 セル, 壁面最大 $y^+ = 26.82$, $r_{21} = 1.1508$）における $C_m$ 相対差は **27.81%**（$\text{GCI}_{\text{fine}} = 107.15\%$）であり、`cfd_vv_report.json` に併記している。

#### 5.1.1 ISS-M03 Phase B: 別ランの $\alpha=12^\circ$ 3 格子検証・非定常比較 (`docs/data/cfd_vv_phase_b_report.json`)

代表機体 `cal_balanced_ballast12`（$U=8\text{ m/s}$、`kOmegaSSTLM`、OpenFOAM-v2512）。この報告は前節に記載した既存3格子GCI（収束最大 `grid_yplus_refined` 1,155,538セル、`grid_fine_asme` 1,515,216セルは SIGFPE 失敗）および0.20 s PIMPLE比較（`a12_pimple_unsteady` 334,063セル）とは異なる実行条件・旧ジオメトリ/重心仕様での独立ランです（定常 $\alpha=12^\circ$ の $C_m = -0.03131$ は前節 `a12_steady_vv` の $C_m = -0.01172$ と 2.67 倍異なり、同一ジオメトリ比較ではありません）。レポートの provenance にある生成元コミットは `f14fe5c` で、最新リモート変更後に再実行した結果ではありません。

| 格子 | 解像度 | セル数 | $y^+_{avg}/y^+_{max}$ | $C_L$ | $C_D$ | $C_{m,pitch}$ | `checkMesh` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Coarse | `32×22×22` | 52,801 | 22.29 / 49.62 | 0.35897 | 0.08900 | -0.03565 | 2 checks failed |
| Medium | `48×32×32` | 324,570 | 5.03 / 30.05 | 0.35128 | 0.08692 | -0.03131 | 2 checks failed |
| Fine | `66×44×44` | 1,699,780 | 5.08 / 18.48 | 0.35403 | 0.08704 | -0.03324 | 3 checks failed |

- 格子比 $r_{21}=1.7366$, $r_{32}=1.8318$ はいずれも1.3以上ですが、$C_L$, $C_D$, $C_{m,pitch}$ はすべて振動収束で、$p_{obs}$ は算出できません。報告された Fine GCI（$C_L$ 1.153%, $C_D$ 0.2116%, $C_{m,pitch}$ 8.6417%）は仮定 $p=2$, $F_s=3$ による値であり、漸近収束の証明ではありません。
- `checkMesh` は3格子すべて失敗しました。Coarse は小 determinant セル699個・concave cells 3,027個、Medium はそれぞれ2,867個・21,169個、Fine は最大 skewness 4.2781（高 skew face 1面）、小 determinant セル1,411個・concave cells 104,369個で、失敗チェック数は2/2/3です。Fineでも $y^+_{avg}=5.08$, $y^+_{max}=18.48$ であり、遷移モデルの理想値 $y^+\le1$ を満たしません。係数履歴の `converged=1` はメッシュ品質合格を意味しません。
- 同じMedium格子の `simpleFoam` は $(C_L,C_D,C_{m,pitch})=(0.351284,0.086920,-0.031314)$、`pimpleFoam` は $(0.352472,0.087122,-0.031703)$ でした。PIMPLEは要求0.5 sに対し0.500063 s、最大 $Co=5$、1,611サンプル、8 MPI ranks。これは短時間の近接比較にとどまり、長時間・統計的非定常検証ではありません。Medium格子も `checkMesh mesh_ok=false`（2件失敗）です。

### 5.2 STL 厚み感度解析 (`docs/data/cfd_vv_report.json`)
- **ジオメトリ仕様に関する注記**: 本厚み感度解析（`0.4 / 0.8 / 2.0 mm`）は旧仕様（旧バラスト・旧エレボン）ジオメトリの `grid_medium`（321,619 セル, $C_L = 0.13685, C_m = -0.00476$）上で実施した値であり、§5.1 の現行 0 g 無切断ジオメトリ（`grid_medium_asme`, 377,878 セル, $C_L = 0.16180, C_m = -0.00263$）とは別ジオメトリであるため直接混在比較しないこと。
- `0.4 mm`: $C_D = 0.02952, C_L = 0.13953, C_m = -0.00401$
- `0.8 mm`（採用値）: $C_D = 0.03123, C_L = 0.13685, C_m = -0.00476$（`0.4 mm` との差 $\Delta C_D = +0.00171$）
- `2.0 mm`（旧設定）: $C_D = 0.04275, C_L = 0.14913, C_m = -0.01035$（鈍頭バイアスにより $C_D$ が +36.9% 過大評価）

### 5.3 7 機体 21 ケース OpenFOAM 再校正（低 AR 拡張込み）(`docs/data/openfoam_calibration_report.json`, `config/cfd_calibration.json`)
- 既存 5 機体 15 ケース（旧バラスト・旧エレボンジオメトリ仕様で生成し、各ケースに対応ジオメトリの VLM 値を保持）に、現行 80g/m² 無バラスト無切断 Tier-0 適合の低アスペクト比 2 機体（`cal_low_ar_dart_070`: $\text{AR}=0.703$, `cal_low_ar_dart_080`: $\text{AR}=0.796$）× 3 条件（計 6 ケース）の Live OpenFOAM v1912 実行結果を追加し、計 **7 機体 21 ケース**で再校正を実施した（旧ジオメトリ 15 ケースと現行無切断 0 g ジオメトリ 6 ケースの混在データセットである点を明示する；`skipped_unconverged_count = 0`, `end_time = 250`, `refit_mode = live_low_ar_expansion_21case_refit`）。
- 3D VLM 自体の低 AR ダウンウォッシュ二重減衰を防ぐため `low_ar_cl_alpha_blend = 0.0`・MAP 正則化 `reg_weight = 0.10` を採用し、全 4 パラメータの境界張り付き（`active_bound_count = 0`）を完全に解消。
- 校正前（Raw VLM）→ 校正後（21 ケース学習・現行既定 **7-fold Leave-One-Airframe-Out (LOAO) CV**, `milcy/cfd/calibration.py` 既定 `k_folds=None`）：
  - $C_L$ RMSE: `0.0185` → **`0.0125`**（7-fold LOAO CV: `0.0126`）
  - $C_D$ RMSE: `0.0174` → **`0.0039`**（7-fold LOAO CV: `0.0038`）
  - $C_m$ RMSE: `0.0040` → **`0.0042`**（7-fold LOAO CV: `0.0045`）
  - $L/D$ Spearman $\rho$: `0.818` → **`0.858`**（7-fold LOAO CV: **`0.818`**；なお旧スナップショット `openfoam_calibration_report.json` (`72168f0`) には旧 5-fold 時の `0.871` が記録されている）
  - $C_m$ 符号一致率: `76.2%` → **`76.2%`**（ホールドアウトでは `100.0%`）
- **校正の主効果と統計的限界**: 7-fold LOAO CV において校正が明確に効いているのは $C_D$ の絶対バイアス除去（RMSE `0.0174 → 0.0038`）と $C_L$ 誤差低減（`0.0185 → 0.0126`）による非物理的滑空距離の抑制である。一方、未見機体に対する $L/D$ 順位相関は `0.818 → 0.818`（改善ゼロ、95% CI `[-0.0499, +0.2335]` が 0 を跨ぐ）、$C_m$ RMSE は `0.00400 → 0.00455`（旧 5-fold CV スナップショットでは `0.00454`）へ悪化（Wilcoxon $p = 0.375$, $\text{SNR} = -0.13 < 1.0$）しており、$C_m$ 校正および順位改善の統計的有意性は未達である。また機首積層厚み抗力項 `cd0_thick = 0.20 * max(0, (nose_thickness_m - 0.0020) / c_ref)` の係数 `0.20` は 4 パラメータ最適化外の固定経験定数である。
- **未見機体ホールドアウト検証（`leave_one_airframe_out_holdout`, `cal_dart_narrow_no_winglet`, $N=3$）の全 5 指標**:
  - `cl_rmse = 0.0115`、`cd_rmse = 0.0043`、`cm_rmse = 0.0021`、`ld_spearman_rho = 0.500`、`cm_sign_agreement = 100.0%`。
- **アスペクト比カバレッジと外挿範囲**: 低 AR 2 機体の追加により校正データの実測 AR 範囲は `[0.995, 1.181]` から **`[0.703, 1.181]`** へと拡張され、縦置き A4 到達可能範囲 `[0.632, 1.210]` の大半をカバーした（統一 SSOT 後の MAP-Elites 探索範囲は `[0.62, 1.25]` であり、旧探索範囲 `[0.75, 1.85]` の高 AR 側 `[1.21, 1.85]` で生じていた外挿リスクを大幅に低減している）。
- 同定パラメータ: `polhamus_kv = 1.1696`、`cd0_form_offset = 0.0113`、`oswald_efficiency_cap = 0.5861`、`x_ac_shift_c = +0.0061`。
- **交差検証と外挿限界（Honest Disclosure）**: `fit_parsimonious_cfd_calibration` の既定交差検証は Leave-One-Airframe-Out（LOAO、7 機体で 7-fold Group CV）である。一方、低 AR 領域全体をホールドアウトする Leave-Regime-Out 検証では $C_m$ 符号一致率が **50%**（3/6 符号反転）、$C_m$ RMSE が `+64%`（`0.00820`）へ悪化するため、未学習の AR 領域・形状レジームへの外挿時には $C_m$ バイアスに注意を要する。

### 5.4 多シード基準ベンチマーク (`docs/data/paper_benchmarks.json`, `docs/data/paper_benchmarks.md`)
21 ケース再校正後の `config/cfd_calibration.json`（`1.3-openfoam-4param-map`）、`cd0` 3 成分不変量・C99 6DoF 高速化・MCTS 多様化・サロゲート適応スケール・`stability_range` 純 A4 再較正適用後（コミット `1082502`）の純粋 A4 80g/m²・無バラスト・厳格無切断 4-Valent ガセット物理上で実行した **10 シード（42–51）・150 反復・`duration_s = 6.0`・`grid_ranges = [[0.14, 0.24], [0.02, 0.28], [0.62, 1.25]]`（旧 `[0.10, 0.65]`・`[0.75, 1.85]` から更新）** の多シード比較・アブレーション実測結果（MAP-Elites 系 4 変種は物理評価予算 `153.0 ± 0.0` に厳密統一、`random_search` は Tier-0 棄却により `151.4 ± 1.2`）:

| Variant | Evals (mean) | Best Score (mean ± std; med / IQR) | QD Score (mean ± std; med / IQR) | Coverage | Stage 4 Robustness (mean ± std; med / IQR) | Holm-adjusted MW $p$ vs `full_milcy` (Best / QD / Rob) | Cliff's $\delta$ vs `full_milcy` (Best / QD / Rob) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `full_milcy` | 153.0 | **0.791 ± 0.019** (0.796 / 0.019) | **7.028 ± 1.275** (6.503 / 1.854) | 0.052 | 0.538 ± 0.093 (0.540 / 0.051) | - | - |
| `no_surrogate` | 153.0 | 0.776 ± 0.043 (0.767 / 0.035) | 7.627 ± 1.312 (7.426 / 2.135) | 0.063 | 0.486 ± 0.123 (0.439 / 0.119) | 0.6810 / 1.0000 / 1.0000 | +0.480 / -0.320 / +0.320 |
| `no_perturbation` | 153.0 | 0.784 ± 0.013 (0.784 / 0.012) | 6.565 ± 0.998 (6.273 / 0.779) | 0.050 | 0.501 ± 0.057 (0.488 / 0.086) | 1.0000 / 1.0000 / 1.0000 | +0.280 / +0.180 / +0.240 |
| `no_mcts` | 153.0 | 0.798 ± 0.061 (0.795 / 0.031) | 8.107 ± 1.849 (7.967 / 2.563) | 0.069 | 0.568 ± 0.128 (0.531 / 0.235) | 1.0000 / 0.6810 / 1.0000 | -0.080 / -0.480 / -0.040 |
| `random_search` | 151.4 | 0.699 ± 0.074 (0.684 / 0.042) | 3.542 ± 0.543 (3.620 / 0.687) | 0.068 | 0.665 ± 0.083 (0.665 / 0.156) | 0.0728 / **0.0022** / **0.0397** | +0.720 / **+1.000** / **-0.780** |

- **手設計参照ベースライン（Tier-0 適合, 80g/m²・無バラスト・無切断, コミット `1082502` 実測）**:
  - `ref_classic_dart`: Composite `0.2502`（Low `5.07 m` / Mid `8.72 m`, Stage 4 Robustness `0.5310`）
  - `ref_balanced_glider`: Composite `0.6282`（Low `9.02 m` / Mid `14.81 m`, Stage 4 Robustness `0.2880`）
  - `ref_wide_glider`: Composite `0.6237`（Low `9.24 m` / Mid `15.69 m`, Stage 4 Robustness `0.2403`）
- **統計的解釈と誠実なネガティブ／トレードオフ結果の開示**:
  - `stability_range` を純 A4 到達域 `[0.02, 0.28]` へ再較正した結果、`full_milcy` の QD Score は `4.465 → 7.028`（Coverage `0.032 → 0.052`）へ向上し、`random_search` に対して QD Score で Holm 補正後も強い統計的有意差（`7.028` vs `3.542`, Holm $p = 0.0022$, Cliff's $\delta = +1.000$）を達成した。Best Score でも大効果量（`0.791` vs `0.699`, 未補正 MW $p = 0.0073$, Holm $p = 0.0728$, $\delta = +0.720$）で手設計最良機 `ref_balanced_glider`（`0.6282`）を大きく上回る。
  - 一方、Stage 4 Robustness では `random_search`（`0.665`）が `full_milcy`（`0.538`）を有意に上回った（Holm $p = 0.0397$, $\delta = -0.780$）。これは Stage 2 高滑空比へ最適化した低静安定余裕（近中立）エリートが、低スコア・高安定なランダム機より Dryden 乱流・CG シフト外乱に敏感であるという **飛行性能 vs 外乱頑健性のパレート・トレードオフ** を示している。
  - 3 アブレーション（`no_surrogate`, `no_perturbation`, `no_mcts`）はいずれの指標でも Holm 補正後に統計的有意差未達である。`full_milcy` は `no_perturbation` に対し Best/QD/Robustness の全 3 指標で正の効果量（$\delta = +0.280 / +0.180 / +0.240$）、`no_surrogate` に対し Best/Robustness で正の効果量（$\delta = +0.480 / +0.320$）を示した一方、150 反復の短予算では `no_mcts` が QD/Robustness 平均で `full_milcy` を上回っており、短予算ではランダム播種＋MAP-Elites で十分である点（MCTS/サロゲートの損益分岐点はより高予算側にある点）を誠実に報告する。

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
  - **単調性・静安定勾配の一致と点別 $C_m$ 符号の限界**: 両機体とも $4^\circ \to 8^\circ$ で $C_L$ は単調増加（`cl_monotonic_agree = true`）、ピッチングモーメント勾配 $\Delta C_m / \Delta \alpha < 0$（静安定方向）も CFD・VLM ともに 2/2 機体で符号一致（`cm_slope_sign_agree = true`）し、`ref_classic_dart`（$\Delta C_m = -0.0113$）が `ref_balanced_glider`（$\Delta C_m = -0.0023$）より強い静安定性を持つ序列も再現された。一方で、旧スナップショット（`558f839`）時点の **点別 $C_m$ 符号一致率は 4 ケース中 2 ケース（50%）** にとどまり、`ref_balanced_glider` では CFD が負（$-0.0076, -0.0099$）であるのに対し VLM が正（$+0.0015, +0.0011$）へ反転している（なお最新 HEAD 校正・VLM 側での再評価では `rmse_cm = 0.0088`・点別 $C_m$ 符号一致率 `3/4 = 75%` へ改善；高解像度 $y^+ \lesssim 1$ メッシュでの全面再検証は今後の課題）。
- **解像度・$y^+$ に関する誠実な制約開示（VM-Constrained Mesh Caveat）**:
  - 本スポット検証は VM 計算資源制約（2 コア / 6.6 GiB RAM / 3.9 GiB `/tmp`）下で `block_res = (32, 22, 22)`・`surf_levels = (4, 5)`・`n_layers = 6`（約 5.1 万〜5.2 万セル）の粗〜中解像度メッシュにより実行している。
  - 壁面 $y^+$ は平均 `23.3–24.7`・最大 `48.3–49.7` であり、`kOmegaSSTLM` 遷移モデルの厳密な壁面解像要件（$y^+ \lesssim 1$）を大きく超過している（特に $\alpha = 4^\circ$ での CFD $C_D$ 低下と VLM $C_D$ との乖離には粗格子・高 $y^+$ による摩擦抗力過小評価が寄与し得る）。したがって本データは精密な壁面解像ベンチマークではなく、新 80g/m²・無切断 4-Valent 機体に対する方向性・静安定符号の実機スポット検証として位置付ける（精密な $y^+ \lesssim 1$ / GCI / `pimpleFoam` 検証には `tools/run_openfoam_vv_suite.py` を多コア計算機上で実行すること）。

### 5.6 VLM パネル格子収束スイープ (`docs/data/vlm_grid_convergence.json`)
`tools/run_vlm_grid_convergence.py`（`evaluate_attached_aero` SSOT 統一、13 機体 × 6 格子 `8x4`〜`24x12`、Stage 2 既定 `10x5` 込み）による `24x12` 基準の Spearman 順位相関 $\rho$ 実測値:

| VLM 格子 | `distance_m` $\rho$ | `robustness` $\rho$ | $C_L$ $\rho$ | $C_D$ $\rho$ | $C_m$ $\rho$ | `SM` $\rho$ | 位置付け |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `8x4` | 0.9505 | 0.6923 | 0.9945 | 0.9890 | 0.9176 | 0.8571 | 粗探索下限 |
| `10x5` | 0.9176 | 0.9341 | 0.9451 | 0.9835 | 0.9780 | 0.9890 | Stage 2 既定 |
| `12x6` | 0.9451 | 0.9560 | 0.9835 | 0.9451 | 0.9505 | 0.9121 | Stage 2.5 / 校正既定 |
| `16x8` | 0.9341 | 0.9011 | 0.9945 | 0.9890 | 0.9835 | 0.9780 | 中高解像度 |
| `20x10` | **0.9560** | **0.9780** | **1.0000** | **0.9890** | **1.0000** | 0.9396 | $\rho \ge 0.95$ 達成最小格子 |
| `24x12` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 参照最高解像度 |

- **近中立機体における $C_{m_\alpha}$ 格子感度**: 恒等式 $C_{m_\alpha} = -\mathrm{SM}\cdot C_{L_\alpha}$ より、空力中心の離散化誤差 $\Delta x_{\text{ac}}$ に対する相対誤差は $\Delta C_{m_\alpha}/C_{m_\alpha} = \Delta x_{\text{ac}}/(\mathrm{SM}\cdot c)$ となる。純粋 A4 0g バラスト機体は $\mathrm{SM} \approx 0.015\text{--}0.03$ と近中立であるため、パネル解像度変化による $\sim 1\%c$ の $\Delta x_{\text{ac}}$ が複合スコアへ大きく波及し得る。飛行距離・ロバスト性の両方で $\rho \ge 0.95$ を安定達成する最小格子は **`20x10`** であり、Stage 2 (`10x5`) / Stage 2.5 (`12x6`) の高速スクリーニング後に上位候補を高解像度検証する多忠実度運用が推奨される。
