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
4. **4価頂点ガセットによる無切断剛体エレボン折曲（`BILL-009` / `TO-01 Option B` 採択設計）**
   - 無尾翼紙飛行機の縦トリム（$C_{m_0} > 0$）を実現する後縁エレボンについて、従来の `ISS-102` 隔離設計（`allow_elevon_slit=True` による剛体スリット近似）を廃止し、`milcy/origami/genome.py`（`_apply_rigid_4valent_gusset`）では直線折り目のみの4価頂点剛体ガセット折曲としてモデル化しています。斜めヒンジ（$V_4 \to A$ または $V_4 \to P_3$）と等長ガセット三角形（$w = \|\Delta\mathbf{p}\|^2 / (2\,\Delta\mathbf{p}\cdot\hat{\mathbf{e}})$）により、**伸縮 `0.000 mm`・面積誤差 `0.000 mm²`・境界ギャップ `0.000 mm`（完全無切断）** で折り紙展開図（`tools/generate_printable_a4.py` Page 1 / 1-B）と 3D メッシュが厳密一致します。一方、ガセット長 $w$ がウィングレット／胴体後縁長を超える浅いウィングレット角等では `_gusset_out_of_bounds` として Tier 0 で物理拒否される境界制約があります。
5. **CFD 用 STL の重畳閉角柱エンベロープ（`ISS-105 Part B` 隔離トレードオフ）**
   - `milcy/cfd/stl_export.py` は `snappyHexMesh` の外部流体レイキャスト向けに各折紙面を独立した薄肉閉角柱として押し出し重畳させる意図的設計（`fold_count=4` で 35 独立シェル・166 重畳ペア）であり、単一水密 CSG 多様体ではありません。この非多様体トポロジーが境界層プリズム層生成の制約（Fine 格子でも $y^+_{\max} = 26.82$、$C_m$ の格子依存性 `27.81%`）の一因になり得る点を Limitations として明記し、単一 CSG 多様体化＋$y^+ \le 1$ 細分化を次期 CFD 課題として位置づけてください。
6. **縦向き A4 非切断折り紙文法の到達可能アスペクト比領域（`ISS-404` 隔離トレードオフ）**
   - 縦向き A4 用紙（$W/H = 210/297 = 0.707$）を切断せずキール・ノーズを折る現行パラメトリック文法（`ParametricOrigamiConfig`）の到達可能アスペクト比は **`[0.632, 1.210]`** に幾何学的に上限拘束されます。`AR > 1.25` の高アスペクト比グライダー探索には横向き A4 文法等の v2 文法拡張が必要です。

## 2. CFD 数値検証（Verification）チェックリスト

OpenFOAM 校正（`tools/calibrate_from_openfoam.py`）およびエリート機体スポット監査（`tools/verify_elites_with_cfd.py`）を論文へ掲載する際は、以下を記録・添付してください。

- **SSOT パリティ**: `tools/calibrate_from_openfoam.py` は各機体の `vlm_x_ac_rel`（$\mathrm{d}C_m/\mathrm{d}C_L$）を算出し、`CFDCalibrationPoint` へ渡すことで 6DoF と同一の `cm_vortex` 腕長を使用します。
- **収束ゲート**: `parse_openfoam_force_coeffs` の `converged == 1.0`（末尾 25% 区間の標準偏差 $\sigma_{C_D} < 0.015$, $\sigma_{C_L} < 0.03$）を満たすケースのみ校正に採用します。
- **薄肉 STL と厚み感度**: 既定 STL 厚みは `0.0008 m`（`0.8 mm`）。論文では `0.4 mm / 0.8 mm / 2.0 mm` 等の厚み感度解析を付録へ記載してください。
- **格子収束性（GCI）と $y^+$ の正直開示**: `kOmegaSSTLM`（Langtry-Menter $\gamma\text{-}\tilde{Re}_{\theta t}$）遷移モデルの理想要件は壁面 $y^+ \lesssim 1$ です。従来の $\alpha=6^\circ$ 格子研究に加え、追加の $\alpha=12^\circ$ Phase B 3 格子結果、GCI の仮定、`simpleFoam` / `pimpleFoam` の短時間比較、および `checkMesh` の失敗を併記してください。係数履歴の収束をメッシュ品質や物理モデルの妥当性と同一視せず、すべての未達・失敗・未収束を明示してください。
- **パラメータ識別性**: `fit_parsimonious_cfd_calibration` が返す `active_bound_count == 0` であること、および全機体グループ交差検証（`cv_cl_rmse`, `cv_cd_rmse`, `cv_cm_rmse`, `cv_ld_spearman_rho`）と未見機体ホールドアウト全 5 指標を報告してください。

## 3. 多シード比較・アブレーション実験の再現

```bash
python tools/run_paper_benchmarks.py \
  --seeds 42,43,44,45,46,47,48,49,50,51 \
  --iterations 60 \
  --duration-s 6.0 \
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

### 5.1 従来の $\alpha=6^\circ$ 格子収束性（GCI）・壁面 $y^+$ (`docs/data/cfd_vv_report.json`)
以下は従来の $\alpha=6^\circ$ 検証結果です。後段の Phase B 報告は異なる格子・実行条件による別ランとして併記します。代表機体 `cal_balanced_ballast12`（$U = 8.0\text{ m/s}, \alpha = 6^\circ, t = 0.8\text{ mm}$, `kOmegaSSTLM`）:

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
- **ASME V&V 20-2009 / Roache GCI 手順上の制約（Limitations）**:
  - 細・中格子比 $r_{21} = 1.1508$ は ASME V&V 20 推奨下限（$r \ge 1.3$）を下回っています。記載した `gci_fine_pct` は観測収束次数 $p_{\text{obs}}$ ではなく仮定形式次数 $p = 2.0$・安全率 $F_s = 1.25$ による便宜的近似であり、$C_D$ は振動収束（$R = -0.0688 < 0$）、$C_L$/$C_m$ は $r_{21} = 1.1508$ の小ささから Celik (2008) 方程式に正の $p_{\text{obs}}$ 解を持ちません。
  - Fine 格子でも **`yplus_avg = 3.84`, `yplus_max = 26.82`** であり、`kOmegaSSTLM` 遷移モデルの理想要件 $y^+ \lesssim 1$ を満たしていません（バッファ層〜壁関数域）。低 $Re_c \sim 1.3 \times 10^5$ の層流剥離泡・遷移領域における $y^+$ 未達（および重畳 STL トポロジーによるプリズム層制約）が $C_m$ の大きな格子依存性（`27.81%`）の主要因であるため、最終投稿前には $r_{21} \ge 1.3$・$y^+ \le 1$ への境界層プリズム細分化が必要です。
- **壁面 $y^+$ 細分化感度確認（`grid_yplus_refined`, `ISS-506`）**: 表面細分化 `(6 7)`・`featureAngle 120`・`minThickness 5e-6`・14 層（`1,120,378` セル、層被覆率 `65.6%` / 平均 `5.88` 層）により、`yplus_max` は `26.82 → 21.08`（`-21.4%`）、`yplus_min` は `0.00874` まで低減したが、重畳マルチシェル STL 上で約 34% の面が層崩壊するため `yplus_avg = 4.485` に留まった。`grid_fine` との感度差は $\Delta C_D = -0.00019$（`-0.6%`）、$\Delta C_L = +0.00793$、$\Delta C_m = -0.00378$ であり、$C_m$ の境界層メッシュ感度が定量的に裏付けられた。
- **ASME V&V 20 準拠 3 格子 GCI（OpenFOAM-v2512, 4 MPI ranks, `gci_asme_summary`）**: 格子比 $r_{32} = 1.7939 \ge 1.3$・$r_{21} = 1.6247 \ge 1.3$ を満たす 3 格子（Coarse `61,749` → Medium `356,452` → Fine `1,528,654` セル、`yplus_max` は `47.80 → 28.40 → 17.60` へ低減）を実計算した結果、$C_L$ は振動収束（`0.15523 → 0.13723 → 0.15018`, $R = -0.719$, $F_s = 3.0$, $\text{GCI}_{\text{fine}}$ = `15.78%`）、$C_D$ は発散型（`0.02921 → 0.03097 → 0.03362`, $R = +1.508$, $F_s = 3.0$, $\text{GCI}_{\text{fine}}$ = `14.42%`）、$C_m$ は振動収束（`-0.01112 → -0.00475 → -0.01038`, $R = -0.884$, $F_s = 3.0$, $\text{GCI}_{\text{fine}}$ = `99.27%`）となり、観測次数 $p_{\text{obs}}$ は得られなかった（全 3 格子および $\alpha = 12^\circ$ 格子で `checkMesh mesh_ok=false`）。重畳マルチシェル STL 上の非多様体境界層崩れが非単調応答の主因であり、**完全漸近収束および $y^+ \le 1$ 達成には単一水密 CSG STL 化（v2 課題）が必要**である。
- **高迎え角 $\alpha = 12^\circ$ 定常 `simpleFoam` vs 非定常ウォームスタート `pimpleFoam` 比較（OpenFOAM-v2512, 4 MPI ranks, `a12_steady_vv` vs `a12_pimple_unsteady`）**: 同一 320,268 セル格子で `endTime = 0.20s`（後半 647 サンプル平均）を実行した結果、$C_L$ `0.35155` vs **`0.35254`**（`+0.28%`, `std = 3.1e-5`）、$C_D$ `0.08693` vs **`0.08711`**（`+0.20%`, `std = 5.8e-6`）、$C_m$ `-0.03126` vs **`-0.03157`**（`+1.00%`）と全係数で `<= 1.0%` 以内に近接した。ただし同じ格子は `checkMesh mesh_ok=false` であり、この短時間比較だけで定常 RANS 校正の妥当性が実証されたとは言えない（なお `run_context.limitations` として、`pimple` の `yPlus` は `0.186937 s` 保存場基準であり、`kOmegaSSTLM` 遷移モデルの非致命的 $\lambda$ 反復上限警告が `1,359` 件ログ出力された後に `End` 到達した事実を正直に開示する）。

### 5.2 ISS-M03 Phase B: 別ランの $\alpha=12^\\circ$ 3 格子検証・非定常比較 (`docs/data/cfd_vv_phase_b_report.json`)

代表機体 `cal_balanced_ballast12`（$U=8\text{ m/s}$、`kOmegaSSTLM`、OpenFOAM-v2512）。この報告は前節に記載した既存3格子GCI（Fine 1,528,654セル）および0.20 s PIMPLE比較（320,268セル）とは異なる実行条件の独立ランです。レポートの provenance にある生成元コミットは `f14fe5c` で、最新リモート変更後に再実行した結果ではありません。

| 格子 | 解像度 | セル数 | $y^+_{avg}/y^+_{max}$ | $C_L$ | $C_D$ | $C_{m,pitch}$ | `checkMesh` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Coarse | `32×22×22` | 52,801 | 22.29 / 49.62 | 0.35897 | 0.08900 | -0.03565 | 2 checks failed |
| Medium | `48×32×32` | 324,570 | 5.03 / 30.05 | 0.35128 | 0.08692 | -0.03131 | 2 checks failed |
| Fine | `66×44×44` | 1,699,780 | 5.08 / 18.48 | 0.35403 | 0.08704 | -0.03324 | 3 checks failed |

- 格子比 $r_{21}=1.7366$, $r_{32}=1.8318$ はいずれも1.3以上ですが、$C_L$, $C_D$, $C_{m,pitch}$ はすべて振動収束で、$p_{obs}$ は算出できません。報告された Fine GCI（$C_L$ 1.153%, $C_D$ 0.2116%, $C_{m,pitch}$ 8.6417%）は仮定 $p=2$, $F_s=3$ による値であり、漸近収束の証明ではありません。
- `checkMesh` は3格子すべて失敗しました。Coarse は小 determinant セル699個・concave cells 3,027個、Medium はそれぞれ2,867個・21,169個、Fine は最大 skewness 4.2781（高 skew face 1面）、小 determinant セル1,411個・concave cells 104,369個で、失敗チェック数は2/2/3です。Fineでも $y^+_{avg}=5.08$, $y^+_{max}=18.48$ であり、遷移モデルの理想値 $y^+\le1$ を満たしません。係数履歴の `converged=1` はメッシュ品質合格を意味しません。
- 同じMedium格子の `simpleFoam` は $(C_L,C_D,C_{m,pitch})=(0.351284,0.086920,-0.031314)$、`pimpleFoam` は $(0.352472,0.087122,-0.031703)$ でした。PIMPLEは要求0.5 sに対し0.500063 s、最大 $Co=5$、1,611サンプル、8 MPI ranks。これは短時間の近接比較にとどまり、長時間・統計的非定常検証ではありません。Medium格子も `checkMesh mesh_ok=false`（2件失敗）です。

### 5.3 STL 厚み感度解析 (`docs/data/cfd_vv_report.json`)
- `0.4 mm`: $C_D = 0.02952, C_L = 0.13953, C_m = -0.00401$
- `0.8 mm`（採用値）: $C_D = 0.03123, C_L = 0.13685, C_m = -0.00476$（`0.4 mm` との差 $\Delta C_D = +0.0017$）
- `2.0 mm`（旧設定）: $C_D = 0.04275, C_L = 0.14913, C_m = -0.01035$（鈍頭バイアスにより $C_D$ が +37% 過大評価）

### 5.4 7 機体 21 ケース OpenFOAM 再校正（低 AR 帯拡張・無次元 `core_eps` VLM 同期済: `docs/data/openfoam_calibration_report.json`, `config/cfd_calibration.json`）
- 全 21 ケース完全収束（`skipped_unconverged_count = 0`）。`ISS-104` 幾何変化 2 機体 6 ケースの生 CFD 再計算（`ISS-504`）と縦向き A4 低 AR 2 機体 6 ケース（`cal_low_ar_dart_070`: AR `0.704`、`cal_low_ar_dart_080`: AR `0.796`, `ISS-506`）を統合し、実測 AR レンジ `[0.704, 1.181]` に対して無次元スケール不変 `core_eps` 導入後の現行 HEAD VLM と完全同期済み（`low_ar_cl_alpha_blend = 0.0`, MAP 正則化 `reg_weight = 0.10`, `active_bound_count = 0`）。
- 校正前（Raw HEAD VLM, 21 ケース）→ 校正後（`ISS-509` 統合後・全 21 ケース最新値）:
  - $C_L$ RMSE: `0.0198` → **`0.0109`**（7-fold LOO-CV: `0.0110`）
  - $C_D$ RMSE: `0.0174` → **`0.0042`**（7-fold LOO-CV: `0.0045`）
  - $C_m$ RMSE: `0.0037` → **`0.0037`**（7-fold LOO-CV: `0.0041`）
  - $L/D$ Spearman $\rho$: `0.930` → **`0.952`**（7-fold LOO-CV: `0.949`）
  - $C_m$ 符号一致率: `66.7%` → **`66.7%`**（追加した低 AR 2 機体の $\alpha = 4^\circ$ トリム近傍 $|C_m| \approx 0.001$ における微小符号反転を含む正直開示）
  - 未見機体ホールドアウト（`cal_dart_narrow_no_winglet`, 3 点）: $C_L$ RMSE **`0.0239`**, $C_D$ RMSE **`0.0055`**, $C_m$ RMSE **`0.0028`**, $C_m$ 符号一致率 **`100.0%`**, $L/D$ Spearman $\rho = 0.500$
- 同定パラメータ: `polhamus_kv = 1.219`、`cd0_form_offset = 0.0121`、`oswald_efficiency_cap = 0.582`、`x_ac_shift_c = +0.0030`（`active_bound_count = 0`）。
- **残存する CFD・実験上の Limitations**: OpenFOAM 数値検証 4 課題（`yplus` 112 万セル細分化、低 AR 21 ケース拡張、$\alpha = 12^\circ$ `pimpleFoam` 比較、153 万セル ASME V&V 20 3 格子 GCI）はすべて実計算完了済み。ただし、(1) 21 ケース校正（`docs/data/openfoam_calibration_report.json`）は **OpenFOAM v1912** で実行された一方、3 格子 ASME GCI・Phase B・`pimpleFoam` V&V（`cfd_vv_report.json` / `cfd_vv_phase_b_report.json`）は **OpenFOAM-v2512** で実行されており、ソルバーバージョンの混在が存在する。(2) 全 GCI 格子および $\alpha = 12^\circ$ 格子で `checkMesh mesh_ok=false`・$y^+ \gg 1$（Fine でも $y^+_{\max} = 17.60..26.82$）であり、完全漸近収束および $y^+ \le 1$ 達成には単一水密 CSG STL 化（v2 課題）が必要である。(3) **物理屋内飛行 Sim-to-Real 実測データは未取得（Simulation-only）** であり、実機検証は今後の課題である。

### 5.5 多シード基準ベンチマーク（10シード × 60反復、6 s: `docs/data/paper_benchmarks.json`, `docs/data/paper_benchmarks.md`）

`BILL-001`〜`BILL-010`（純粋A4 80g/m²・0gバラスト・4価頂点剛体ガセット無切断エレボン・厳密3D非貫通・有界空力弾性・着陸線形補間付き適応RK4 C99カーネル）統合後の実在制約コード上で、シード `42..51`、60反復、1ラン `6.0s`、探索行動空間 AR `[0.62, 1.25]` の条件で再実行した（生成元コミット: `9e574e5daf7b`）。参照手設計 3 機体の Composite Score は `ref_classic_dart=0.0385`, `ref_balanced_glider=0.5901`, `ref_wide_glider=0.2117`（すべて `valid=1`）である。

| Variant | Best Score | QD Score | Stage-4 robustness | Coverage | Phys. evals | Wall (s) | p_Holm (Best) | p_Holm_global (Best) | Cliff's d | A12 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `full_milcy` | 0.818 ± 0.105 | 5.155 ± 1.339 | 0.702 ± 0.035 | 0.048 | 73.3 | 1.68 | - | - | - | - |
| `no_surrogate` | 0.749 ± 0.106 | 4.445 ± 0.980 | 0.701 ± 0.040 | 0.048 | 72.9 | 1.68 | 0.6938 | 1.0000 | +0.370 | 0.685 |
| `no_mcts` | 0.808 ± 0.122 | 5.031 ± 1.422 | 0.654 ± 0.107 | 0.050 | 74.4 | 1.61 | 1.0000 | 1.0000 | +0.060 | 0.530 |
| `no_trim` | 0.773 ± 0.106 | 5.110 ± 1.337 | 0.713 ± 0.038 | 0.048 | 60.8 | 1.70 | 1.0000 | 1.0000 | +0.260 | 0.630 |
| `no_perturbation` | 0.765 ± 0.138 | 5.128 ± 1.562 | 0.690 ± 0.078 | 0.059 | 60.7 | 1.54 | 1.0000 | 1.0000 | +0.200 | 0.600 |
| `random_search` | 0.721 ± 0.093 | 4.644 ± 0.825 | 0.645 ± 0.116 | 0.056 | 73.3 | 1.72 | 0.3201 | 0.9603 | +0.500 | 0.750 |

- **誠実な統計解釈**: `full_milcy` は `Best Score`（`0.818` vs `random_search` `0.721`, 生 $p = 0.0640$, Cliff's $\delta = +0.500$, $\hat{A}_{12} = 0.750$）および `QD Score`（`5.155` vs `4.644`）で全変種中最高の平均値を示したが、5変種比較の Holm 補正（$p_{\text{Holm}} = 0.3201$）および全15比較横断のグローバル Holm 補正（$p_{\text{Holm,global}} = 0.9603$）では `p < 0.05` の統計的有意差には到達しなかった。
- 同様に `no_surrogate`（`QD Score` `5.155` vs `4.445`, 生 $p = 0.2413$, $p_{\text{Holm,qd}} = 1.0000$, $p_{\text{Holm,global}} = 1.0000$）、`no_mcts`、`no_trim`、`no_perturbation` との差も Holm 補正後は有意ではない（60反復・10シード・平均 73.3 物理評価の小規模予算条件における検出力制約を正直に開示する）。C99 厳密 RK4 カーネルにより 1 ランあたりの実行時間は約 `1.68 s` に維持されている。
