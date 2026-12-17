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
   - Stage 2 は無風水平射出（$6 / 10\text{ m/s}$, 高度 $1.5\text{ m}$）＋モデル摂動 3 ワーストケース（低速失速/抗力側 $\Delta C_{m0}=-0.005$、高速ズーム/トリム側 $\Delta C_{m0}=+0.005$ に左右対称ロール・ヨートリム摂動 $\pm 0.0035 / \pm 0.0009$・$\pm 4^\circ$ を組み合わせた 3 ケース、重み $w=0.25$ の CVaR/Minimax ゲート、`TO-004`）を用い、Dryden 乱流・射出ジッター・手折り非対称性・重心ズレは Stage 4（`milcy/eval/robustness.py`）で独立検証します。
   - SAIL 型 RBF/GP サロゲート（`milcy/search/surrogate.py`）は候補事前選別のみに使用し、アーカイブ登録は全件物理シミュレーション実測値のみで行います。
4. **確定済み数値・探索設計トレードオフ（Option A 固定）**
   - **VLM 微小面ガード（`TO-02`）**: `milcy/aero/vlm.py` の `3 mm` 絶対最小翼弦・ウィングレット下限を維持し、手折り不能な極小面（例: `0.5 mm`）の不要パネル化を防止します。
   - **失速後ブレンド・空力弾性ゲート（`TO-04`, `TO-05`）**: `milcy/aero/aero_model.py` の OpenFOAM 校正連動 Polhamus＋失速モデル、および `milcy/aero/aeroelastic.py` の一様 `EI`・`tip_ratio <= 0.60` ゲートを維持します。
   - **探索・評価契約（`TO-06`, `TO-07`, `TO-08`）**: 物理評価回数基準のベンチマーク予算・現行 `random_search` 比較・MAP-Elites の `eps` ヒステリシス（`milcy/search/grid.py`）を維持し、V&V 欠損時は全体停止せず `None`/`invalid` を明示返却する契約（`tools/run_openfoam_vv_suite.py`）を採用します。
   - **設計トレードオフ / v1 凍結判断の確定（#90, #104, #111）**: (1) #90: `RBFSurrogateModel` は小標本過適合（`N=40` LOO-CV で無制約 MLE が `l=0.20` へ縮退し $\rho: 0.648 \to 0.522$）を回避するため既定 `l=0.65` を維持しつつ有界 MLE（`tune_hyperparams=True`, `l \in [0.35, 2.50]`）と Stage 2 成分別 $C_{D0}(Re)$（`use_component_re_scaling=True`, 追加 VLM コスト 0）をオプトイン提供; (2) #104: `stability_range` を実到達域 `[0.00, 0.30]` へ再校正（27 機スイープで 6/6 ビン占有・OOB 0.0%・最大ビン集中率 55.6% → 22.2%）し、Stage 4 は `TO-09` Option A 既定維持のうえ `apply_stiffness_penalty=True` / `speed_specific_flex=True` をオプトイン提供; (3) #111: Origami v2 厳格制約（Gallivan 実フラップ長分母・`max_layers <= 20`・`detect_hinge_layer_penetrations` / `_TIER0_LAYER_ALPHA=0.30` 統合）を `strict_v2=True` として実装し、v1 既定互換を保持。

5. **計算折紙制約の適用範囲（川崎・前川定理、3D 層順序解決、および経験閾値根拠）**
   - **川崎の定理・前川の定理の適用範囲（`milcy/origami/compiler.py`）**: `check_vertex_kawasaki_maekawa()`（既定許容誤差 `angle_tol_deg = 1.5°`）は、単一の内部平坦折り頂点における**局所平坦折り可能性（local flat-foldability）**の必要十分条件（交互セクタ角和 $= 180^\circ$ および $|M - V| = 2$）を検証する。しかし、これは紙飛行機が完成状態でとる **3D 非平坦展開状態**（主翼開角・上反角・ウィングレット角などの有限二面角）や、複数折り線・積層フラップ間の**大域的自己貫通防止（global flat-foldability / layer ordering）**を保証するものではない。
   - **3D 層順序解決アルゴリズム（`milcy/origami/domain.py`）との役割分担**: `compiler.py` が展開図レベルの頂点局所平坦折り条件と有限紙厚の最小折り返し長下限（Gallivan 拘束 `gallivan_min_fold_length_m()`）を事前検証し、`domain.py` が剛体ヒンジ木 `T_child = T_parent * Rot(crease_line, phi)` で 3D 折りたたみを構築した上で `assign_layers()` により共面・近接積層面（`PARALLEL_EPS = 0.995`, `MAX_LAYER_STACK_GAP_M = 0.015 m`）の大域的層順序を解決し、循環順序（`has_cycle`）および taco-tortilla 違反（`taco_tortilla_violations`）を検出する。さらに `milcy/origami/adapter.py` が `separated_polygons(..., alpha=_TIER0_LAYER_ALPHA)` による 3D 厳格自己貫通検出（`detect_strict_self_intersections` / `detect_penetrations`）および `strict_v2=True` 時の位相的ヒンジ層貫通検出（`detect_hinge_layer_penetrations`、Justin / Bern-Hayes 条件）と積層上限（`max_layers <= 20`）で Tier 0 適合性を最終判定する。
   - **経験閾値の設計根拠**:
     - `_TIER0_LAYER_ALPHA = 0.30`（`milcy/origami/adapter.py`）: `domain.py` の視覚用層間ピッチ `LAYER_PITCH_M = VISUAL_THICKNESS_M + LAYER_AIR_GAP_M`（空気隙間 `1.2e-4 m` を含む）に対して、物理紙厚近傍の実効分離係数 `0.30` で積層ポリゴンを法線方向に微小オフセットする設定である。`alpha = 0.0` では正規積層面同士の数値丸めによる偽陽性自己貫通が発生し、`alpha = 1.0` では視覚用空気隙間の過大化により隣接フラップの真の貫通見逃し（偽陰性）やヒンジ近傍の幾何歪みを招くため、両者のトレードオフとして `0.30` を選定した。
     - `angle_tol_deg = 1.5°`（`compiler.py`）: 4-valent ガセット展開の数値丸めおよび手折り製作公差（$\sim 1^\circ$）を吸収しつつ、明確な非平坦頂点を棄却する実務閾値である。
     - `max_layers <= 20`（`strict_v2`, `adapter.py`）: 80 g/m² A4 コピー用紙（公称厚み約 `0.10 mm`）で 20 層超（総厚 $\gtrsim 2\text{ mm}$）になると手折りでの鋭角クリース保持とスプリングバック制御が困難となる実機製作限界に基づき、Gallivan 拘束を補完する。
6. **地面効果（Ground Effect）の未モデル化と着地前挙動への影響評価**
   - **未モデル化の前提**: 現行 6DoF 飛行シミュレータ（`milcy/aero/flight_6dof.py`, `milcy/aero/flight_6dof_c99.py`）および 3D VLM（`milcy/aero/vlm.py`）は自由空間（無境界流体）を仮定しており、地面境界の鏡像渦（image vortex）による誘導抗力低減および実効揚力傾斜増加（地面効果）は未実装である。
   - **影響領域（$h/b < 1$）の幾何学的スケール**: 射出高度は $h_0 = 1.5\text{ m}$、純粋 A4 紙飛行機の代表的翼幅は $b \approx 0.14\text{--}0.17\text{ m}$（例: `ref_classic_dart` $b = 0.153\text{ m}$, `ref_balanced_glider` $b = 0.159\text{ m}$, `ref_wide_glider` $b = 0.147\text{ m}$）であり、射出時高度比は $h_0 / b \approx 9\text{--}11 \gg 1$ となる。したがって飛行軌道の大部分（$h > b \approx 0.16\text{ m}$）では自由空間近似が妥当であり、地面効果が顕在化する $h/b < 1$（$h \lesssim 0.15\text{--}0.17\text{ m}$）領域は、6DoF が `ground_skim_fraction`（高度 `< 0.15 m` の滞在率）として監視している着地直前区間とほぼ一致する。
   - **定性的・定量的影響の見積もり**: Wieselsberger / McCormick の古典的地面効果近似（誘導抗力比 $\phi = \frac{(16 h/b)^2}{1 + (16 h/b)^2}$）によれば、$h/b = 1.0$ での誘導抗力低減は約 `0.4%`（無視小）、$h/b = 0.5$（$h \approx 0.08\text{ m}$）で約 `1.5%`、$h/b = 0.25$（$h \approx 0.04\text{ m}$）で約 `5.9%`、$h/b = 0.10$（$h \approx 0.016\text{ m}$）で約 `28%` に達し、同時に実効揚力傾斜が数%〜十数%増加して機首下げモーメント変化を伴う。一方、参照 3 機体の現行 `ground_skim_fraction`（$h < 0.15\text{ m}$ 滞在率）は `2.2%–5.6%` にとどまり、さらに `deterministic_score`（`milcy/interfaces.py`）は `skim > 0.15` に対して指数減衰ペナルティ `exp(-3.0 * max(0.0, skim - 0.15))` を課すため、地面スレスレを長時間滑空する解は探索段階で抑制される。結果として、通常の滑空軌道における総飛距離の未モデル化バイアスは保守側（実機の方が着地直前のクッション効果でわずかに伸びる方向、概算 `+1%〜+3%`・数十 cm オーダー）に限定されるが、低角進入機体や §4 の実機 Sim-to-Real 検証における着地直前フレア挙動の系統差要因として明示する。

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
  --output-dir docs/data
```

`full_milcy` / `no_surrogate` / `no_perturbation` / `no_mcts` / `random_search` および定番手設計ベースライン 3 機体の平均・標準偏差・中央値・IQR・Mann-Whitney U 検定結果が `paper_benchmarks.json` および `paper_benchmarks.md` へ出力されます。

## 4. A4 実機 Sim-to-Real 検証プロトコル

`tools/prepare_field_test_kit.py --prepare`（内部で `tools/generate_printable_a4.py` を呼び出し）により出力した 1:1 原寸 A4 展開図（純粋 A4 標準コピー用紙 `80 g/m²`・繊維目縦目 `grain_angle_deg = 0°`・完全無バラスト `0.0 g`・無切断 4-Valent ガセット折り線 `gap = 0.000 mm`）を用い、以下の手順で実機検証を実施し、計測 CSV を `tools/prepare_field_test_kit.py --analyze` で集計してください。

1. **比較機体（最低 4 vs 4 設計＝8 機体、推奨 6 vs 6 以上）**: 従来の 3 vs 2 設計構成では両側 Mann-Whitney U 検定の数学的最小 $p$ 値が $2 / \binom{5}{2} = 0.2000 > 0.05$ となり $\alpha = 0.05$ の有意水準へ原理的に到達不能（試行単位のプールは擬似反復により偽陽性率が 55% 超へ膨張）であるため、有意差検定を行う本試験では最低 4 vs 4 設計（最小両側 $p = 0.0286$、推奨 6 vs 6 で最小 $p = 0.0022$）を採用する（`prepare_field_test_kit.py` の既定 5 機体構成はパイロット確認・順位相関チェック用として位置付ける）。
2. **投射条件**: 屋内無風環境（体育館等）、投射高さ $1.5\text{ m}$、水平投射（簡易ゴムカタパルトまたは一定初速ランチャー推奨）、各機体 $N \ge 10$ 回投射。複数初速（例: $6\text{ m/s}$ と $10\text{ m/s}$）を用いる場合は必ず速度層別解析を実施し、シンプソンのパラドックスによる相関反転を防止する。
3. **計測項目**: 滞空時間 $t_{\text{flight}}$ [s]、水平飛行距離 $D$ [m]、有効滑空比 $D / h_0$、墜落・ロール発散の有無。
4. **評価指標**: 各機体の設計単位集計（中央値・IQR・Q25・CVaR20）を用いた設計レベル両側 Mann-Whitney U 検定、速度層別 Spearman 順位相関係数 $\rho$、距離・滞空時間 MAE/RMSE、および速度スケーリング比（`tools/analyze_sim_to_real.py` / `tools/prepare_field_test_kit.py --analyze` で算出）。

## 5. 取得済み OpenFOAM V&V・再校正・多シード実測データ (`docs/data/`)

以下の実測データをリポジトリに固定済みです。

### 5.0 データ来歴（Provenance）一覧表と現行 HEAD との整合状態

本節（§5.1〜§5.5）に収録した実測データには、**現行 HEAD で有効な校正・最新 V&V データ**と、**過去コミット（または別環境・旧ジオメトリ）で生成された歴史的・再実行待ちデータ**が混在しています。論文執筆時に両者を混同しないよう、各データファイルの生成コミット・ソルバ版・現行 HEAD（`4d00952`、`f61aff1` VLM 束縛渦中点誘導除去および `dfd85bf` 21 ケース統一再校正反映後）との整合状態を以下に明示分離します。

| 節 | データファイル (`docs/data/`) | 生成元コミット / ツリー状態 | ソルバ / OpenFOAM 版 | ジオメトリ・校正仕様 | 現行 HEAD との整合状態・扱い |
| :--- | :--- | :--- | :--- | :--- | :--- |
| §5.1 | `cfd_vv_report.json` | 未記録（歴史的記録） | OpenFOAM v1912 (`kOmegaSSTLM`) | 現行 0 g 無切断（非 CSG STL） | **旧履歴**（非 CSG 151 万セル SIGFPE 記録；現行 CSG 水密版は §5.1.2） |
| §5.1.1 | `cfd_vv_phase_b_report.json` | `f14fe5c`（外部一時スクリプト） | OpenFOAM-v2512 (`kOmegaSSTLM`) | **旧ジオメトリ・旧重心仕様** | **旧履歴・別条件参考値**（現行 0 g 無切断と非同一；直接比較不可） |
| §5.1.2 | `cfd_vv_csg_report.json` | `d832899` | OpenFOAM v1912 (`kOmegaSSTLM`) | 現行 0 g 無切断 + CSG 水密 STL | **現行準拠**（物理ジオメトリ・CSG 水密仕様は現行 HEAD と同一） |
| §5.2 | `cfd_vv_report.json` (厚み感度) | 未記録（歴史的記録） | OpenFOAM v1912 (`kOmegaSSTLM`) | **旧仕様 `grid_medium`** | **旧履歴**（旧バラスト・旧エレボン形状；§5.1 現行格子と非同一） |
| §5.3 | `openfoam_calibration_report.json` / `config/cfd_calibration.json` | `7fc54cb` ベース → `dfd85bf` 反映 | OpenFOAM v1912 (`kOmegaSSTLM`) | 統一純粋 A4 21 ケース + プリズム層最適化 | **現行値（HEAD 一致）**（現行探索・評価の SSOT 校正ファイル） |
| §5.3.2 | `openfoam_iss87_strict_8cases.jsonl` | `54c9224` (Issue `#87` / PR `#165`) | OpenFOAM v1912 + OF-12 `foamPostProcess` | 純粋 A4 CSG 水密 + 等方 GCI / 補償領域 2x / Tu 4 水準 | **現行準拠**（数値不確かさ $u_{\text{num}}$・Tu 系統誤差バジェット根拠） |
| §5.3.2 | `openfoam_iss87_unsteady_and_cmq.json` | `03da309` (Issue `#87` / PR `#187`) | OpenFOAM v2606 (`pimpleFoam`, `kOmegaSST`, `wall-function`) | `pool_42_0404` 非定常失速ポーラー（$\alpha=14^\circ\text{--}24^\circ$）・実振幅 $2.0^\circ$ 強制ピッチ $C_{m_q}$ | **現行準拠**（VLM 適用限界 $\alpha<14^\circ$・$C_{m_q}+C_{m_{\dot{\alpha}}}=-0.3945$ 直接確認済み） |
| §5.3.4 | `openfoam_iss87_v2606_vv_summary.json` | `531055f` (Issue `#87` / `[4-5]`・`[7-2]`) | OpenFOAM v2606 (`kOmegaSSTLM`, Windows MS-MPI) | 単一バージョン 21 ケース校正 + V&V スイート（GCI / $y^+$ / `pimple` / `low_ar`）+ Zenodo ZIP 事前アーカイブ | **現行準拠**（v1912 校正 4 パラメータと `<=0.00043` で一致・`config/cfd_calibration.json` 維持確認済み） |
| §5.3.3 | `cfd_elite_audit_report.md` | `4e0ecfd` (Issue `#146` / `[5-1]`) | OpenFOAM (`kOmegaSSTLM`, 20 ケース) | `strict_v2` エリート 10 機 vs 対照 10 機（$U=8\text{ m/s}, \alpha=6^\circ$） | **現行準拠**（報酬ハッキング検定・L/D 過大評価なし確認済み） |
| §5.4 | `paper_benchmarks.json` / `paper_benchmarks.md` | **`4ec6839` (`git_dirty: false`)** | VLM + C99 6DoF（`polhamus=geometry` + `vlm_3d` + Kirchhoff 付加質量） | 純粋 A4 `strict_v2`・7 変種（10 シード × 150 評価・予算厳密一致） | **現行値（HEAD 一致）**（20 シード × 1,000 評価は §5.4.2 および `make paper-bench`） |
| §5.8 | `analytical_verification.json` | **`5ebdc84`** (PR `#188`) | VLM + C99 6DoF | AR=12 Helmbold 理論解照合・6DoF 平衡滑空解析解照合 | **現行値（HEAD 準拠）**（`tools/eval_analytical_verification.py`） |
| §5.8 | `failure_boundary_report.json` | **`5ebdc84`** (PR `#188`) | VLM + C99 6DoF + Elastica | 手折り公差（エレボン／上反角 $\sigma=0..5^\circ$）・湿度剛性低下スイープ | **現行値（HEAD 準拠）**（`tools/eval_failure_boundary.py`） |
| §5.8 | `compute_cost_benchmark.json` | **`9b67646`** | VLM + C99 6DoF | Stage 1〜4 中央値レイテンシ・OpenFOAM 比高速化倍率 | **現行準拠**（`tools/benchmark_compute_cost.py`） |
| §5.4 | `vlm_grid_convergence.json` | `098fe65` | VLM + C99 6DoF | 純粋 A4 SSOT（`f61aff1` 以前） | **旧履歴**（`f61aff1` 以前の離散化誤差スナップショット） |
| §5.5 | `cfd_80gsm_uncut_verification.json` | `558f839` | OpenFOAM v1912 (`kOmegaSSTLM`) | 現行 0 g 無切断・VM 制約粗格子（旧校正） | **旧履歴・要再検証**（最新校正・$y^+ \lesssim 1$ 再検証は Issue `#87` 管理下） |

- **現行値と旧履歴の運用ルール**: 論文の主結果として最新モデル性能を論じる際は、現行値（§5.3 `config/cfd_calibration.json`・§5.1.2 CSG 水密 V&V）と旧履歴（特に `eb1fc47` dirty tree 由来の §5.4 `paper_benchmarks.json`）の生成コミット差を明示し、異なるコミット・校正ファイル間で算出された Composite スコアを直接混在比較しないこと（§5.7 参照）。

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
  - $C_D$: Medium vs Fine 相対差 **3.5781%**（発散型 $R = 17.245 \ge 1$, ASME V&V 20-2009 により Richardson 外挿および $\text{GCI}_{\text{fine}}$ は定義不能 `null` / N/A）
  - $C_m$: Medium vs Fine 相対差 **37.1335%**（振動収束 $R = -0.1048$, $F_s = 3.0$, $\text{GCI}_{\text{fine}} = \mathbf{100.6516\%}$）。絶対差としては $|\Delta C_m| = 0.00156$（等価空力中心ズレ $|\Delta x_{\text{ac}}/c| \approx 0.96\%$）でありゼロ近傍分母により相対 GCI が増幅しているが、ピッチングモーメントの単調格子収束は未達である。
- **150 万セル超での失敗原因と実行可能最大解像度**:
  - `grid_fine_asme`（1,515,216 セル）は OOM ではなく、`snappyHexMesh` による薄肉 0.8 mm エッジ近傍への 14 層付加時に負体積セル 2 個（`min = -2.028734e-11`, `max non-orthogonality = 132.86°`, `Failed 9 mesh checks`）が発生し、`simpleFoam` rank 1 が iteration 10 で `SIGFPE`（exit 136）終了した（150 万セル級での単調収束解および厳密な全面 $y^+ \lesssim 1$ 解は未取得）。
  - 本 VM 環境（2 コア / 7.8 GiB RAM / 3.9 GiB `/tmp`）で収束完走した最大解像度は `grid_yplus_refined`（**1,155,538 セル**、`checkMesh`: `max non-orthogonality = 65.00°`、`max skewness = 19.07`、`yplus_min = 0.027`、`yplus_avg = 4.274`、`yplus_max = 39.127`）である。115 万セル超でも薄肉折り目・前縁エッジ近傍の層崩壊により平均 $y^+ = 4.27$・最大 $y^+ = 39.13$ が残存し、`kOmegaSSTLM` の厳密要件（$y^+ \lesssim 1$）は完全には満たされない。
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

#### 5.1.2 CSG 水密 STL による 123 万セル ASME 3 格子 GCI・長時間 `pimpleFoam` (`0.25 s`) 再検証 (`docs/data/cfd_vv_csg_report.json`)
`manifold3d` による単一水密 2-多様体 CSG 結合 STL（`csg_union = true, strict_csg = true, thickness_m = 0.8 mm`）を現行純粋 A4 80g/m²・無バラスト `cal_balanced_ballast12` に適用し、ASME V&V 20-2009 3 格子 GCI（$U = 8.0\text{ m/s}, \alpha = 6^\circ, \text{endTime} = 250$）および高迎え角 $\alpha = 12^\circ$ の `simpleFoam` vs 長時間 `pimpleFoam`（`endTime = 0.25 s`, 6.7 対流通過時間, `maxCo = 5.0`, 末尾 701 サンプル平均）を実行した。

| 格子 | 解像度 | セル数 | $y^+_{\text{avg}} / y^+_{\max}$ | $C_L$ | $C_D$ | $C_{m,\text{pitch}}$ | `checkMesh` (`max_skewness`) |
| :--- | :---: | ---: | :---: | ---: | ---: | ---: | :---: |
| Coarse | `36×24×24` | 61,787 | 23.54 / 51.45 | 0.10713 | 0.02259 | +0.01395 | `mesh_ok=false` (`2.79`) |
| Medium | `50×34×34` | 354,462 | 4.60 / 28.79 | 0.16245 | 0.03234 | +0.00106 | `mesh_ok=false` (`4.10`) |
| Fine | `68×46×46` | **1,228,672** | 6.52 / **19.86** | 0.15737 | 0.03388 | +0.00207 | `mesh_ok=false` (`4.35`, 負体積セル 0) |

- **負体積 SIGFPE の解消と $C_D$ 単調漸近収束の達成**: CSG 水密化により Fine 格子（1,228,672 セル）の負体積セルは 0 個（`Min volume = 3.53e-12`, `max non-orthogonality = 64.98°`）となり `simpleFoam` が収束完走した。格子精細化比は $r_{32} = 1.7902, r_{21} = 1.5134$（いずれも $\ge 1.3$）で、旧非 CSG 格子で発散していた **$C_D$ が単調収束（$R = 0.1587, p_{\text{obs}} = 2.898, F_s = 1.25, \text{GCI}_{\text{fine}} = \mathbf{2.4563\%}$, 外挿値 `0.034549`）**へ転換した。一方、$C_L$（振動収束 $R = -0.0918$, $\text{GCI}_{\text{fine}} = 7.5029\%$）および $C_m$（振動収束 $R = -0.0785$, $|\Delta C_m| = 0.00101$ のゼロ近傍増幅により $\text{GCI}_{\text{fine}} = 113.76\%$）は依然として振動型であり、`checkMesh` は 3 格子とも `mesh_ok = false`・$y^+_{\max} = 19.86 > 1$ が残存する点を誠実に開示する。
- **$\alpha = 12^\circ$ 定常 `simpleFoam` vs 長時間非定常 `pimpleFoam`（`0.25 s`, 314,128 セル, `5,238.7 s`）**:
  - 定常 `simpleFoam`: $C_L = 0.36610, C_D = 0.09190, C_m = -0.00529$（$y^+_{\text{avg}} = 5.00$）
  - 非定常 `pimpleFoam`（`0.25 s`, 末尾 50% 701 サンプル）: $C_L = 0.36720, C_D = 0.09225, C_m = -0.00524$（$\sigma_{C_L} = 7.0\times 10^{-6}, \sigma_{C_D} = 1.4\times 10^{-6}, \sigma_{C_m} = 2.1\times 10^{-7}$）
  - 差分（`pimple - steady`）: $\Delta C_L = +0.001101$, $\Delta C_D = +0.000350$, $\Delta C_m = +0.000054$（6.7 対流通過時間においても定常 RANS と密に整合）。

### 5.2 STL 厚み感度解析 (`docs/data/cfd_vv_report.json`)
- **ジオメトリ仕様に関する注記**: 本厚み感度解析（`0.4 / 0.8 / 2.0 mm`）は旧仕様（旧バラスト・旧エレボン）ジオメトリの `grid_medium`（321,619 セル, $C_L = 0.13685, C_m = -0.00476$）上で実施した値であり、§5.1 の現行 0 g 無切断ジオメトリ（`grid_medium_asme`, 377,878 セル, $C_L = 0.16180, C_m = -0.00263$）とは別ジオメトリであるため直接混在比較しないこと。
- `0.4 mm`: $C_D = 0.02952, C_L = 0.13953, C_m = -0.00401$
- `0.8 mm`（採用値）: $C_D = 0.03123, C_L = 0.13685, C_m = -0.00476$（`0.4 mm` との差 $\Delta C_D = +0.00171$）
- `2.0 mm`（旧設定）: $C_D = 0.04275, C_L = 0.14913, C_m = -0.01035$（鈍頭バイアスにより $C_D$ が +36.9% 過大評価）

### 5.3 7 機体 21 ケース 統一純粋 A4 OpenFOAM 再校正 (`docs/data/openfoam_calibration_report.json`, `config/cfd_calibration.json`)
- 全 **7 機体 × 3 条件（計 21 ケース）**を現行の純粋 A4 80g/m²・無バラスト（`nose_ballast_g = 0.0`）・厳格無切断 4-Valent ジオメトリおよび CSG 水密 STL（`csg_union = true`, `thickness_m = 0.8 mm`）に完全統一し、プリズム境界層最適化設定（`kOmegaSSTLM`, `surface_refinement_level = 6`, `n_surface_layers = 8`, `firstLayerThickness = 20 µm`, `expansionRatio = 1.25`, `featureAngle = 130`, `maxBoundarySkewness = 3.8`, `end_time = 200`）で全 21 ケースを再実行・再校正した（旧ジオメトリ 15 ケースと現行 6 ケースの混在を解消；`skipped_unconverged_count = 0`）。
- 3D VLM 自体の低 AR ダウンウォッシュ二重減衰を防ぐため `low_ar_cl_alpha_blend = 0.0`・MAP 正則化 `reg_weight = 0.10` を採用し、全 4 パラメータの境界張り付き（`active_bound_count = 0`）を解消。
- 校正前（Raw VLM）→ 校正後（統一純粋 A4・21 ケース・7-fold Leave-One-Airframe-Out CV；なお旧混在データセットでは旧 5-fold Group CV `0.871`・7-fold LOAO `cv_ld_spearman_rho = 0.818`・$C_m$ LOOCV RMSE `0.00454` で $C_m$ 校正の未識別性が課題であった）:
  - $C_L$ RMSE: `0.0201` → **`0.0143`**（7-fold LOAO CV: `0.0144`）
  - $C_D$ RMSE: `0.0153` → **`0.0045`**（7-fold LOAO CV: `0.0050`）
  - $C_m$ RMSE: `0.0072` → **`0.0045`**（7-fold LOAO CV: `0.0049`）
  - $L/D$ Spearman $\rho$: `0.940` → **`0.931`**（7-fold LOAO CV: **`0.919`**）
  - $C_m$ 符号一致率: `76.2%` → **`85.7%`**（18/21；ホールドアウトでは `100.0%`）
- **全 21 ケースの監査指標と境界層解像度制約（Issue `#87` / `#97` / 誠実な開示）**:
  - 全 21 ケースに `cm_tail_std`、`drift_slope`（`cd`/`cl`/`cm`）、`yplus_min`/`yplus_avg`/`yplus_max`、`mesh_ok`、`cell_count`、`max_skewness`、`csg_union` を記録した。
  - プリズム層・品質制御の最適化により全 7 機体（28.6 万〜36.9 万セル）で `max_skewness = 1.85–3.54`（全機体 `< 4.0`・標準 `checkMesh` 合格水準）を達成し、壁面 $y^+$ 平均は旧 `3.61–5.79`（全体平均 `4.69`）から **`0.86–2.15`（全体平均 `1.38`、最大 `24.22–36.94`）** へ約 3.4 倍改善した。なお `checkMesh -allGeometry -allTopology` の厳格判定では 20 µm 薄膜プリズム層特有の determinant/weight 警告により `mesh_ok = false` となり、薄肉エッジ残存部の局所 $y^+ > 1$ を完全に解消する `--surface-refinement-level 7`（`level (6 7)`, `firstLayerThickness = 15 µm`）は 8 GiB RAM 環境の上限を超えるため外部 HPC 向けプリセットとして提供している。
- **未見機体ホールドアウト検証（`leave_one_airframe_out_holdout`, `cal_dart_narrow_no_winglet`, $N=3$）の全 5 指標**:
  - `cl_rmse = 0.0292`、`cd_rmse = 0.0065`、`cm_rmse = 0.0069`、`ld_spearman_rho = 0.500`、`cm_sign_agreement = 100.0%`。
- **アスペクト比カバレッジと外挿範囲**: 統一純粋 A4 校正データの実測 AR 範囲は **`[0.703, 1.180]`** であり、縦置き A4 到達可能範囲 `[0.632, 1.210]` の大半をカバーした（統一 SSOT 後の MAP-Elites 探索範囲は `[0.62, 1.25]` であり、旧探索範囲 `[0.75, 1.85]` の高 AR 側 `[1.21, 1.85]` で生じていた外挿リスクを大幅に低減している）。
- 同定パラメータ: `polhamus_kv = 1.2034`、`cd0_form_offset = 0.0081`、`oswald_efficiency_cap = 0.5706`、`x_ac_shift_c = +0.0248`。
- **交差検証と外挿限界（Honest Disclosure）**: `fit_parsimonious_cfd_calibration` の既定交差検証は Leave-One-Airframe-Out（LOAO、7 機体で 7-fold Group CV）である。一方、低 AR 領域全体をホールドアウトする Leave-Regime-Out 検証では $C_m$ 符号一致率が **50%**（3/6 符号反転）、$C_m$ RMSE が `+64%`（`0.00820`）へ悪化するため、未学習の AR 領域・形状レジームへの外挿時には $C_m$ バイアスに注意を要する。

#### 5.3.1 外部レビュー 70 ケース OpenFOAM CFD 検証・感度・数値不確かさ予算（Issue `#87`, HEAD `320ad8f`）
外部ランナーでリポジトリ無改変のまま実施した **70 ケース一括検証**（Debian OpenFOAM 1912.200626 `snappyHexMesh`→`simpleFoam`, `kOmegaSSTLM`, CSG-union, 失敗 0 件, 150↔200 収束判定 63/70；係数積分・$y^+$ 算出は OpenFOAM-12 `foamPostProcess` で代替し重複 4 点で $|\Delta C_L|\le 0.0007, |\Delta C_D|\le 0.0002, |\Delta C_m|\le 0.0002$ を確認）の統合結果:
- **速度×迎え角 直交計画と $Re$ 指数同定（`[4-3]`, 30 ケース: 2 機体 × $U\in\{6,8,10\}$ × $\alpha\in\{0,3,6,9,12\}^\circ$）**:
  - プール非線形同定により **`cd0_re_exp = 0.343 ± 0.203`（95% CI）** を得た。現行 `cd0_re_exp = 0.35` は CI 内（`0.07σ`）で裏付けられた一方、$Re$ 比が 1.67 倍にとどまるため信頼区間は広く「精密同定」ではない。
  - 迎え角ホールドアウト（学習 $\alpha\in\{0,3,9\}^\circ \to$ 予測 $\alpha\in\{6,12\}^\circ$, $n=12$）: $C_L$ RMSE `0.0118`、$C_D$ RMSE `0.00187`、$C_m$ RMSE `0.00106`。
- **失速ポーラー（`[2-1]`, 33 ケース: 3 機体 × $U=8\text{ m/s}$, $\alpha=0\text{–}24^\circ$ 2°刻み）**:
  - 3 機体とも $\alpha \le 14^\circ$ までは線形揚力勾配（`balanced 0.0320/°`, `dart 0.0359/°`, `wide 0.0296/°`）がほぼ維持される。一方、定常 SIMPLE は高迎え角で剥離を捉えられず収束も崩壊する（`dart ≥ 18°`, `wide ≥ 22°`, `balanced = 24°`）ため、高 $\alpha$ 失速域の物理同定には非定常 `pimpleFoam` が必須である。
- **入口乱流強度 Tu・領域サイズ感度（`[4-4]`, `balanced`, $U=8\text{ m/s}, \alpha=6^\circ$）**:
  - `Tu = 0.1%`: $\Delta C_L = -0.54\%, \Delta C_D = -1.05\%$、`Tu = 0.5%`: $\Delta C_L = -0.46\%, \Delta C_D = -0.86\%$（概ね 1% 以内）。
  - `Tu = 3.0%`: $\Delta C_L = +0.01\%, \Delta C_D = \mathbf{+5.31\%}$（$C_m$ 差 `+0.0002`）となり 1% 基準を超過するため、入口乱流強度不確かさとして誤差予算へ計上する。
  - 領域 2 倍化（$\Delta C_L = -2.39\%, \Delta C_D = -13.5\%$）はベース格子粗化（L5 相当）と交絡しており、単独領域感度ではなく複合感度として扱う。
- **L4/L5/L6/L7 格子収束・$y^+$ と校正数値不確かさ予算 $u_{\text{num}}$（`[4-2]`）**:
  - `balanced`（$U=8\text{ m/s}, \alpha=6^\circ$）の 4 水準: L4（110,080 セル, $y^+_{\text{avg}}=28.9$）、L5（131,507 セル, $y^+_{\text{avg}}=19.8$）、L6（343,677 セル, $y^+_{\text{avg}}=1.27$）、**L7（1,155,260 セル, $y^+_{\text{avg}}=0.506, y^+_{\max}=20.4, C_L=0.1597, C_D=0.02946, C_m=0.00068$）**。
  - L5→L6→L7 Richardson GCI は参考値として $C_L \approx 0.14\%, C_D \approx 1.24\%$（外挿 $C_D=0.02975$）、L6→L7 実測差は $\Delta C_L = +0.68\%, \Delta C_D = +4.4\%$。L7 でも $y^+_{\max}\le 1$ および厳格 `checkMesh`（`0/70`）は未達であるため、L6 校正の数値不確かさ **$u_{\text{num}}$（$C_L$: 0.1–0.7%、$C_D$: 1.2–4.4%、$C_m$: ±0.0006 級）**を校正誤差予算に明示伝播する。
- **未実施項目（誠実な開示）**: 強制振動動的メッシュによる $C_{m_q}$ 同定（`[2-2]`）、単一 OpenFOAM バイナリでの §5.1〜5.5 一括再生成（`[4-5]`）、Zenodo DOI アーカイブ保存（`[7-2]`）は未実施。

#### 5.3.2 厳密版 OpenFOAM 8 ケース再検証（等方 GCI・補償付き領域 2 倍・Tu 感度・`edge8/lvl7`・非定常実行性, Issue `#87`, HEAD `54c9224`）
PR `#163` で追加した厳密オプション（`block_mesh_scale`, `compensate_block_mesh`, `edge_refinement_level`, `turbulence_intensity`）を用い、外部ランナーでリポジトリ無改変のまま `balanced`（$\alpha = 6^\circ, U = 8\text{ m/s}$, CSG-union 0.8 mm, `n_surface_layers = 10`, Debian OpenFOAM 1912.200626 + OpenFOAM-12 `foamPostProcess`）の **8 定常ケース全成功**（生データ: `docs/data/openfoam_iss87_strict_8cases.jsonl`）および非定常実行性ベンチを取得した。

| ケース | セル数 | `max_skewness` | `mesh_ok` (警告数) | $C_L$ | $C_D$ | $C_m$ | $y^+_{\text{avg}}$ | $y^+_{\max}$ | $\Delta C_L(100\to 200)$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bal_gci_r100` (`edge7/lvl6`) | 723,092 | 2.490 | `false` (4) | 0.15801 | 0.02972 | +0.001270 | **0.942** | 19.92 | -0.00233 |
| `bal_gci_r130` (`scale 1.3`) | 1,167,893 | 2.489 | `false` (4) | 0.15620 | 0.03045 | +0.001287 | **0.719** | 17.80 | -0.00250 |
| `bal_gci_r170` (`scale 1.7`) | 1,982,677 | 2.258 | `false` (4) | 0.15934 | 0.03088 | -0.000024 | **0.677** | 14.09 | -0.00041 |
| `bal_edge8_lvl7` (`edge8/lvl7`) | 2,088,886 | 3.128 | `false` (4) | 0.15936 | 0.03119 | +0.000184 | **0.451** | 14.03 | +0.00066 |
| `bal_domain2x_comp` (`2x` 補償) | 1,069,705 | 2.464 | `false` (4) | 0.15792 | 0.03133 | +0.001406 | **0.940** | 20.68 | -0.00256 |
| `bal_tu001` (`Tu 0.1%`) | 723,092 | 2.490 | `false` (4) | 0.15762 | 0.02915 | +0.001271 | **0.929** | 20.14 | -0.00248 |
| `bal_tu005` (`Tu 0.5%`) | 723,092 | 2.490 | `false` (4) | 0.15781 | 0.02916 | +0.001254 | **0.929** | 20.17 | -0.00242 |
| `bal_tu003` (`Tu 3.0%`) | 723,092 | 2.490 | `false` (4) | 0.15863 | 0.03334 | +0.000968 | 1.001 | 20.09 | -0.00041 |

- **GCI・$y^+$・`checkMesh` および確定数値不確かさ予算（`[4-2]`）**:
  - 全 GCI ケースおよび `edge8/lvl7` で壁面平均 **$y^+_{\text{avg}} < 1.0$（`0.451–0.942`）** と低歪度（`max_skewness <= 3.13`）を達成した。一方、薄肉 CSG エッジ局所の $y^+_{\max}$（`14.03–20.68`）と `checkMesh` 薄肉セル品質 4 警告（`mesh_ok = 0/8`）は `edge8/lvl7`（209 万セル）でも完全解消しない。
  - 実効格子比は $r = 1.173 / 1.193$（表面細分化律速により $1.3$ 未満）。$C_D$ は単調収束（$p_{\text{obs}} = 2.87$, 外挿 $C_D = 0.03154$, **$\text{GCI}_{21} = 2.62\%$**）、$C_L$ は振動収束（広がり $\pm 0.0016 \approx 1\%$）、$C_m$ は `r170` で符号反転（広がり $\pm 0.0007$）。よって校正誤差予算へ **$u_{\text{num}}(C_L) \approx \pm 0.0016$、$u_{\text{num}}(C_D) \approx \pm 2.6\%$、$u_{\text{num}}(C_m) \approx \pm 0.0007$** を下限として計上する（200 反復時の $\Delta C_L \approx -0.0024$ 残差ドリフトも同オーダーとして併記）。
- **補償付き領域 2 倍・入口乱流強度 Tu 系統不確かさ（`[4-4]`）**:
  - `compensate_block_mesh=True` の領域 2 倍化では $\Delta C_L = -0.06\%, \Delta C_D = +5.41\%, \Delta C_m = +0.00014$（無補償時の `-13.5%` から符号反転し、遠方解像度交絡を分離。残存 $+5.41\%$ を系統不確かさに計上）。
  - 同一 723k 格子での Tu 感度は `0.1% / 0.5%` で $\Delta C_D = -1.94\% / -1.90\%$、`3.0%` で $\Delta C_D = +12.16\%$（$|\Delta C_L| \le 0.39\%, |\Delta C_m| \le 0.0003$）。$C_D$ の Tu 由来系統不確かさとして約 `2%`（$Tu \in [0.1\%, 1\%]$、$Tu = 3\%$ で最大約 `12%`）を計上する。
- **非定常 `pimpleFoam` 失速ポーラー・強制ピッチ $C_{m_q}$・OF12 単独実行への対応と残課題（`[2-1]/[2-2]/[4-5]`）**:
  - `balanced` $\alpha = 18^\circ$（20.8 万セル、プリズム 10 層）の低 $Re$ 非定常 `pimpleFoam` ベンチでは薄肉プリズム層による $\Delta t \sim 10^{-6}\text{ s}$ 崩壊のため 2 コア 19 分で $t = 0.0011\text{ s}$（目標 `0.27 s` の `0.4%`）にとどまった。
  - これを受け **PR `#167`**（`4e0ecfd`）にて、OpenFOAM-12 ネイティブ辞書出力（`openfoam_flavor="foundation12"`：`surfaceFeaturesDict`・`snappyHexMeshDict` 新構文・`foamRun -solver incompressibleFluid`・緩和係数調整）および非定常壁関数プリセット（`--unsteady-preset wall-function`：`kOmegaSST`, `n_surface_layers=0`, `surface_refinement_level<=5`, `max_co=4.0`, `max_delta_t=0.002`）を実装した。OpenFOAM v1912 上の `cal_balanced_ballast12`（$\alpha = 18^\circ, U = 8\text{ m/s}$）での疎通検証では `checkMesh: Mesh OK.`（181,544 セル, `max_skewness = 3.22`）と $\Delta t \approx 3.5 \times 10^{-4}\text{ s}$（低 $Re$ プリズム層比約 350 倍改善）を確認した。
  - **OpenFOAM v2606 Windows での非定常失速ポーラー抽出・VLM 比較および実振幅 $2.0^\circ$ 強制ピッチ $C_{m_q}$ 直接同定（Issue `#87` コメント #10–#14, PR `#187` 反映後, 機体 `pool_42_0404`, `wall-function` プリセット, 生データ: `docs/data/openfoam_iss87_unsteady_and_cmq.json`）**:
    - **高迎え角非定常失速ポーラー（`[2-1]`）**: `stall_pimple_a14`〜`stall_pimple_a24` の全 6 ケース（`endTime = 0.30 s`, 全ケース `converged = 1.0`, 後半 50% 時間平均）と校正済み付着流 VLM（`evaluate_attached_aero_scalar`）の比較結果を以下に示す。

| $\alpha$ (deg) | CFD $C_L$ | VLM $C_L$ | CFD $C_D$ | VLM $C_D$ | CFD $C_m$ | VLM $C_m$ | CFD $L/D$ | VLM $L/D$ | `cl_tail_std` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 14 | 0.3001 | 0.4256 | 0.0879 | 0.0683 | -0.0211 | +0.1075 | 3.41 | 6.23 | `3.41e-5` |
| 16 | 0.3486 | 0.4962 | 0.1124 | 0.0879 | -0.0251 | +0.1380 | 3.10 | 5.65 | `1.45e-4` |
| 18 | 0.3957 | 0.5686 | 0.1403 | 0.1093 | -0.0286 | +0.1736 | 2.82 | 5.20 | `1.90e-4` |
| 20 | 0.4452 | 0.6426 | 0.1727 | 0.1323 | -0.0329 | +0.2145 | 2.58 | 4.86 | `7.09e-5` |
| 22 | 0.4961 | 0.7179 | 0.2100 | 0.1566 | -0.0377 | +0.2609 | 2.36 | 4.59 | `1.51e-4` |
| 24 | 0.5441 | 0.7942 | 0.2506 | 0.1819 | -0.0419 | +0.3129 | 2.17 | 4.37 | `2.44e-4` |

      - 失速域（$\alpha = 14^\circ\text{--}24^\circ$）の付着流 VLM 対非定常 CFD RMSE は **`CL = 0.1907`, `CD = 0.0431`, `Cm = 0.2451`** であり、$\alpha = 14^\circ$ で既に $C_L$ 過大・$C_D$ 過小・$C_m$ 符号反転が生じるため、**付着流 VLM の適用迎え角範囲を $\alpha < 14^\circ$ と確定**する（高迎え角域は 6DoF ポストストール・ブレンド領域として扱う）。
    - **実振幅 $2.0^\circ$ 強制ピッチ振動 $C_{m_q}$ 直接同定（`[2-2]`）**: PR `#187`（`oscillatingRotatingMotion` の度単位修正、`system/fvSolution` への `pcorr`/`pcorrFinal` 自動出力、`parse_forced_pitch_coefficient_dat` の `body_frame_sign = +1.0` 整合）反映後コードで `forced_pitch_cmq`（12 コア MPI 並列, `endTime = 1.50 s`, `EXIT=0`, `n_samples = 2500`, `cycles_used = 2.00`, $k = 0.2121$）を再実行し、**$C_{m0} = -0.005538$、$C_{m_\alpha} = -0.1039\text{ rad}^{-1}$（ピッチ静安定）、$C_{m_q} + C_{m_{\dot{\alpha}}} = -0.3945$（ピッチ動安定減衰）、`fit_rmse = 3.237e-05`、`fit_r2 = 0.999903`** を直接同定した（PR `#187` 前の $0.0349^\circ$ 線形補正値 `-0.3952` と `0.18%` 以内で一致）。なお、単一機体・単一条件での結合微係数 $C_{m_q} + C_{m_{\dot{\alpha}}}$ であり既存 20 シードベンチマーク（`4ec6839`）との再現性を保つため、現行 6DoF 既定値 `cm_q = -0.95` は据え置きとし、高ピッチ動応答における過大減衰の可能性を誠実に開示する。
  - **単一バージョン再現性・アーカイブ完了**: 残項目であった `[4-5]`（OpenFOAM v2606 単一バージョン一括再生成）および `[7-2]`（Zenodo 公開用アーカイブ事前パッケージング）は §5.3.4 の通り完了し、Issue `#87` の計算・検証要件をすべて満たした。

#### 5.3.3 上位エリート 10 機 vs 対照 10 機の OpenFOAM CFD 監査・報酬ハッキング検定（Issue `#146` / `[5-1]`, `docs/data/cfd_elite_audit_report.md`）
PR `#166` で整備した `tools/verify_elites_with_cfd.py`（`prepare-audit` / `analyze-audit`, `strict_v2` 適合エリート上位 10 機＋ランダムアーカイブ対照 10 機, $U = 8.0\text{ m/s}, \alpha = 6.0^\circ$）を用いて OpenFOAM 定常計算（20 ケース全完走、欠損 0）を実施し、VLM 予測誤差（`VLM - CFD`）の群間検定を行った。

- **全体一致指標（$N = 20$ ペア）**: $L/D$ Spearman $\rho = \mathbf{0.693}$（$p = 0.000701$）、Kendall $\tau = 0.463$、$\text{RMSE}(C_L) = 0.0378$、$\text{RMSE}(C_D) = 0.0124$、$\text{RMSE}(C_m) = 0.0039$。
- **自動判定（$\alpha = 0.05$）**: `systematic_error_shift_without_ld_inflation`（**$L/D$ 報酬ハッキング・過大評価は検出されず**）。

| 誤差指標（符号付き `VLM - CFD`） | Elite 平均 | Control 平均 | 差 `(E - C)` | MWU $p$ | Welch $p$ | Perm $p$ | Cohen's $d$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| $C_L$ | `+0.0035` | `+0.0135` | `-0.0099` | `0.0058` | `0.5777` | `0.9999` | `-0.258` |
| $C_D$ | `-0.0043` | `-0.0046` | `+0.0003` | `0.1620` | `0.9578` | `0.5694` | `+0.024` |
| $C_{m,\text{pitch}}$ | `-0.0038` | `-0.0026` | `-0.0013` | `0.0058` | `0.2229` | `0.2647` | `-0.583` |
| $L/D$ | **`+0.7240`** | `+1.2943` | **`-0.5703`** | `0.0757` | `0.2634` | `0.4779` | `-0.533` |
| $L/D_{\text{rel}}$ | `+0.1609` | `+520797.1670`* | `-520797.0061`* | `0.1212` | `0.3434` | `0.4679` | `-0.447` |

| 絶対誤差指標 `|VLM - CFD|` | Elite 平均 | Control 平均 | 差 `(E - C)` | MWU $p$ | Welch $p$ | Perm $p$ | Cohen's $d$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| $|\Delta C_L|$ | `0.0035` | `0.0203` | `-0.0168` | `0.3847` | `0.3336` | `0.4699` | `-0.457` |
| $|\Delta C_D|$ | **`0.0043`** | `0.0110` | **`-0.0067`** | **`0.0312`** | `0.1560` | **`0.0312`** | `-0.692` |
| $|\Delta C_{m,\text{pitch}}|$ | `0.0038` | `0.0033` | `+0.0005` | `0.0140` | `0.4592` | `0.5516` | `+0.344` |
| $|\Delta (L/D)|$ | `0.7240` | `1.2943` | `-0.5703` | `0.0757` | `0.2634` | `0.4704` | `-0.533` |

- **解釈と誠実な開示**:
  - **報酬ハッキング（$L/D$ 過大評価）の否定**: エリート群の符号付き $L/D$ 誤差（`+0.7240`）は対照群（`+1.2943`）よりむしろ小さく（差 `-0.5703`, MWU $p = 0.0757$, Perm $p = 0.4779$）、抗力絶対誤差 $|\Delta C_D|$ でもエリート群が対照群より有意に高精度（`0.0043` vs `0.0110`, MWU/Perm $p = 0.0312$, $d = -0.692$）であった。探索が VLM の数値抜け道を悪用して $L/D$ を水増しする報酬ハッキングは認められない。
  - **微小 $C_m$ シフトの開示**: 判定 `systematic_error_shift_without_ld_inflation` は、$|\Delta C_D|$ の改善方向シフトに加えて、エリート群で $C_m$ の微小な負方向バイアス（符号付き `-0.0038` vs `-0.0026`, MWU $p = 0.0058$；絶対値 `0.0038` vs `0.0033`, 差 `+0.0005`, MWU $p = 0.0140$, Welch $p = 0.4592$, Perm $p = 0.5516$）が検出されたことによる。この差分（`0.0005–0.0013`）は §5.3.2 の CFD 離散化不確かさ $u_{\text{num}}(C_m) \approx \pm 0.0007$ と同オーダーであり、21 ケース校正 RMSE（`0.0045`）を下回る。
  - `*` **`ld_rel` 対照群外れ値の原因と対策**: 対照群の `ld_rel` 平均 `+520797.1670` は、CFD $L/D \approx 0$ の対照 1 機が旧実装の分母下限 `1.0e-6` に当たった数値発散（順位ベースの MWU $p = 0.1212$ には影響なし）である。再発防止のため `tools/verify_elites_with_cfd.py` の `ld_rel` 分母下限を `0.5` へ引き上げ、Markdown 表に中央値列を追加した。

#### 5.3.4 単一 OpenFOAM v2606 バージョンでの 21 ケース校正・V&V 一括再生成（`[4-5]`）および Zenodo アーカイブ（`[7-2]`） (`docs/data/openfoam_iss87_v2606_vv_summary.json`)
`config/cfd_calibration.json` 無変更（`--no-write-config`）のまま、HEAD `531055f` 上で全 21 ケース校正スイート（`tools/calibrate_from_openfoam.py --end-time 250 --thickness-m 0.0008 --workers 3 --turbulence-model kOmegaSSTLM --surface-refinement-level 6 --no-write-config`）および V&V スイート（`tools/run_openfoam_vv_suite.py --np 8 --end-time 250 --pimple-end-time 0.25 --pimple-max-co 5.0 --no-write-config`）を **OpenFOAM-v2606（Windows MinGW + MS-MPI、i7-13700H / 31.75 GiB RAM）単一バージョン**で完走させた（Issue `#87` コメント #16）。

- **21 ケース校正のバージョン間再現性（v1912 vs v2606 同一 8 層条件）**:
  - 完走数 `21/21`（`skipped = 0`）、`max_skewness = 1.8470–3.5433`（v1912 と完全一致）、$y^+_{\text{avg}} = 0.8615\text{–}2.1485$（平均 `1.3777` vs v1912 `1.3810`）。
  - 精度・交差検証指標: `cl_rmse = 0.01441`（v1912 `0.01427`）、`cd_rmse = 0.00451`（`0.00454`）、`cm_rmse = 0.00456`（`0.00453`）、7-fold LOAO CV `ld_spearman_rho = 0.9234`（`0.9195`）、全体 $L/D$ Spearman $\rho = 0.9338$（`0.9312`）、$C_m$ 符号一致率 `85.7%`（`18/21`、完全一致）。
  - 同定 4 パラメータ比較: `polhamus_kv = 1.203074`（差 `-0.000302`）、`cd0_form_offset = 0.008190`（`+0.000062`）、`oswald_efficiency_cap = 0.571015`（`+0.000426`）、`x_ac_shift_c = 0.024824`（`-0.000021`）。全 4 パラメータが `<= 0.00043` 以内で一致したため、**現行 `config/cfd_calibration.json`（v1.3 SSOT）は OpenFOAM v1912/v2606 間でバージョン不変であり書き換え不要**と確定した（なお `low_ar` 12 層再フィット統合後も `cl_rmse = 0.01444`, `cd_rmse = 0.00433`, `cm_rmse = 0.00454` で整合）。
- **OpenFOAM v2606 V&V スイート結果**:
  - **ASME GCI 3 格子**（`cal_balanced_ballast12`, $\alpha=6^\circ, U=8\text{ m/s}$, $r_{32}=1.9198, r_{21}=1.9164$）: Coarse `60,981` セル（$C_L=0.159438, C_D=0.022029, C_m=-0.004825$）、Medium `431,492` セル（$y^+_{\text{avg}}=1.539$, $C_L=0.158247, C_D=0.029885, C_m=+0.000479$）、Fine `3,036,723` セル（$y^+_{\text{avg}}=1.374$, $C_L=0.160045, C_D=0.030464, C_m=-0.000325$）。**$\text{GCI}_{\text{fine}}(C_L) = 1.2611\%$**（振動収束 $F_s=3.0$, 外挿 `0.160718`）、**$\text{GCI}_{\text{fine}}(C_D) = 0.1903\%$**（単調収束 $p_{\text{obs}}=3.9986, F_s=1.25$, 外挿 `0.030510`）、$C_m$ はゼロ交差近傍（絶対差 $|e_{21}| = 0.000804$）。
  - **`yplus` 14 層精緻化**（`grid_yplus_refined`, `1,343,400` セル, `max_skewness = 2.0533`）: $y^+_{\text{avg}} = 1.9529$（`min = 0.0218, max = 20.2219`）、$C_L = 0.156739, C_D = 0.030000, C_m = +0.001274$（`converged = 1.0`）。
  - **非定常 `pimpleFoam` vs 定常 `simpleFoam`**（`cal_balanced_ballast12`, $\alpha=12^\circ, U=8\text{ m/s}$, `383,876` セル）: `simpleFoam`（$C_L=0.370696, C_D=0.092787, C_m=-0.006717$）に対し、`pimpleFoam`（`endTime=0.25 s, maxCo=5.0`, 438 標本, `cl_tail_std=7.51e-6`）は $C_L=0.372213, C_D=0.093146, C_m=-0.006975$ となり、差は **$\Delta C_L = +0.001517$（$+0.41\%$）、$\Delta C_D = +0.000359$（$+0.39\%$）、$\Delta C_m = -0.000258$** と微小。
  - **`low_ar` 12 層再実行**: `cal_low_ar_dart_070` / `080` 全 6 ケースが収束完走（`converged = True`）。
- **Zenodo 公開用アーカイブ事前パッケージング（`[7-2]`）**:
  - 成果物: `milcy_iss87_cfd_archive_v2606.zip`（545 ファイル: JSON レポート・provenance ログ・全ケースの `system/`・`constant/triSurface/*.stl`・`postProcessing/`・ソルバログを収録し体積場時刻ディレクトリ・`polyMesh`・`processor*` を除外、`4,067,822 bytes` / `3.88 MiB`、非圧縮 `28,725,562 bytes`）。
  - SHA-256: `96c736d3339029eed30b2c50c1ce2c7a9756146416823eaeec742ecbf98c4990`（論文投稿時に Zenodo へアップロードし確定 DOI を追記する）。

### 5.4 多シード基準ベンチマーク (`docs/data/paper_benchmarks.json`, `docs/data/paper_benchmarks.md`)
現行クリーンツリー（commit `4ec6839`, `git_dirty: false`, `polhamus_cm_model="geometry"`, `damping_model="vlm_3d"`, Kirchhoff コリオリ付加質量, `strict_v2=True`, 10 シード `42–51` × 厳密 `150` 評価 × 7 変種 = 70 ラン, 失敗 0 件）で再生成した同梱アーティファクト `docs/data/paper_benchmarks.json` / `.md`（図 `fig6_benchmark_boxplots.png` の直接ソース）の集計結果は以下の通りである（20 シード × 1,000 評価の大規模外部実行は §5.4.2 参照、同一条件の再実行は `make paper-bench`）:

| Variant (`strict_v2=True`, 10 seeds × 150 evals) | Evals | Best Score (mean ± std) | QD Score (mean ± std) | Coverage | Stage 4 Robustness | Holm MW $p$ vs `full_milcy` (Best / QD / Rob) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cma_me` | 150.0 | `0.278 ± 0.005` | **`3.992 ± 0.449`** | **`0.076`** | `0.275 ± 0.034` | `1.0000` / **`0.0063`** / `1.0000` |
| `cma_es` | 150.0 | **`0.282 ± 0.004`** | `3.813 ± 0.541` | `0.071` | `0.270 ± 0.045` | **`0.0224`** / **`0.0273`** / `1.0000` |
| `full_milcy` | 150.0 | `0.274 ± 0.007` | `2.815 ± 0.503` | `0.052` | `0.292 ± 0.067` | - |
| `no_surrogate` | 150.0 | `0.260 ± 0.012` | `1.935 ± 0.454` | `0.038` | `0.299 ± 0.060` | `0.0753` / **`0.0330`** / `1.0000` |
| `no_perturbation` | 150.0 | `0.274 ± 0.007` | `2.707 ± 0.507` | `0.050` | `0.291 ± 0.075` | `1.0000` / `1.0000` / `1.0000` |
| `no_mcts` | 150.0 | `0.276 ± 0.004` | `2.534 ± 0.425` | `0.047` | `0.288 ± 0.056` | `1.0000` / `1.0000` / `1.0000` |
| `random_search` | 150.0 | `0.000 ± 0.000` | `0.000 ± 0.000` | `0.000` | `0.000 ± 0.000` | **`0.0015`** / **`0.0015`** / **`0.0015`** |

- **現行 HEAD 手設計参照ベースライン（`strict_v2=True`, 80g/m²・無バラスト）**: `ref_classic_dart` Composite `0.2043`（AR `1.002`）、`ref_balanced_glider` `0.2163`（AR `0.984`）、`ref_wide_glider` `0.2176`（AR `0.959`）。低予算（150 評価）では `cma_me`・`cma_es` が QD Score で `full_milcy` を有意に上回り（Holm $p = 0.0063 / 0.0273$）、同時に `no_surrogate` は QD Score で `full_milcy` より有意に劣化（Holm $p = 0.0330$、SAIL 事前スクリーニングは低予算域で有効）した。

**参考（旧履歴: 非 strict・`eb1fc47` 時点の 20 シード × 1,000 反復記録）**: 現行純粋 A4 80g/m²・無バラスト・厳格無切断 4-Valent ガセット SSOT（旧探索 AR 範囲 `[0.75, 1.85]` → 現行 `[0.62, 1.25]`、旧 `stability_range` `[0.10, 0.65]` → 再校正 `[0.00, 0.30]`、成分別 $C_{D0}(Re)$ スケーリング、C99 6DoF RK4、Stage 4 `12x6` 格子統一、一様箱 `random_search`、`feasible` サロゲート配線、Holm-Bonferroni 補正＋Cliff's $\delta$ 出力、commit `eb1fc47`）上で再実行した **20 シード（42–61）・1,000 反復（平均 992〜1,006 評価）・`duration_s = 6.0`** の大規模多シード比較・アブレーション実測結果（Issue `#81`、全 100 ラン失敗 0 件。先行する中規模 20 シード × 250 反復結果は同 Issue コメントに記録）:

| Variant | Evals (mean) | Best Score (mean ± std; med / IQR) | QD Score (mean ± std; med / IQR) | Coverage | Stage 4 Robustness (mean ± std; med / IQR) | Mann-Whitney $p$ vs `full_milcy` (Best / QD / Rob) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `full_milcy` | 1003.0 | **1.044 ± 0.040** (1.039 / 0.059) | 20.576 ± 1.580 (20.606 / 1.971) | 0.143 | 0.667 ± 0.056 (0.673 / 0.101) | - |
| `no_surrogate` | 1003.0 | 1.001 ± 0.064 (0.998 / 0.059) | 20.950 ± 1.851 (21.167 / 2.909) | 0.155 | 0.681 ± 0.045 (0.690 / 0.076) | **0.0133** / 0.4094 / 0.4570 |
| `no_perturbation` | 1003.0 | 1.060 ± 0.034 (1.064 / 0.046) | 20.804 ± 1.532 (20.970 / 2.400) | 0.146 | 0.667 ± 0.038 (0.672 / 0.048) | 0.1806 / 0.4570 / 0.7353 |
| `no_mcts` | 1005.7 | 1.061 ± 0.038 (1.070 / 0.061) | 20.638 ± 1.527 (20.854 / 1.136) | 0.147 | 0.668 ± 0.035 (0.671 / 0.046) | 0.1719 / 0.4903 / 0.9031 |
| `random_search` | 991.6 | 0.864 ± 0.065 (0.849 / 0.101) | 11.751 ± 1.118 (11.529 / 1.808) | 0.155 | 0.643 ± 0.053 (0.654 / 0.068) | **0.0000** / **0.0000** / 0.1556 |

- **手設計参照ベースライン（Tier-0 適合, 80g/m²・無バラスト・無切断）**:
  - `ref_classic_dart`: Composite `0.2502`（Low `5.07 m` / Mid `8.72 m`, Stage 4 Robustness `0.5310`）
  - `ref_balanced_glider`: Composite `0.6282`（Low `9.02 m` / Mid `14.81 m`, Stage 4 Robustness `0.2880`）
  - `ref_wide_glider`: Composite `0.6237`（Low `9.24 m` / Mid `15.69 m`, Stage 4 Robustness `0.2403`）
- **解釈（20 シード・1,000 反復）**: `full_milcy` は `random_search` に対して Best Score（`1.044 ± 0.040` vs `0.864 ± 0.065`, Holm $p = 0.0000$, Cliff's $\delta = +1.00$）および QD Score（`20.576 ± 1.580` vs `11.751 ± 1.118`, Holm $p = 0.0000$, Cliff's $\delta = +1.00$）で強い優位を示す。一方 `no_surrogate` / `no_perturbation` / `no_mcts` との差は全指標で統計的有意差は未達（Holm 補正後 $p \ge 0.16$）であり、Best Score では `no_perturbation`（`1.060`）・`no_mcts`（`1.061`）が `full_milcy`（`1.044`）をわずかに上回る。**MAP-Elites + SAIL 全体としてのサンプル効率優位（対 `random_search`）は実証されたが、サロゲート・摂動・MCTS の個別寄与は 1,000 反復でも実証されなかった**（Issue `#81` の残条件として 2,000 評価・`trim_iterations=15`・30 シード拡張を推奨）。
- **VLM 格子収束スイープ (`docs/data/vlm_grid_convergence.json`)**: リファレンス 3 機＋純 A4 エリート 10 機の計 13 機体に対し `8x4 / 12x6 / 16x8 / 20x10 / 24x12` を系統評価した結果、`24x12` 基準の Spearman 順位相関 $\rho \ge 0.95$ は $C_L$ / $C_D$ が `8x4`（$\rho \ge 0.98$）、静安定余裕 SM が `16x8`（$\rho = 0.9725$）、$C_m$ と飛距離が `20x10`（$\rho = 0.9945 / 0.9615$）、飛距離＋Stage 4 Robustness 同時達成は `24x12`（`20x10` で $\rho_{\text{rob}} = 0.9396$）であった。
  - **校正 7 機体 (`_default_calibration_suite`, $U = 8.0\text{ m/s}$, $\alpha = 8^\circ$) における離散化誤差境界（Issue `#115` / `W-04`）**:
    - `8x4` vs `12x6`: $\max|\Delta C_L| = 0.00599$（平均 $0.00411$）、$\max|\Delta C_D| = 0.00126$（平均 $0.00076$）、$\max|\Delta C_m| = 0.00184$（平均 $0.00113$）、$\max|\Delta \text{SM}| = 0.0199$（平均 $0.0099$）、高忠実度平均飛距離差 $\max|\Delta D| = 1.417\text{ m}$（平均 $0.473\text{ m}$）。
    - `12x6` vs `16x8`: $\max|\Delta C_L| = 0.00754$、$\max|\Delta C_D| = 0.00148$、$\max|\Delta C_m| = 0.00196$、$\max|\Delta \text{SM}| = 0.0376$、$\max|\Delta D| = 3.237\text{ m}$（中解像度帯で非単調な離散化振動が最大化する）。
    - `16x8` vs `20x10`: $\max|\Delta C_L| = 0.00323$、$\max|\Delta C_D| = 0.00062$、$\max|\Delta C_m| = 0.00207$、$\max|\Delta \text{SM}| = 0.0298$、$\max|\Delta D| = 3.846\text{ m}$。
    - `20x10` vs `24x12`: $\max|\Delta C_L| = 0.00290$、$\max|\Delta C_D| = 0.00055$、$\max|\Delta C_m| = 0.00045$、$\max|\Delta \text{SM}| = 0.0076$、$\max|\Delta D| = 0.824\text{ m}$（平均 $0.175\text{ m}$）まで縮小し、`12x6` 基準と `24x12` 基準の差は $\max|\Delta C_L| = 0.01312, \max|\Delta C_m| = 0.00188, \max|\Delta \text{SM}| = 0.0155, \max|\Delta D| = 0.759\text{ m}$ に収まる。
- **大規模アブレーション注記**: 本 20 シード × 1,000 反復でも `no_surrogate`（QD $20.950$）・`no_perturbation`（QD $20.804$）・`no_mcts`（QD $20.638$）は `full_milcy`（QD $20.576$）と統計的に同等であり、Coverage も各アブレーションが `full_milcy`（$0.143$）を上回る（$0.146$〜$0.155$）。中規模 250 反復（QD: full $8.670$, no_surrogate $9.621$, no_perturbation $8.977$, no_mcts $8.758$, random $5.398$）から大規模では QD が約 2.4 倍に伸長し順位はほぼ維持されたが、成分寄与の分離には至っていない。2,000 評価・`trim_iterations=15` 有効化・20〜30 シード拡張の追加検証は GitHub Issue `#81` にて継続追跡中である。

#### 5.4.1 現行 HEAD クリーンツリー再ベンチマーク・2,000 反復予算拡張・`strict_v2` 追検証（Issue `#147`）
PR `#144` 校正反映後の現行コード（`--require-clean-tree`, `git_dirty=False`, Python 3.13.5 / numpy 2.1.3 / scipy 1.15.2 / PyYAML 6.0.2）上で実施した外部レビュー再実行結果:
- **20 シード × 1,000 反復（HEAD `15f654f`, 全 100 ラン・失敗 0 件）**:
  - `full_milcy`: Best `0.903 ± 0.026`、QD `15.182 ± 1.304`、Coverage `0.122`、Robustness `0.600 ± 0.091`。
  - `random_search`: Best `0.736 ± 0.066`、QD `6.944 ± 0.790`（`full_milcy` が Best/QD とも Holm $p < 10^{-4}$, Cliff's $\delta = +0.995 / +1.000$ で約 2.2 倍の QD 優位）。
  - アブレーション（`no_surrogate` QD `14.361`、`no_perturbation` QD `15.354`、`no_mcts` QD `15.658`）はいずれも Holm $p = 1.0000$（対応 Wilcoxon $p = 0.114\text{–}0.728$）で統計的有意差は未達。
- **10 シード × 2,000 反復 予算拡張（HEAD `ec9b181`, 全 50 ラン・失敗 0 件）**:
  - `full_milcy`: Best `0.919 ± 0.016`、QD `18.664 ± 1.207` vs `random_search`: Best `0.759 ± 0.065`、QD `9.652 ± 0.826`（QD 約 1.9 倍、Holm $p = 0.0029$, Cliff's $\delta = +1.000$）。
  - 3 アブレーション（`no_surrogate` QD `18.119`, `no_perturbation` QD `18.555`, `no_mcts` QD `18.971`）は **2,000 反復でも全指標で Holm $p = 1.0000$** であり、サロゲート・摂動・MCTS 個別寄与の主張は格下げし、「MAP-Elites + SAIL 全体としての対ランダム探索優位（QD 約 1.9〜2.2 倍）」に限定して主張する。
- **`strict_v2` 追検証（HEAD `ec9b181`, PR `#156`/`#157` 適用前時点）**: `random_search` の Tier-0 通過率は `21.5–23.5%` だが飛行スコアはほぼ 0（Best `0.004–0.110`）、`full_milcy` は `bootstrap_count=50` でも枯渇（`evals=0`）したため、後続の PR `#156`・`#157` にて `strict_v2` フォールバックと 4-valent ガセット制約修正が追加されている。

#### 5.4.2 現行 HEAD `strict_v2` 大規模 20 シード比較・CMA-ES/CMA-ME・マルチフィデリティアブレーション・見かけ質量＆アンサンブル検証（Issue `#147` 第 3 報）
PR `#160`〜`#163` マージ後のクリーンツリー（HEAD `54c9224`, `git_dirty=False`, `--require-clean-tree`, Python 3.13.5 / numpy 2.1.3 / scipy 1.15.2 / PyYAML 6.0.4）上で実施した外部レビュー第 3 報（20 シード × 1,000 評価 × 6 変種 = 120 ラン、失敗 0 件、全ラン予算厳密一致）の結果は以下の通りである。

| Variant (`strict_v2=True`, 20 seeds × 1,000 evals) | Evals | Best Score (mean ± std) | QD Score (mean ± std) | Coverage | Stage 4 Robustness | Holm MW $p$ (Best / QD / Rob) vs `full_milcy` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `full_milcy` | 1000 | `0.335 ± 0.001` | `5.785 ± 0.518` | `0.095` | `0.380 ± 0.023` | - |
| `cma_es` | 1000 | `0.332 ± 0.007` | `4.163 ± 0.465` | `0.069` | `0.381 ± 0.025` | `0.1924` / **`<1e-4`** / `1.0000` |
| `cma_me` | 1000 | `0.333 ± 0.003` | **`7.515 ± 0.531`** | **`0.132`** | `0.384 ± 0.023` | `0.1736` / **`<1e-4`** / `1.0000` |
| `no_calibration` | 1000 | `0.327 ± 0.009` | `5.441 ± 0.450` | `0.093` | `0.373 ± 0.026` | **`0.0049`** / `0.1736` / `1.0000` |
| `no_stage25` | 1000 | `0.332 ± 0.005` | `5.282 ± 0.385` | `0.089` | `0.381 ± 0.025` | **`0.0141`** / **`0.0091`** / `1.0000` |
| `no_aeroelastic` | 1000 | `0.256 ± 0.063` | `1.373 ± 0.876` | `0.026` | `0.394 ± 0.123` | **`<1e-4`** / **`<1e-4`** / `1.0000` |

- **追加 `strict_v2` アブレーション（10 シード `42..51` × 1,000 評価）**:
  - `full_milcy`（Best `0.3350`, QD `5.994`, Cov `0.0991`）に対し、**`no_perturbation` は有意に劣化**（Best `0.3304`, QD `5.114`, Cov `0.0870`; Holm $p = 0.0340 / 0.0013 / 0.0060$, Cliff's $\delta = +0.680 / +0.940$）。
  - 一方 **`no_surrogate`**（Best `0.3303`, QD `6.083`, Holm $p = 0.1078 / 0.9454$）および **`no_mcts`**（Best `0.3344`, QD `5.768`, Holm $p = 0.7623 / 0.9454$）は `strict_v2` 下でも統計的有意差は未達であり、サロゲート学習はラン当たり wall time を約 2.6 倍（約 71 s vs 27 s）増加させる。
- **強いベースラインとの比較（`[6-2]`）**: `full_milcy` は `cma_es` を QD・Coverage で有意に上回る（Cliff's $\delta = +0.970 / +0.963$, Holm $p < 10^{-4}$）一方、**`cma_me` は `full_milcy` を QD（`7.515` vs `5.785`, Cliff's $\delta = -0.980$, Holm $p < 10^{-4}$）および Coverage（`0.132` vs `0.095`, $\delta = -0.990$, Holm $p < 10^{-4}$）で有意に上回った**（Best は有意差なし、Holm $p = 0.1736$）。この結果はネガティブ所見として誠実に開示し、探索バックエンドとして CMA-ME の優位性を認める。
- **マルチフィデリティアブレーション（`[6-3]`）**: 剛体翼学習→空力弾性正規再評価の **`no_aeroelastic`** が最大級の劣化（Best `0.256`, QD `1.373`, Cov `0.026`, Holm $p < 10^{-4}$, Cliff's $\delta = +1.000$）を示し、続いて **`no_stage25`**（Best/QD とも有意、Holm $p = 0.0141 / 0.0091$）、**`no_calibration`**（Best のみ有意、Holm $p = 0.0049$）が寄与を確認した。
- **モデル不確実性アンサンブル（`[5-2]`、`60 機 × 23 モデル`, `--seed 42`）**: 非 strict では対公称平均 Kendall $\tau = 0.9200$（最小 `0.7175`）、全ペア平均 $\tau = 0.8764$、公称 vs `q10` $\tau = 0.8610$。`strict_v2` では対公称平均 $\tau = 0.7051$（$\ge 0.70$ を辛うじて達成）、全ペア平均 $\tau = 0.5639$、公称 vs `q10` $\tau = 0.8413$（公称スコアが `0.208–0.245` に密集するため一部事後サンプルで順位逆転あり）。目的関数 OAT 感度（30 機・$\pm 50\%$）は全 14 摂動で $\tau \ge 0.9954$・top-1 保存。
- **3D 低 AR 見かけ質量影響（`[2-3]`・Issue `#173` Kirchhoff コリオリ反映後、`--seed 42`）**: 6DoF 運動方程式の対角並進・回転付加質量と Kirchhoff コリオリ結合（$-\boldsymbol{\omega} \times (\mathbf{M}_{\text{add}} \mathbf{v})$ および $-\boldsymbol{\omega} \times (\mathbf{I}_{\text{add}} \boldsymbol{\omega})$）を反映した現行 HEAD (`4ec6839`) の再評価では、非 strict（32 機）で平均 $m_{yy,\text{add}}/m = 0.94$、飛距離変化 `+0.187 m (+1.70%)`、距離順位 $\tau = 0.9960$ / $\rho = 0.9996$（スコア $\tau = 0.8105$ / $\rho = 0.9329$）、`strict_v2`（37 有効機）で平均比率 `0.90`、飛距離変化 `+0.158 m (+2.02%)`、距離順位 $\tau = 0.8679$ / $\rho = 0.9474$（スコア $\tau = 0.8589$ / $\rho = 0.9580$）となり、飛距離・スコアとも高順位相関が保存された。なお、非定常ポテンシャル流の Munk モーメント項（$-\mathbf{v} \times (\mathbf{M}_{\text{add}} \mathbf{v})$）は定常 VLM のピッチングモーメント $C_{m_\alpha}$ との二重計上を避けるため現行モデルには含めておらず、純粋な非定常分離モデルへの拡張は今後の課題とする。
- **到達可能ニッチ推定（`[6-4]`、10,000 機一様ランダムコンパイル）**: 非 strict で Tier-0 通過 `9,871/10,000`（`98.71%`）・占有 `28/216` ビン（`13.0%`）、`strict_v2` で通過 `1,708/10,000`（`17.08%`）・占有 `4/216` ビン（`1.85%`、安定度スライス固定の下限推定）。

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
  - **単調性・静安定勾配の一致と点別 $C_m$ 符号の限界**: 両機体とも $4^\circ \to 8^\circ$ で $C_L$ は単調増加（`cl_monotonic_agree = true`）、ピッチングモーメント勾配 $\Delta C_m / \Delta \alpha < 0$（静安定方向）も CFD・VLM ともに 2/2 機体で符号一致（`cm_slope_sign_agree = true`）し、`ref_classic_dart`（$\Delta C_m = -0.0113$）が `ref_balanced_glider`（$\Delta C_m = -0.0023$）より強い静安定性を持つ序列も再現された。一方で、**点別 $C_m$ 符号一致率は 4 ケース中 2 ケース（50%）**にとどまり、`ref_balanced_glider` では CFD が負（$-0.0076, -0.0099$）であるのに対し VLM が正（$+0.0015, +0.0011$）へ反転している。また本 JSON の生成元コミットは `558f839`（旧校正スナップショット）であり、最新校正・高解像度 $y^+ \lesssim 1$ メッシュでの再検証は GitHub Issue `#87` にて追跡中である。
- **解像度・$y^+$ に関する誠実な制約開示（VM-Constrained Mesh Caveat）**:
  - 本スポット検証は VM 計算資源制約（2 コア / 6.6 GiB RAM / 3.9 GiB `/tmp`）下で `block_res = (32, 22, 22)`・`surf_levels = (4, 5)`・`n_layers = 6`（約 5.1 万〜5.2 万セル）の粗〜中解像度メッシュにより実行している。
  - 壁面 $y^+$ は平均 `23.3–24.7`・最大 `48.3–49.7` であり、`kOmegaSSTLM` 遷移モデルの厳密な壁面解像要件（$y^+ \lesssim 1$）を大きく超過している（特に $\alpha = 4^\circ$ での CFD $C_D$ 低下と VLM $C_D$ との乖離には粗格子・高 $y^+$ による摩擦抗力過小評価が寄与し得る）。したがって本データは精密な壁面解像ベンチマークではなく、新 80g/m²・無切断 4-Valent 機体に対する方向性・静安定符号の実機スポット検証として位置付ける（精密な $y^+ \lesssim 1$ / GCI / `pimpleFoam` 検証には `tools/run_openfoam_vv_suite.py` を多コア計算機上で実行すること）。

### 5.6 監査で特定されたモデル限界・ネガティブ結果の誠実な開示（Scope & Negative Results）

論文本文では、本フレームワークを **「純粋 A4 無切断 4-valent 折紙表現 + 決定論的 6DoF MAP-Elites 探索基盤」** として誠実に位置付け、以下の未達・ネガティブ結果を明示します。

- **CFD 格子非相似性・壁面モデル限界**: ASME 3 格子（`grid_coarse_asme` / `grid_medium_asme` / `grid_yplus_refined`）は境界層数 `n_layers` や精細化比（$r_{21}=1.451, r_{32}=1.813$）が一様相似ではなく、`nutLowReWallFunction` 境界条件に対して最大 $y^+ > 1$ が残存するため、漸近格子収束（特に発散型 $C_D$・振動型 $C_m$）は未証明である。
- **VLM 解像度振動（Stage 2 `8x4` / `build_polar` 単体既定 `10x5` vs Stage 2.5・4 `12x6`）と垂直尾翼デッドゾーン**: 探索段 Stage 2 の `8x4` VLM（なお `build_polar` 単体既定解像度は `10x5`）と高忠実度 Stage 2.5・4 の `12x6` VLM 間に系統的な解像度差が存在し、Stage 2.5 再評価で順位逆転を抑止している。また VLM 横方向安定微係数の垂直パネル寄与は $|n_z| \in [0.55, 0.80]$ のランプ関数（意図的トレードオフ `TO-A2`）に依存するため、$|n_z| \le 0.55$ に相当する浅いウィングレット／上反角領域（`winglet_angle_deg <= 33.37°`, $\arcsin(0.55) \approx 33.37^\circ$）は不感帯となる。
- **LOAO 順位改善ゼロ・MCTS 1-bin 縮退・GP サロゲート負の $R^2$**: 真の 7-fold LOAO では $L/D$ Spearman $\rho = 0.818$（Raw VLM と同等で順位改善ゼロ）であり、既定予算下での MCTS ブートストラップは単一行動ビンへ縮退し得る点、および RBF/GP サロゲートのアウトオブサンプル決定係数 $R^2 = -0.22$（順位フィルタ補助に留まる点）を負の結果として隠さず記載する。

### 5.7 最適化失敗事例・棄却要因の分類およびモデル変更感度（Failure Modes & Model Sensitivity）

探索空間における候補棄却の構造と、空力モデル改訂に対するスコア感度を以下の通り誠実に開示します。

1. **Tier 0・抗チート・物理評価における棄却要因の分類**
   - **Tier 0 折紙・幾何制約棄却（`milcy/origami/adapter.py`）**:
     1. *純粋 A4 物理規約違反*: `paper_gsm` が `[79.0, 81.0]` 外、`nose_ballast_g != 0.0`、または `grain_angle_deg != 0.0` の候補。
     2. *計算折紙法則違反*: 川崎・前川定理違反（`angle_tol_deg = 1.5°` 超過または $|M - V| \ne 2$）および Gallivan 紙厚曲げ半径下限超過。
     3. *3D 層順序・自己貫通違反*: `domain.py` の `assign_layers()` による層順序循環（`has_cycle`）・`taco_tortilla_violations`、`_TIER0_LAYER_ALPHA = 0.30` での 3D 厳格自己貫通、`strict_v2=True` 時の `detect_hinge_layer_penetrations` および積層上限超過（`max_layers > 20`）。
     4. *縮退寸法・重心異常*: 質量・翼面積・翼幅・翼弦の非正値または非有限値、重心 $x_{\text{CG}}$ の A4 全長外逸脱。
   - **Stage 2 物理・空力弾性・抗チート棄却/減点（`milcy/aero/benchmark.py`, `milcy/interfaces.py`）**:
     1. *VLM 縮退メッシュ棄却*: 揚力面パネル数が不足する幾何構成。
     2. *空力弾性座屈ゲート*: 代表荷重（$10\text{ m/s}$）下の非伸縮エラスティカ翼端たわみ比 `tip_ratio > 0.60` で即棄却（`0.25 < tip_ratio <= 0.60` では連続剛性ペナルティ `exp(-2.5 * (tip_ratio - 0.25))`）。高アスペクト比側で支配的な棄却要因となる。
     3. *飛行発散・墜落棄却*: 6DoF 積分中の数値発散（`Flight diverged`）または墜落（`Flight crashed`）。
     4. *エネルギー保存・物理抗チート*: 最高高度が力学エネルギー上限 $h_0 + v_0^2/(2g) + 0.5\text{ m}$ を超過、または平均水平速度が $v_{\max,\text{windless}} = \sqrt{v_0^2 + 2gh_0} + 0.5\text{ m/s}$ を超過した場合に `deterministic_score = 0.0` とする。
     5. *連続抗チート減点*: 水平射出時の過大ズーム上昇（$6\text{ m/s}$ で $+0.35\text{ m}$ 超、$10\text{ m/s}$ で $+0.55\text{ m}$ 超の失速誘発上昇）、バウンス `1/(1 + 2b)`、過大ロール角 $> 45^\circ$、低空スキミング（`ground_skim_fraction > 0.15`）、タイムアウト（`0.85`）。前縁多層折り・過大キャンバー側では Gallivan 拘束・自己貫通およびズーム上昇失速が主要な失敗モードとなる。

2. **モデル変更感度（`f61aff1` 前後での参照機体スコア大変動）**
   - Commit `f61aff1`（VLM 束縛渦の中点自己誘導項の除去＋21 ケース統一再校正）および後続の `dfd85bf`（プリズム境界層最適化による 21 ケース再校正）の適用前後で、手設計参照機体の評価スコアが大きく変動した。`paper_benchmarks.json`（`eb1fc47` dirty tree 生成）と現行 HEAD（`4d00952`）の同一参照 3 機体比較は以下の通りである:

| 参照機体 | `eb1fc47` (`f61aff1` 前) Composite (Low / Mid) | 現行 HEAD `4d00952` (`f61aff1`+`dfd85bf` 後) Composite (Low / Mid) | 現行 HEAD 安定要因 (`cm_alpha` / `static_stability_factor` / `pert_worst`) |
| :--- | :---: | :---: | :--- |
| `ref_classic_dart` | `0.2502` (`5.07 m` / `8.72 m`) | **`0.3393`** (`5.61 m` / `10.07 m`) | $C_{m_\alpha} = -0.1032$, `stab_factor = 1.0000`, `pert_worst = 0.5080` |
| `ref_balanced_glider` | `0.6282` (`9.02 m` / `14.81 m`) | **`0.0544`** (`7.97 m` / `10.67 m`) | $C_{m_\alpha} = -0.0147$, `stab_factor = 0.1602`, `pert_worst = 0.1513` |
| `ref_wide_glider` | `0.6237` (`9.24 m` / `15.69 m`) | **`0.0033`** (`6.69 m` / `9.46 m`) | $C_{m_\alpha} = -0.0041$, `stab_factor = 0.0125`, `pert_worst = 0.0330` |

   - **変動メカニズムと限界**: `ref_balanced_glider` は現行 HEAD でも名目飛行スコア `nominal_score = 0.8264`（Low `7.97 m` / Mid `10.67 m`）を維持しているが、VLM 束縛渦誘導修正および `x_ac_shift_c` 再校正により $C_{m_\alpha} = -0.0147$ と中立安定境界近傍へ移動した結果、静安定ゲート（`static_stability_factor = 0.1602`）および $\Delta C_{m0} = \pm 0.005$ 摂動ゲート（`perturbation_worst_score = 0.1513`）で強い乗算減点を受け、Composite が `0.6282` → `0.0544`（約 `-91%`）へ急落した（`ref_wide_glider` も同様の機序で `0.6237` → `0.0033`）。一方、十分な静安定余裕を持つ `ref_classic_dart`（$C_{m_\alpha} = -0.1032$）は `0.2502` → `0.3393` へ上昇した。この事実は、中立安定近傍のグライダー形状が VLM 離散化や CFD 校正の微小な空力中心シフト（$\Delta x_{\text{ac}}/c \sim 1\text{--}2\%$）に対して極めて高いスコア感度を持つことを示しており、探索結果の比較は必ず同一モデルコミット・同一校正ファイル下で実施する必要がある（`eb1fc47` の §5.4 結果の HEAD 再実行は Issue `#81` にて管理）。

### 5.8 解析解照合・失敗境界（手折り公差／湿度）および計算コスト実測 (`analytical_verification.json`, `failure_boundary_report.json`, `compute_cost_benchmark.json`)

1. **数値検証（解析解照合, `docs/data/analytical_verification.json`, `tools/eval_analytical_verification.py`）**:
   - **3D VLM 揚力傾斜 vs Helmbold 低〜高 AR 理論式**: アスペクト比 $\text{AR} = 12$ 平板翼（`24×6` 格子）において VLM $C_{L\alpha} = 5.1320\text{ rad}^{-1}$、Helmbold 理論値 $5.3227\text{ rad}^{-1}$（相対誤差 **`3.58%`**、Oswald 効率 $e = 0.8834$）を確認した。
   - **6DoF 平衡滑空軌道 vs 解析解**: 定数極曲線（$C_L = 0.40, C_D = 0.05, h_0 = 3.0\text{ m}$）において理論滑空距離 $R = h_0 (L/D) = 24.000\text{ m}$ に対しシミュレーション `24.0011 m`（相対誤差 **`0.004%`**）、滞空時間 `8.5816 s` vs `8.5820 s`（相対誤差 **`0.004%`**）を確認した。
2. **手折り公差・湿度剛性低下に対する失敗境界 (`docs/data/failure_boundary_report.json`, `tools/eval_failure_boundary.py`)**:
   - **手折りエレボン／上反角ガウス誤差スイープ**（参照 3 機体 × 各水準 36 試行, $\sigma \in \{0, 1, 2, 3, 5\}^\circ$）: 無墜落率（`crash_free_rate`）は `1.0000 → 1.0000 → 0.6667 → 0.5556 → 0.3611`、平均 Composite は `0.2216 → 0.2122 → 0.1805 → 0.1609 → 0.1129` へ単調低下し、**手折り角度誤差 $\sigma \approx 2^\circ$ が安定滑空の急落境界**であることを定量化した。
   - **湿度による紙ヤング率保持率スイープ**（`1.00, 0.85, 0.70, 0.50`）: 翼端たわみ比平均は `0.5738 → 0.6750 → 0.8196 → 1.1475` へ増大し、保持率 `0.85` 以下で現行座屈ゲート（`tip_ratio <= 0.60`）の通過率が `1.0 → 0.0` へ低下する。
3. **現行 HEAD 計算コスト実測 (`docs/data/compute_cost_benchmark.json`)**:
   - `stage1_origami_compile` 中央値 `12.56 ms`、`stage2_vlm_8x4` `4.06 ms`、`stage2_full_deterministic` `7.06 ms`（1 迎え角 OpenFOAM 比約 **`42,516x`** 高速）、`stage2_5_high_fidelity` `8.36 ms`、`stage4_robustness_16` `14.53 ms`（可視化: `docs/figures/fig8_compute_cost_tradeoff.png`, `docs/figures/fig9_archive_illumination.png`）。
