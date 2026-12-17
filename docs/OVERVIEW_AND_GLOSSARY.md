# Milcy-algorithm 1-Page Overview & Glossary

本ドキュメントは、第三者が **約 5 分で `Milcy-algorithm` の全体像・主要結果・専門用語を把握する** ための 1 ページ概要と内部用語集である。

---

## 1. 1 ページ概要（5 分でわかる Milcy-algorithm）

**目的**: 1 枚の純粋な A4 コピー用紙（`80 g/m²`、接着・切り込み・バラスト `0.0 g` なし）から手折り可能な紙飛行機を対象に、**シミュレーション内（in simulation）** で高性能かつ多様な設計レパートリを自律探索する **Quality-Diversity (QD / MAP-Elites / CMA-ME)** フレームワークである。

**設計上の核心**: 従来の経験式 6DoF サロゲートを排し、折り紙展開図から物理制約（川崎・前川定理、Gallivan 紙厚限界、自己貫通・把持制約、および `strict_v2` 時のヒンジ層貫通・積層上限 20 層検査；非 strict モードでは無切断 4-Valent 対角エレボンガセットも対応）を通過した **3D メッシュを直接 3D 渦格子法（VLM）へ投入**し、OpenFOAM 3D 粘性 CFD で 4 パラメータ校正した単一正本（SSOT）空力モデルと決定論的 6DoF RK4 積分器で評価する。

### 主要結果 3 行サマリー（すべて in-simulation 実測値）

1. **現行 HEAD `strict_v2` 多シード QD ベンチマーク（`docs/data/paper_benchmarks.md` および §5.4.2）**: 現行クリーンツリー（`4ec6839`, `strict_v2=True`, 10 シード × 150 評価・7 変種・予算厳密一致）では、`cma_me` が Best `0.278 ± 0.005` / QD `3.992 ± 0.449`、`full_milcy` が Best `0.274 ± 0.007` / QD `2.815 ± 0.503` を達成し、`random_search`（Best/QD `0.000`, Holm $p = 0.0015$, Cliff's $\delta = +1.00$）および手設計 3 参照機体（`0.204–0.218`）を大きく上回った。低予算（150 評価）では `no_surrogate` が QD で有意に劣化（Holm $p = 0.0330$）する一方、高予算（§5.4.2: 20 シード × 1,000 評価）では `cma_me` が `full_milcy` を QD で有意に上回り（`7.515` vs `5.785`, Holm $p < 10^{-4}$）、`no_surrogate`・`no_mcts` は有意差未達、`no_aeroelastic`・`no_stage25`・`no_perturbation` が有意に寄与した。
2. **多忠実度 CFD 校正・V&V・解析解照合（`docs/data/openfoam_calibration_report.json`, `cfd_vv_csg_report.json`, `analytical_verification.json`）**: 統一純粋 A4・CSG 水密 STL の 7 機体 21 ケース OpenFOAM `kOmegaSSTLM` による 4 パラメータ校正（境界張り付き 0）で 7-fold LOAO CV の $C_D$ RMSE を `0.0153 → 0.0050`、$C_m$ 符号一致率を `76.2% → 85.7%` へ改善し、123 万セル ASME 3 格子 GCI で $C_D$ 単調収束（$\text{GCI}_{\text{fine}} = 2.46\%$）を達成した（$C_m$ 振動収束・局所 $y^+ > 1$ は未解消課題として開示）。さらに解析解照合で VLM（AR=12, Helmbold 差 `3.58%`）と 6DoF 平衡滑空（距離・滞空時間誤差 `0.004%`）の数値検証を完了した。
3. **実機検証ステータス（Scope 限定）**: 上記はいずれも **シミュレーション内（in simulation）** の検証結果であり、実機での物理的優位性は屋内 A4 実機飛行試験（GitHub Issue `#74`、最低 4 vs 4 設計の設計レベル検定）にて検証予定である。

---

## 2. パイプライン全体像

![Milcy-algorithm パイプライン全体像](figures/fig1_pipeline.png)

> 図ファイル: [`docs/figures/fig1_pipeline.png`](figures/fig1_pipeline.png)（パイプライン図、ベンチマーク比較図、CFD 検証図、3D アーカイブ照明図 `fig9_archive_illumination.png` は `docs/figures/` に格納）

| ステージ | モジュール | 役割と主要仕様 |
| :--- | :--- | :--- |
| **Stage 1（折り紙生成・Tier 0）** | `milcy/origami/` | `6〜24` 工程（コンパイラ出力 `9〜19` 工程）パラメトリック文法＋MCTS。川崎・前川定理、Gallivan 紙厚限界、把持・自己貫通・`strict_v2` ヒンジ層貫通検査（Tier 0）を通過した 3D メッシュと慣性テンソルを生成。 |
| **Stage 2（3D VLM + 6DoF + MAP-Elites / CMA-ME）** | `milcy/aero/`, `milcy/search/` | 3D メッシュ直接 VLM（OpenFOAM 4-param 校正）＋決定論的 6DoF RK4（無風水平射出 $6 / 10\text{ m/s}$, 高度 $1.5\text{ m}$, 摂動重み $0.25$）＋準静的エラスティカ。`6×6×6 = 216` ニッチ（翼面荷重 `[0.14, 0.24]`、静安定余裕 `[0.00, 0.30]`、AR `[0.62, 1.25]`）を MAP-Elites + SAIL または CMA-ME で探索。 |
| **Stage 2.5（高忠実度再評価）** | `milcy/aero/benchmark.py` | 探索段の `8×4` VLM 格子と高忠実度 `12×6` 格子の解像度差による順位逆転を抑止するため、上位エリートを `12×6` VLM で再評価。 |
| **Stage 3（局所トリム最適化）** | `milcy/trim/nelder_mead.py` | 上位エリートのエレボン角 `[-4°, +8°]`・上反角 `[0°, +8°]` を Nelder-Mead 法で連続最適化。 |
| **Stage 4（多次元頑健性評価）** | `milcy/eval/robustness.py` | Dryden 乱流・射出ロール/ヨー摂動・高ピッチ投射回復を 16 フライト一括バッチで評価。 |
| **CFD 校正・V&V** | `milcy/cfd/`, `tools/` | CSG 水密薄肉 STL（`0.8 mm`）生成、OpenFOAM `kOmegaSSTLM` 実行、4 パラメータ MAP-Huber 校正、ASME V&V 20 GCI・`pimpleFoam` 監査・解析解照合・失敗境界解析。 |

---

## 3. 内部用語・設計トレードオフ集 (Glossary)

### コアアルゴリズム・検証用語

| 用語 | 定義 |
| :--- | :--- |
| **MAP-Elites / CMA-ME** | 行動記述子（BD）空間を離散格子（`6×6×6 = 216` セル、`config/milcy_map_elites.yaml`）に分割し各ニッチで最高性能個体を保持する QD 探索。`full_milcy` は SAIL 付き MAP-Elites、`cma_me` は共分散適応エミッタを備え `strict_v2` 下で最高 QD を達成する。 |
| **SAIL** | *Surrogate-Assisted Illumination*（Gaier et al., 2018）。RBF/GP サロゲート（`milcy/search/surrogate.py`）の UCB 値で候補を事前スクリーニングし、選ばれた有望候補のみ物理評価してアーカイブ登録する仕組み。 |
| **Tier 0 (`strict_v2`)** | 空力計算へ進む前の物理折り畳みゲート（`milcy/origami/adapter.py`, `compiler.py`）。川崎・前川定理、Gallivan 紙厚曲げ限界、把持キール最小高さ（$\ge 8\text{ mm}$）・層数（$\ge 2$ 層）、自己貫通、空力弾性剛性（`tip_ratio <= 0.60`）に加え、`strict_v2=True` ではヒンジ層貫通検査と積層上限（`max_layers <= 20`）を適用する。 |
| **4-Valent ガセット** | 紙に切り込みを入れずにエレボン（後縁舵面）を上反・下反させるため、翼後縁の 4 本の折り線が 1 頂点で交わる無切断・剛体折り可能な三角ガセット構造（`gap = 0.000 mm`, `allow_elevon_slit = False`）。`strict_v2=True` ではヒンジ層貫通保護のため有翼機体の対角エレボンが制限される。 |
| **SSOT** | *Single Source of Truth*（単一正本）。設定値は `config/milcy_map_elites.yaml`、評価契約は `milcy/interfaces.py`、付着流空力式は `milcy/aero/aero_model.py` に集約し、モジュール間の数式・定数ドリフトを禁止する設計原則。 |
| **GCI (ASME V&V 20)** | *Grid Convergence Index*。粗・中・密の 3 格子（細分化比 $r \ge 1.3$）から Richardson 外挿により CFD の離散化誤差帯を定量化する標準手順（Celik et al., 2008）。 |
| **LOAO CV** | *Leave-One-Airframe-Out Cross-Validation*。CFD 校正（`milcy/cfd/calibration.py`）において、同一機体の全迎え角条件をまとめてテスト側へ除外するグループ交差検証。未見機体への汎化性能を測る。 |
| **CVaR / Minimax 摂動ゲート** | Stage 2 のスコア算出において、無風名目条件に加えてモデル摂動 3 ワーストケース（$\Delta C_{m0} = -0.005$ 低速側、$+0.005$ 中速側＋ロール/ヨートリム摂動）の最悪値に重み $w = 0.25$ を課す頑健化ゲート。 |

### 設計トレードオフ ID（`TO-*`）

| ID | 概要（`docs/PAPER_VERIFICATION_AND_LIMITATIONS.md` 準拠） |
| :--- | :--- |
| **TO-01, TO-03** | 初期監査時の旧トレードオフ整理番号（現行 v1 凍結仕様では後続 ID へ統合・整理済みであり、現行コードベースでは個別オプションを持たない）。 |
| **TO-02** | **VLM 微小面ガード**: `milcy/aero/vlm.py` の `3 mm` 絶対最小翼弦・ウィングレット下限を維持し、手折り不能な極小面（例: `0.5 mm`）の不要パネル化を防止。 |
| **TO-04 (`TO-004`)** | **失速後ブレンドおよび Stage 2 摂動ゲート**: `milcy/aero/aero_model.py` の OpenFOAM 校正連動 Polhamus＋Hoerner 失速後ブレンド、および Stage 2 の 3 ワーストケース摂動ゲート（重み $w = 0.25$）を維持。 |
| **TO-05** | **空力弾性ゲート**: `milcy/aero/aeroelastic.py` の一様断面剛性 `EI`・Cosserat 非伸縮エラスティカによる `tip_ratio <= 0.60` ゲートを維持。 |
| **TO-06 (〜TO-08)** | **探索・評価・V&V 契約**: 物理評価回数基準のベンチマーク予算、一様箱 `random_search` 比較、MAP-Elites の `eps` ヒステリシス（`milcy/search/grid.py`）、および V&V 欠損時に `None`/`invalid` を明示返却する契約を維持。 |
| **TO-09 / TO-A2** | Stage 4 の既定挙動凍結（`apply_stiffness_penalty` / `speed_specific_flex` はオプトイン提供）、および VLM 垂直面寄与の $|n_z| \in [0.55, 0.80]$ ランプ関数（$\le 33.37^\circ$ の浅いウィングレット不感帯を明示）。 |

### 主要内部イシュー・修正識別子（`ISS-*`）

| ID | 内容と該当モジュール |
| :--- | :--- |
| **ISS-101 / ISS-102** | `milcy/origami/compiler.py`: 2.5D 折り畳みリプレイ時の反転層 M/V 符号反転処理（`ISS-101`）と、多工程での前川違反および `fc=5, 6` 機首折り線異常の非隠蔽監査（`ISS-102`）。 |
| **ISS-107** | `milcy/origami/genome.py`: 左右エレボンがキール面（$z_{\text{keel}}$）を跨いで反対側へ侵入しないようにする幾何制約。 |
| **ISS-205** | `milcy/aero/vlm.py`: 急角度ウィングレットの誤分類を防ぎつつ、低角度ウィングレットを統一パネル化する処理。 |
| **ISS-304 / ISS-602** | `milcy/aero/flight_6dof.py`: 付着流・失速後ブレンドのスカラ高速経路における `cl_max=NaN` 伝播と SSOT パリティ保証。 |
| **ISS-305** | `milcy/origami/adapter.py`: Shapely シルエット面積（`wing_area_m2`）を翼面積 SSOT として再利用する修正。 |
| **ISS-801** | `milcy/origami/layout.py`: 垂直ウィングレット保持＋厳格無切断対角エレボン＋閉形式 4-Valent 剛体ガセットの導入。 |
| **ISS-802** | `milcy/interfaces.py`: 純粋 A4 `80 g/m²`・完全無バラスト（`nose_ballast_g = 0.0`）ポリシーの強制。 |
| **ISS-M03** | `docs/data/cfd_vv_phase_b_report.json`: OpenFOAM $\alpha = 12^\circ$ の 3 格子検証および非定常 `pimpleFoam` 比較ランの識別子。 |

---

## 4. 関連ドキュメントへのナビゲーション

- 研究位置付け・先行研究比較・RQ: [`docs/RELATED_WORK_AND_RQ.md`](RELATED_WORK_AND_RQ.md)
- 数式–コード 1対1 対応表: [`docs/METHODS_EQUATION_MAP.md`](METHODS_EQUATION_MAP.md)
- CFD V&V・限界開示・実機試験プロトコル: [`docs/PAPER_VERIFICATION_AND_LIMITATIONS.md`](PAPER_VERIFICATION_AND_LIMITATIONS.md)
- 多シードベンチマーク実測表: [`docs/data/paper_benchmarks.md`](data/paper_benchmarks.md)
