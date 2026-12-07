# Milcy-algorithm アーキテクチャ & 物理忠実・高効率ロードマップ

本ドキュメントは `minetan1229/Milcy-algorithm` の現行アーキテクチャ、物理忠実度と計算効率のトレードオフ、および今後の導入アイデア・最適化計画をまとめた設計リファレンスです。

---

## 1. 現行アーキテクチャ全体像

`Milcy-algorithm` は、[`minetan1229/air_simulation`](https://github.com/minetan1229/air_simulation)（`v1-frozen`）から責務を分離し、**「3D 折り紙メッシュ → 3D 渦格子法 (VLM) による直接空力計算 → エネルギー受動バッチ 6DoF 積分 → 3D MAP-Elites」**の 4 ステージ構成で紙飛行機の形態創発を行う Quality-Diversity (QD) パイプラインです。

### 4 ステージ処理パイプライン

```text
[Stage 1: milcy/origami/]
  ParametricOrigamiConfig (機首・キール・主翼・ノーズバラスト)
    -> 9〜17工程（Tier 0 許容 6〜24工程）OrigamiGenome + 2.5D/3D 折り畳みメッシュ (FoldedFace.poly3d)
    -> Tier 0 物理ゲート (川崎・前川定理 / Gallivan 紙厚限界 / 3D 自己貫通 / キール把持)
    -> MCTS (UCB1-Tuned) による初期骨格シード生成
        |
        v
[Stage 2: milcy/aero/ + milcy/search/]
  VLMSolver (構造化スパン×コード格子, 馬蹄渦 AIC + 後流ダウンウォッシュ, CPU/CUDA)
    -> VLMPolar キャッシュ (CL, CDi, Cm, Cl0, Cn0, 静安定余裕)
    -> LightweightFlight6DoF.simulate_batch (エネルギー受動 RK4, dt<=0.002s, 低速6m/s・中速10m/s)
    -> 3D MAP-Elites (翼面荷重 [0.18,0.34] × 静安定余裕 [0.10,0.65] × アスペクト比 [0.75,1.85], 6×6×6 = 216 ニッチ)
        |
        v
[Stage 3: milcy/trim/]
  NelderMeadTrimOptimizer (上位 top_k エリートのエレボン角・上反角を有界最適化)
        |
        v
[Stage 4: milcy/eval/ -> tools/]
  RobustnessEvaluator (Dryden 乱流×5 + 射出ジッター×4 + 高ピッチ18°回復×1 + 手折り非対称×2 + CGシフト×2 + 複合外乱×2 = 16フライト一括バッチ)
    -> summary.json / elite_rank*.json
    -> tools/view_milcy_elite.py (Three.js 3Dビューア) / tools/generate_printable_a4.py (印刷用A4展開図)
```

### モジュール責務一覧

| モジュール | 主要クラス・関数 | 責務 |
| :--- | :--- | :--- |
| `milcy/interfaces.py` | `AircraftCandidate`, `AirframeGeometry`, `EvaluationMetric`, 各 `Protocol` | データ契約・速度定数（`6.0 / 10.0 m/s`）・抗チート評価式 `deterministic_score` の単一正本 |
| `milcy/origami/` | `OrigamiAdapter`, `ParametricOrigamiCompiler`, `Sequential2DOrigamiKernel`, `MCTSOrigamiGenerator` | パラメトリック折り紙コンパイル、2.5D/3D 展開、Tier 0 幾何検証、MCTS 探索 |
| `milcy/aero/backend.py` | `ComputeBackend`, `resolve_backend` | NumPy (CPU) / CuPy (CUDA GPU) の共通テンソル抽象化（`--device auto\|cpu\|cuda`） |
| `milcy/aero/vlm.py` | `VLMSolver`, `VLMPolar`, `extract_vlm_panels_from_faces` | 3D 折り紙メッシュ直接 VLM 空力計算 |
| `milcy/aero/flight_6dof.py` | `LightweightFlight6DoF`, `quaternion_from_euler`, `euler_rates_from_body_omega` | エネルギー受動・単位クォータニオン `(B, 13)` ベクトル化 6DoF RK4 積分器 |
| `milcy/aero/benchmark.py` | `DeterministicFlightBenchmark` | 無風水平射出ベンチマーク、ポーラキャッシュ、バッチ評価 |
| `milcy/search/` | `MAPElitesEngine`, `MAPElitesGridArchive`, `mutate_parametric_config` | 3D 行動空間アーカイブ、島モデル / バッチ探索、パラメトリック変異 |
| `milcy/trim/nelder_mead.py` | `NelderMeadTrimOptimizer` | 有界 Nelder-Mead シンプレックス法（停滞時リスタート付き） |
| `milcy/eval/robustness.py` | `RobustnessEvaluator` | Stage 4 16 フライト一括頑健性評価 |
| `milcy/cfd/` | `export_candidate_to_stl`, `generate_openfoam_case`, `fit_parsimonious_cfd_calibration` | 薄肉 STL 出力、OpenFOAM `kOmegaSSTLM` ケース生成、VLM 校正（`config/cfd_calibration.json`） |
| `milcy/cli.py` | `run_pipeline`, `main` | CLI エントリーポイント・`summary.json`（`qd_score` / `config_snapshot`）・アブレーション CLI フラグ（`--no-surrogate`/`--no-mcts`/`--no-trim`/`--perturbation-weight`） |
| `tools/` | `view_milcy_elite.py`, `tools/generate_printable_a4.py`, `export_origami_stl.py`, `calibrate_from_openfoam.py`, `verify_elites_with_cfd.py` | 3D HTML ビューア、A4 印刷展開図、STL/CFD 校正・スポット監査 CLI |

### 物理・数値の不変条件（AGENTS.md 準拠）
- **座標系**: `+X` 前方（機首）、`+Y` 上向き（揚力）、`+Z` 右（スパン方向）の右手系。回転行列 $R = R_y(\psi) R_z(\theta) R_x(\phi)$。
- **方向静安定**: `+Y` 上向き系では正のヨー角が左向きのため、風見鶏安定は **`cn_beta < 0`** が必須。
- **エネルギー受動性**: 迎え角は符号保持 `atan2(-vy, vx)`、抗力は相対風速逆向き `-D * v_hat` により、後退気流でも無風下で $\mathbf{F}_{\text{aero}} \cdot \mathbf{v}_{\text{body}} \le 0$ を保証。
- **抗チート評価**: 墜落・発散の 0 点化、バウンス・過大ロール・地面スレスレ滑空（`ground_skim_fraction`）への連続ペナルティ、退化メッシュ（パネル `< 2`）の棄却。

---

## 2. 物理忠実度 × 計算効率の課題整理

現行設計は「Tier 0 ゲート → VLM キャッシュ → バッチ 6DoF」の階層化により高い探索効率を持つ一方、効率化のための簡略化が以下の物理的抜け道になり得る状態でした。

1. **横・方向安定微係数（$C_{n\beta}, C_{Y\beta}, C_{l\beta}$）の固定値化**: VLM が垂直面（$|n_y| < 0.25$）を除外し、6DoF 側が `cn_beta = -0.08`, `cy_beta = -0.25` を固定使用していたため、キール・ウィングレットの面積や重心からの腕長変化が横・方向安定に反映されない。
2. **慣性テンソル（$I_{xx}, I_{yy}, I_{zz}$）の一様平板近似**: `m * L^2 / 12` 近似のため、多層ノーズ折りや `nose_ballast_g` による質量集中がピッチ慣性 $I_{zz}$ やロール慣性 $I_{xx}$ に反映されない。
3. **単一モデルの近似チート耐性**: 1 点の公称物理モデルのみで最適化すると、モデルの近似誤差（粘性抗力や失速角のズレ、手折り誤差）を突く機体が残りやすい。
4. **ゼロ次トリム探索の非効率**: Stage 3 の Nelder-Mead が物理的な釣り合い角（$C_m(\alpha_{\text{trim}})=0$）を考慮せず現在値近傍から探索するため、少ない反復数では最適トリムに届きにくい。
5. **空力弾性（紙のしなり）と低 $Re$ 速度依存の未接続**: `elastica_cantilever_tip` 等は実装済みだがパイプライン未接続。

---

## 3. 今後導入アイデアの比較（5 つの設計軸）

「計算効率を保ちつつ物理法則を無視させない」ための 5 つのアプローチと適用判断です。

| 方向 | アプローチ | 効率の稼ぎ方 | 物理を守る仕組み | 導入優先度・判断 |
| :--- | :--- | :--- | :--- | :--- |
| **1. サロゲート支援 QD (SAIL型)** | GP / 軽量 MLP で有望・高不確実性候補のみ厳密物理へ送る | 評価回数を 1/5〜1/10 に削減し、1 回あたりの物理をリッチ化 | エリート登録は厳密物理の実測値のみ許可 | **中期（Phase 2）**: 細密 VLM・空力弾性を常時回す段階で有効 |
| **2. モデル摂動のワーストケース最適化 (CVaR / Minimax)** | 粘性抗力・失速角・折り誤差等の摂動アンサンブルで下位/最悪値を評価 | 既存の `simulate_batch` へ並列投入（オーバーヘッド小） | 単一モデルの近似チートや手折り誤差に弱い機体を構造的に排除 | **最優先（Phase 1 導入）**: 既存バッチ構造と最適合 |
| **3. 物理逆算型の表現空間 (Correct-by-Construction)** | $C_m(\alpha_{\text{trim}})=0$ や目標静安定余裕からエレボン・バラストを解析推定 | 墜落・不安定な無駄評価と Nelder-Mead 反復を大幅削減 | 物理釣り合い式を初期解・パラメータ制約へ直接埋め込む | **最優先（Phase 1 導入）**: 実装コスト低・効果大 |
| **4. 微分可能物理ハイブリッド (JAX / PyTorch)** | 離散折り構造は QD、連続変数は自動微分（または `jax.lax.scan` 高速化） | `lax.scan + vmap + jit` で 3000 ステップ Python ループ融合 / 高次元勾配最適化 | VLM 連立方程式（陰関数微分）や平滑 6DoF を計算グラフ化 | **将来（Phase 3）**: 現状の連続変数は 2〜6 次元のためフル導入は過剰。速度壁や 10 次元超の翼面ねじり最適化時に部分導入 |
| **5. Sim-to-Real 校正ループ** | `tools/generate_printable_a4.py` で折った実機テスト結果から残差モデルを校正 | 物理ソルバー自体は軽量維持 | 実測の滞空時間・距離・旋回傾向で $C_{D0}$・紙剛性の系統誤差を補正 | **実機検証フェーズ**: 5〜10 機の実測ログ蓄積後に接続 |

---

## 4. 今回の最適化実装プラン（Phase 1）

現在の NumPy/CuPy 軽量構成と全テスト互換性を維持したまま、以下の 4 項目を実装・回帰テスト固定します。

1. **実メッシュ＋ノーズバラスト由来の慣性モーメント接続（計算コスト増ゼロ）**
   - `milcy/origami/adapter.py` で折りたたまれた 3D 面の面積重み付き質量分布と `nose_ballast_g`（平行軸の定理）から `(Ixx, Iyy, Izz)` を算出し、`AirframeGeometry.inertia_kg_m2` に格納。
   - `LightweightFlight6DoF.simulate_batch` に `inertias_kg_m2` オプション引数を追加（未指定時は従来の平板近似へ後方互換フォールバック）。
2. **キール・ウィングレット幾何に基づく横・方向安定微係数（$C_{n\beta}, C_{Y\beta}, C_{l\beta}$）の物理導出**
   - `milcy/aero/vlm.py` で垂直寄りの面（$|n_y| < 0.25$、キールや高角度ウィングレット）を捨てずに垂直面積・重心からの前後腕長（$x_{\text{cg}} - x_{\text{panel}}$）・垂直尾翼ボリューム比を抽出し、`VLMPolar` に `cn_beta`, `cy_beta`, `cl_beta` を物理導出（`+Y` 上向き系で後方垂直面が大きいほど `cn_beta` がより負に強まる）。
   - `milcy/aero/flight_6dof.py` が固定定数ではなく `VLMPolar` の `cn_beta` / `cy_beta` / `cl_beta` を使用するように接続。
3. **方向 2: モデル摂動ワーストケース（CVaR / Minimax）バッチ評価の導入**
   - `DeterministicFlightBenchmark` に `perturbation_weight`（デフォルト有効、`config/milcy_map_elites.yaml` で調整可能）を導入し、公称条件（6 m/s, 10 m/s）と同じ `simulate_batch` 呼び出し内で **物理モデル誤差・折り誤差摂動**（抗力増＋揚力傾斜/失速余裕低下＋微小初期ピッチ/ロール誤差）を同時評価。
   - 合成スコアを「公称スコアとワーストケース摂動スコアのブレンド」とし、単一モデルの近似チートを抑制。
4. **方向 3: 物理逆算（$C_m(\alpha_{\text{trim}})=0$）による解析的トリム初期解の導入**
   - `milcy/trim/nelder_mead.py` に `estimate_analytical_trim_elevon_deg(polar, mass_kg, speed_mps)` を追加し、巡航揚力係数 $C_{L,\text{cruise}}$ とピッチモーメント釣り合い $C_m(\alpha_{\text{trim}})=0$ から必要エレボン角を解析推定。
   - 初期シンプレックスおよびリスタートアンカーにこの物理逆算解を組み込み、少ない反復数で高品質なトリムへ収束させる。
5. **物理単調性テスト・回帰テストの固定 (`tests/test_audit_regressions.py`)**
   - ノーズバラスト増による $I_{zz}$・重心変化、キール／ウィングレット変化による `cn_beta` 応答、モデル摂動による耐性評価、解析トリム初期解の符号整合性を `pytest` で固定。

---

## 5. Phase 2 最適化実装（空力弾性・島モデル統合・Stage 2.5 高忠実度ゲート）

Phase 1 の物理接続（実メッシュ慣性・横方向安定・摂動ワーストケース・解析トリム）に続き、以下の 3 点を実装・テスト固定済みです。

1. **空力弾性（紙のしなり）接続 (`milcy/aero/benchmark.py`)**
   - `orthotropic_spanwise_modulus` と `elastica_cantilever_tip` を用いて、`10 m/s` 射出時の主翼たわみ比（`aeroelastic_tip_ratio`）・実効上反角増加（`aeroelastic_dihedral_deg`）・過大変形剛性ペナルティ（`stiffness_factor`）を算出して中速フライトおよびスコアへ反映。
2. **`run_batch_iterations` への島モデル・Curiosity・適応変異率統合 (`milcy/search/engine.py`)**
   - バッチ実行経路でも `_select_parent_curiosity`・`record_parent_outcome`・適応変異率・`_migrate_islands` を一貫適用し、GPU/CPU バッチ速度と QD 多様性を両立。
3. **Stage 2.5 高忠実度 VLM 再評価ゲート (`milcy/aero/vlm.py`, `milcy/aero/benchmark.py`, `milcy/cli.py`)**
   - Stage 2 探索は高速 `8×4` 格子を維持しつつ、Stage 3 トリム後の上位 `top_k` エリートのみ `12×6` 細密格子＋速度別 $Re$ ポーラ（`6.0 m/s` / `10.0 m/s`）で再評価（`evaluate_high_fidelity`）して最終出力を検証。

---

## 6. Phase 3 最適化実装（SAIL 型サロゲート支援 MAP-Elites）

追加依存なし（純 NumPy）の GP/RBF カーネル回帰サロゲート（`milcy/search/surrogate.py`）を導入し、`MAPElitesEngine.run_batch_iterations` へ統合済みです。

- **事前スクリーニング**: `ParametricOrigamiConfig` の 10 次元正規化特徴量に対し、候補を `oversample` 倍（既定 3 倍）生成して UCB（$\mu + \kappa \sigma$）で上位 `batch_size - 1` 件＋純探索枠 1 件を選抜してから折り紙展開・VLM・6DoF へ送ります。
- **物理厳守ガードレール**: サロゲート予測値はアーカイブへ一切登録せず、すべてのエリート登録は実物理パイプライン（Tier 0 → 3D VLM → Batch 6DoF → 摂動ワーストケース）の実測値のみで行います。

---

## 7. 次期ロードマップ・トレードオフ裁定記録（TO-01〜TO-04）

実現可能性・物理厳密化・Pure Python 厳密最適化ループ（`ISS-01`〜`ISS-10`）の完了に伴い、以下のトレードオフ裁定および将来課題を正式記録します。

- **TO-01（Future Work / 次期ロードマップ項目）**: 準静的空力弾性 `compute_aeroelastic_flex`（`milcy/aero/benchmark.py`）のノーズ折り一様剛性係数 `1 + 0.35 * (fc - 2)` および 3.5G 荷重キャップについて、**翼幅方向可変剛性 $EI(z)$ 積分＋非キャップ実荷重への改修**は、実機静荷重たわみ試験または連成 FSI データ取得後に着手する次期ロードマップ項目（Future Work）として位置づけます。
- **TO-02（案A確定 / Pure Python 単一実装維持）**: 6DoF RK4 積分器（`milcy/aero/flight_6dof.py`）は Pure Python 単一実装（`ISS-07` 厳密最適化: 早期ディスパッチ・CSE・`asin` 削減）を維持し、C99 `ctypes` 二重保守は導入しません。
- **TO-03（案A保留 / Pending Re-calibration）**: 新幾何（厳密無切断の対角エレボン・`80 gsm` 純 A4 紙・外部バラスト `0.0 g`）での OpenFOAM 21 ケース再校正および多シード再ベンチマークは未着手（Pending）です。
- **TO-04（案B採用・実装済み / `ISS-10`）**: VLM `extract_vlm_panels_from_faces` 内 `_probe_chord_at_z`（`milcy/aero/vlm.py`）の 81 点離散プローブを、三角形 3 辺と $z$ 断面の**解析的 1D 辺交差区間算出**へ置換完了しました（離散量子化誤差ゼロ）。
