# Milcy-algorithm

純粋 A4 無切断折り紙紙飛行機を対象とした、**シミュレーション内（in simulation）での Quality-Diversity (QD / MAP-Elites / CMA-ME) 自律探索フレームワーク**です。

[`minetan1229/air_simulation`](https://github.com/minetan1229/air_simulation)（独立した軽量ビジュアライザ／シミュレータ、`v1-frozen`）から探索責務を分離し、経験式 6DoF サロゲートではなく **「3D 折り紙メッシュ → 3D 渦格子法 (VLM) による直接空力計算（OpenFOAM 4 パラメータ校正付き）→ 決定論的バッチ 6DoF RK4 軌道積分」** の構成で設計しています。

> **適用範囲（Scope）に関する注記**: 本リポジトリでこれまでに検証済みの探索性能・アブレーション優位性はすべて**シミュレーション内（in simulation）**での評価結果です。現行の論文基準ベンチマークは手折り物理制約を厳格化した **`strict_v2=True` モード**（ヒンジ層貫通検査・積層上限 20 層）で実施しており、探索バックエンドとしては `cma_me` が既定の `full_milcy` を QD Score で有意に上回ります。手設計ベースラインに対する実機での物理的優位性は未実証であり、屋内 A4 実機飛行試験（GitHub Issue `#74`）にて検証予定です。詳細な限界とネガティブ結果は [`docs/PAPER_VERIFICATION_AND_LIMITATIONS.md`](docs/PAPER_VERIFICATION_AND_LIMITATIONS.md) を参照してください。

## アーキテクチャ

1. **Stage 1: 6〜24 工程パラメトリック折り紙文法 + MCTS (`milcy/origami/`)**
   - `milcy/interfaces.py` で許容折り工程数 `MIN_FOLD_STEPS = 6` 〜 `MAX_FOLD_STEPS = 24` を定義し、`ParametricOrigamiCompiler.compile_steps` は設定に応じて `9〜19` 工程の折り手順をコンパイルします。
   - 折り紙展開図から 3D メッシュ (`FoldedFace.poly3d`) を構築し、川崎・前川定理、Gallivan 紙厚限界、把持部、自己貫通制約（Tier 0）を検証します。`strict_v2=True` モードではさらにヒンジ層貫通検査と積層上限（$\le 20$ 層）を課し、実機手折り可能性を担保します（非 strict モードでは無切断 4-Valent 対角エレボンガセットも利用可能）。
2. **Stage 2: 3D メッシュ直接 VLM + バッチ 6DoF + 3D MAP-Elites / CMA-ME (`milcy/aero/`, `milcy/search/`)**
   - `milcy/aero/vlm.py`: 折りたたまれた 3D ポリゴン群を直接馬蹄渦パネルへ変換し、ウィングレット・上反角・エレボン・キール・重心位置から $C_L(\alpha), C_{Di}(\alpha), C_m(\alpha)$ および横・方向安定微係数を算出します（`config/cfd_calibration.json` による OpenFOAM 4 パラメータ校正を適用）。
   - `milcy/aero/flight_6dof.py`: VLM 極曲線で駆動するエネルギー受動・単位クォータニオン `(B, 13)` 6DoF RK4 積分器です。
   - `milcy/search/`: `config/milcy_map_elites.yaml`（単一正本）に従い、翼面荷重 `[0.14, 0.24]`・静安定余裕 `[0.00, 0.30]`・アスペクト比 `[0.62, 1.25]` の 3 次元行動空間（`6×6×6 = 216` ニッチ）を探索します（MAP-Elites + SAIL 事前スクリーニング、CMA-ME、CMA-ES に対応）。
3. **Stage 3: Nelder-Mead 局所トリム最適化 (`milcy/trim/`)**
   - 上位エリートのエレボン角・上反角を解析トリム初期解から連続最適化します。
4. **Stage 4: 多次元頑健性ストレステスト (`milcy/eval/`)**
   - Dryden 乱流、射出ロール/ヨー摂動、高ピッチ投射からの回復性能を 16 フライト一括バッチで評価します。
5. **CFD 校正・STL 出力 (`milcy/cfd/`, `config/cfd_calibration.json`)**
   - `milcy/cfd/stl_export.py` / `openfoam_case.py` / `calibration.py`: 薄肉 STL 生成（CSG 水密結合対応）、OpenFOAM `kOmegaSSTLM` ケース生成、VLM 4 パラメータ校正と Leave-One-Airframe-Out 交差検証を行います。

## クイックスタート

```bash
pip install -e ".[dev,origami]"
pytest -q
python -m milcy.cli --iterations 20 --seed 42
```

## 補助ツール (`tools/`)

| スクリプト | 用途 |
| :--- | :--- |
| `tools/view_milcy_elite.py` | 探索結果 JSON から Three.js 3D ビューア＆折り紙展開図 HTML を生成 |
| `tools/generate_printable_a4.py` | エリート機体 JSON から印刷用 A4 展開図・折り手順マニュアルを生成 |
| `tools/export_origami_stl.py` | 機体 JSON から薄肉 STL（CSG 水密または重畳閉角柱）および OpenFOAM ケースを出力 |
| `tools/calibrate_from_openfoam.py` | OpenFOAM 3D 粘性 CFD 結果を用いた VLM 校正（`config/cfd_calibration.json`）を実行 |
| `tools/verify_elites_with_cfd.py` | 上位エリート機体の OpenFOAM スポット監査を実行 |
| `tools/run_paper_benchmarks.py` | 多シード比較・アブレーション実験（`docs/data/paper_benchmarks.json` / `.md`）を実行 |
| `tools/run_openfoam_vv_suite.py` | OpenFOAM 格子収束（ASME V&V 20 GCI）・$y^+$・非定常 PIMPLE・低 AR 検証スイートを実行 |
| `tools/eval_analytical_verification.py` | VLM 理論解（Helmbold / Prandtl）および 6DoF 平衡滑空解析解との照合検証を実行 |
| `tools/eval_failure_boundary.py` | 手折り公差（エレボン／上反角誤差）および湿度剛性低下による失敗境界を定量評価 |
| `tools/analyze_sim_to_real.py` | A4 実機 Sim-to-Real 飛行試験テンプレート生成および層別統計解析を実行 |

## ドキュメント

- [1ページ概要・主要結果サマリー・用語集](docs/OVERVIEW_AND_GLOSSARY.md)
- [関連研究・リサーチクエスチョン (RQ)・Contributions](docs/RELATED_WORK_AND_RQ.md)
- [数式仕様とコード関数の 1対1 対応表](docs/METHODS_EQUATION_MAP.md)
- [学術論文向け検証・妥当性確認・限界開示ガイド](docs/PAPER_VERIFICATION_AND_LIMITATIONS.md)
- [論文用図表ディレクトリ](docs/figures/)
- [アーキテクチャ & 開発ロードマップ](docs/ARCHITECTURE_AND_ROADMAP.md)
- [milcy プロジェクト実践ガイド](docs/MILCY_PROJECT_GUIDE.md)
- [高校生でもわかる！AI紙飛行機研究所「milcy」完全入門](docs/MILCY_FOR_HIGH_SCHOOL.md)
- [エージェント運用規約・ガードレール](AGENTS.md)

## GPU・バッチ高速化

`milcy/aero/vlm.py`（AIC・後流計算）および `milcy/aero/flight_6dof.py`（`simulate_batch`）は NumPy (CPU) / CuPy (CUDA GPU) の共通テンソル実装になっています。

```bash
# CUDA GPU 環境（CuPy 導入）
pip install -e ".[gpu]"
python -m milcy.cli --device cuda --batch-size 32 --iterations 200
```

<!-- coderabbit verification check -->
