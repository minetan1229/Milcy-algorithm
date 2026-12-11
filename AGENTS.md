# Agent Core Protocol — Milcy-algorithm

本リポジトリ（`minetan1229/Milcy-algorithm`）は、純粋 A4 無切断折り紙紙飛行機を対象としたシミュレーション内（in simulation）の **Quality-Diversity (MAP-Elites + MCTS + Nelder-Mead) + 3D メッシュ直接 VLM 空力** 探索リポジトリです。独立した軽量ビジュアライザ／シミュレータは [`minetan1229/air_simulation`](https://github.com/minetan1229/air_simulation)（`v1-frozen`）へ分離済みですが、本リポジトリ内にも決定論的バッチ 6DoF RK4 積分器（`milcy/aero/flight_6dof.py`）を内蔵しています。

## 1. アーキテクチャ構成（正本）
- `milcy/interfaces.py`: データ契約・ベンチマーク速度定数・抗チート評価式（`EvaluationMetric.deterministic_score`）の単一正本。
- `milcy/origami/`: 6〜24 工程（`MIN_FOLD_STEPS=6`, `MAX_FOLD_STEPS=24`；コンパイラ出力 `9〜19` 工程）パラメトリック折り紙文法・2.5D/3D 展開・Tier 0 検証・MCTS 骨格探索。
  - `milcy/origami/compiler.py`: パラメトリック折り手順コンパイラ・紙厚/折畳み性検証。
  - `milcy/origami/kernel_25d.py`: 逐次 2.5D 折り畳みカーネル（多角形クリッピング・反射行列）。
  - `milcy/origami/adapter.py`: `ParametricOrigamiConfig` → 3D メッシュ変換・慣性テンソル算出・Tier 0 ゲート。
  - `milcy/origami/mcts.py`: UCB1 ベース MCTS 骨格探索。
  - `milcy/origami/domain.py` / `milcy/origami/genome.py`: 折り紙幾何モデル・層順序解決・把持/自己貫通・メッシュ構築（巨大ファイルのため AST 索引で絞って読む）。
  - `milcy/origami/validation_fixes.py`: 幾何/空力弾性ユーティリティ互換ファサード。
- `milcy/aero/`: 3D VLM ソルバー（`milcy/aero/vlm.py`、構造化格子サンプリングを維持）、エネルギー受動・単位クォータニオン `(B, 13)` 6DoF RK4 積分器（`milcy/aero/flight_6dof.py`）、無風水平射出ベンチマーク（`milcy/aero/benchmark.py`）、NumPy/CuPy バックエンド選択（`milcy/aero/backend.py`）。
- `milcy/search/`・`milcy/trim/`・`milcy/eval/`: 3D MAP-Elites（`engine.py`, `grid.py`, `mutation.py`, `surrogate.py`）、Nelder-Mead トリム最適化（`nelder_mead.py`）、Stage 4 頑健性評価（`robustness.py`）。
- `milcy/cfd/`・`config/cfd_calibration.json`: 薄肉 STL 出力（`stl_export.py`）、OpenFOAM ケース生成/パーサ（`openfoam_case.py`）、VLM 4 パラメータ校正（`calibration.py`）。
- `milcy/cli.py`・`config/milcy_map_elites.yaml`: CLI エントリーポイントと探索設定の単一正本（`stability_range: [0.00, 0.30]`, `wing_loading_range: [0.14, 0.24]`, `aspect_ratio_range: [0.62, 1.25]`）。
- `tools/`: 可視化・A4 展開図・STL/CFD 運用スクリプト（`view_milcy_elite.py`, `generate_printable_a4.py`, `export_origami_stl.py`, `calibrate_from_openfoam.py`, `verify_elites_with_cfd.py`）。

## 2. 作業原則（低コスト・最小差分・自律検証）
- **AST 索引で先に場所を絞る**: 巨大ファイル（`milcy/origami/domain.py` / `milcy/origami/genome.py` 等）を丸読みせず、`python .agents/code_index.py find <symbol>` または `outline <path>` で行範囲を特定してから必要な範囲だけ読む。
- **Plan → スコープロック → 最小差分**: 実装前に `python .agents/scope_manager.py lock --files <path> --max-lines 60` で対象ファイルを worktree 単位に固定する（他 worktree と編集ファイルが重複する場合は自動ブロック）。`milcy/` の通常変更は原則 2 ファイル・80 行以内に収める。
- **2-Strike 停止ルール**: 同じテストが 2 回連続で失敗したら、壊れた差分の上から重ね塗りせず作業を止め、失敗ログと原因仮説を報告する（`git checkout -- .` 等の破壊的コマンドは禁止）。
- **完了条件（Definition of Done）**: 完了報告前に必ず `python .agents/verify.py --compact`（または `--stop-hook`）を通し、変更ファイル・関数一覧と `git diff --stat` を提示する。完了・放棄時は `python .agents/scope_manager.py release` で lease を解放する。
- **収束的監査ルール**: 抽象的な「物理の粗探し」を際限なく続けない。変更・指摘は最小再現 `pytest`（または再現候補 JSON）を伴う P0/P1 欠陥に限定し、修正時は `tests/test_audit_regressions.py` 等へ回帰テストを固定する。
- **座標系の基本原則**: `+X` 前方（機首）、`+Y` 上向き（揚力）、`+Z` 右/スパン方向の右手系（`R = R_y(psi) R_z(theta) R_x(phi)`）。正のヨー角が機首左向きとなるため方向静安定は `cn_beta < 0`、左右対称性評価は Z 軸（`cg_m[2]`）を用いる。

## 3. 機械的ガードレール・検証コマンド
禁止事項（`air_simulation` 内部 import 禁止・保護ファイル・危険コマンド・Zero-Placeholder・worktree スコープロック＆lease 衝突・Diff Budget・既存テスト改ざん禁止・ブランチ/CI 規約・物理/抗チート不変条件）は `.agents/policy.yaml` と `.agents/verify.py`（および `.agents/run_checks.py`）で機械検証します。

```bash
git config core.hooksPath .agents/hooks                     # 初回のみ: ローカル Git フック有効化
python .agents/code_index.py build                          # AST SQLite 索引を構築/更新（worktree 固有 .git 内）
python .agents/code_index.py find evaluate_mesh             # 関数名・行範囲を低トークン検索
python .agents/scope_manager.py lock --files <path>         # worktree 単位スコープロック＋他 worktree 衝突検知
python .agents/verify.py --compact                          # 変更後の必須単一ゲート（短縮出力・pytest 自動隔離）
.agents/hooks/stop-gate.sh                                  # エージェント Stop/TaskCompleted フック用（失敗時 exit 2）
pytest -v                                                   # push / PR 前の全テスト
```
