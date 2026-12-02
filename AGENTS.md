# Agent Core Protocol — Milcy-algorithm

本リポジトリ（`minetan1229/Milcy-algorithm`）は、紙飛行機の**形態創発 (Morphogenetic Emergence)** を担う **Quality-Diversity (MAP-Elites + MCTS + Nelder-Mead) + 3D メッシュ直接 VLM 空力** 専用リポジトリです。軽量 6DoF シミュレータは [`minetan1229/air_simulation`](https://github.com/minetan1229/air_simulation)（`v1-frozen`）へ分離済みです。

## 1. アーキテクチャ構成（正本）
- `milcy/interfaces.py`: データ契約・ベンチマーク速度定数・抗チート評価式（`EvaluationMetric.deterministic_score`）の単一正本。
- `milcy/origami/`: 20 工程パラメトリック折り紙文法・2.5D 展開・Tier 0 検証・MCTS 骨格探索。
- `milcy/aero/`: 3D VLM ソルバー（`vlm.py`、構造化格子サンプリングを維持）、最小・エネルギー受動 6DoF RK4 積分器（`flight_6dof.py`）、無風水平射出ベンチマーク（`benchmark.py`）。
- `milcy/search/`・`milcy/trim/`・`milcy/eval/`: 3D MAP-Elites、Nelder-Mead トリム最適化、Stage 4 頑健性評価。
- `milcy/cli.py`・`config/milcy_map_elites.yaml`: CLI エントリーポイントと設定の単一正本。

## 2. 作業原則（自然言語ルール）
- **Plan & Todo 先行**: 変更・調査に着手する前に方針とタスクを整理してから実行する。
- **最小差分・スコープ厳守**: 指示と無関係なファイル編集・リファクタリング・フォーマット変更・定数変更は行わない。`milcy/` の変更は原則 3 ファイル・150 行以内に収める。
- **2-Strike 停止ルール**: 同じテストが 2 回連続で失敗したら、壊れた差分の上から重ね塗りせず作業を止め、失敗ログと原因仮説を報告する（`git checkout -- .` 等の破壊的コマンドは禁止）。
- **完了条件（Definition of Done）**: 完了報告前に必ず `python .agents/verify.py` を通し、出力された `Human Review Summary`（変更ファイル・関数一覧）と `git diff --stat` をそのまま提示する。
- **収束的監査ルール**: 抽象的な「物理の粗探し」を際限なく続けない。変更・指摘は最小再現 `pytest`（または再現候補 JSON）を伴う P0/P1 欠陥に限定し、修正時は `tests/test_audit_regressions.py` 等へ回帰テストを固定する。
- **座標系の基本原則**: `+X` 前方（機首）、`+Y` 上向き（揚力）、`+Z` 右/スパン方向の右手系（`R = R_y(psi) R_z(theta) R_x(phi)`）。正のヨー角が機首左向きとなるため方向静安定は `cn_beta < 0`、左右対称性評価は Z 軸（`cg_m[2]`）を用いる。

## 3. 機械的ガードレール・検証コマンド
禁止事項（`air_simulation` 内部 import 禁止・保護ファイル・危険コマンド・Zero-Placeholder・Diff Budget・既存テスト改ざん禁止・ブランチ/CI 規約・物理/抗チート不変条件）は `.agents/policy.yaml` と `.agents/verify.py`（および `.agents/run_checks.py`）で機械検証します。

```bash
git config core.hooksPath .agents/hooks   # 初回のみ: ローカル Git フック有効化
python .agents/verify.py                  # 変更後の必須単一ゲート（静的チェック + Diff Budget + 連動 pytest + mypy）
pytest -v                                 # push / PR 前の全テスト
python -m milcy.cli --iterations 10 --seed 42 --output-dir output/milcy
```
