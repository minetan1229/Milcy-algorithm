# Test Suite Index — Milcy-algorithm

現行スイート構成: **109 テストファイル / 638 テストケース**（`pytest -v` で約 55 秒、全通過）。

## テスト配置ルール
- **機能単位の単体テスト**: 対象サブシステム名のテストファイル（例: `test_vlm_aero.py`, `test_flight_6dof.py`, `test_cfd_calibration.py`）に追加する。
- **物理・幾何・探索の横断バグ回帰テスト**: `test_audit_regressions.py` または Issue / 監査タスク単位の回帰ファイル（`test_iss*.py`, `test_audit_*.py`, `test_t*.py`）に最小再現ケースを固定する。
- **`.agents/` ガードレール・索引のテスト**: `test_agent_guards.py` に追加する。

## 主要テストファイル・スイート群一覧

| ファイル / グループ | 主な検証対象 |
| :--- | :--- |
| `tests/test_agent_guards.py` | `.agents/` ガードレール・`scope_manager.py`・`code_index.py`・`antigravity_hooks.py`・`verify.py` |
| `tests/test_vlm_aero.py` | `milcy/aero/vlm.py`（3D メッシュ直接 VLM ポーラ算出・パネル抽出） |
| `tests/test_flight_6dof.py` | `milcy/aero/flight_6dof.py`・`milcy/aero/benchmark.py`（6DoF 軌道・水平ベンチマーク） |
| `tests/test_quaternion_6dof.py` | `milcy/aero/flight_6dof.py`（単位クォータニオン `(B, 13)` 積分・ジンバルロック回避） |
| `tests/test_perf_and_batch.py` | `milcy/aero/backend.py`・`vlm.py`・`flight_6dof.py`（バッチ一貫性・性能） |
| `tests/test_cfd_calibration.py` | `milcy/cfd/{calibration,openfoam_case,stl_export}.py`（OpenFOAM ケース・校正） |
| `tests/test_milcy_pipeline.py` | `milcy/cli.py`（エンドツーエンド CLI パイプライン） |
| `tests/test_milcy_reliability.py` | `milcy/interfaces.py`・`cli.py`・`benchmark.py`・`robustness.py`・`nelder_mead.py` |
| `tests/test_iter1_physics_robustness_trim.py` / `test_iter2_origami_and_cfd.py` | トリム・頑健性・折り紙・CFD 校正の反復改善回帰テスト |
| `tests/test_loop_iter1_physics_geometry.py` / `test_loop_iter2_search_cfd_a4.py` | 幾何・物理連携、探索・CFD・A4 展開図の連携回帰テスト |
| `tests/test_audit_regressions.py` | 全ステージ横断の物理・幾何・探索・抗チート回帰テスト（中核） |
| `tests/test_professor_physics_audit.py` / `test_physics_architecture_audit_v2.py` | 物理・幾何・空力弾性・アーキテクチャ不変条件の監査回帰テスト |
| `tests/test_davinci_audit*_regressions.py` | 横断監査 v1〜v3 回帰テスト（折り紙・VLM・6DoF・CFD・A4 展開図） |
| `tests/test_paper_readiness_regressions.py` / `test_integrated_audit_improvements.py` / `test_pr_aero_6dof_regressions.py` | 論文提出準備・統合監査改善・`cd0` / 6DoF 回帰テスト |
| `tests/test_audit_t*.py` / `test_audit_phase5_polish.py` (14 ファイル) | 査読監査タスク（VLM・6DoF・契約・キャッシュ・折り紙・A4・トリム・CFD・ドキュメント整合） |
| `tests/test_iss*.py` (57 ファイル) | Issue 別の最小再現回帰テスト（無切断 4-Valent・純粋 A4 80g/m²・C99 6DoF・CSG STL・V&V 等） |
| `tests/test_t01_*.py`〜`test_t16_*.py` (16 ファイル) | タスク別境界・不変条件・統計・ドキュメント整合回帰テスト |
