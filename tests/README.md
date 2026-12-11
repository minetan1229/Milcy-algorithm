# Test Suite Index — Milcy-algorithm

現在のテストスイートは **99 ファイル・650 テストケース**（`pytest -v` 実測）で構成されています。

## テスト配置ルール
- **機能単位の単体テスト**: 対象サブシステム名のテストファイル（例: `test_vlm_aero.py`, `test_flight_6dof.py`, `test_cfd_calibration.py`）に追加する。
- **物理・幾何・探索の横断バグ回帰テスト**: `test_audit_regressions.py` または対応する領域別回帰ファイルに最小再現ケースを固定する（1〜2 関数の細切れな単発チケットファイル乱立を避ける）。
- **`.agents/` ガードレール・索引のテスト**: `test_agent_guards.py` に追加する。

## 主要テストファイル一覧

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
| `tests/test_iter1_physics_robustness_trim.py` | `milcy/trim/nelder_mead.py`・`milcy/eval/robustness.py`・`milcy/aero/` |
| `tests/test_iter2_origami_and_cfd.py` | `milcy/origami/{adapter,compiler}.py`・`milcy/cfd/calibration.py` |
| `tests/test_loop_iter1_physics_geometry.py` | `milcy/origami/{adapter,domain}.py`・`milcy/aero/`（幾何・物理連携） |
| `tests/test_loop_iter2_search_cfd_a4.py` | `milcy/search/{grid,surrogate}.py`・`milcy/cfd/`・`tools/generate_printable_a4.py` |
| `tests/test_audit_regressions.py` | 全ステージ横断の物理・幾何・探索・抗チート回帰テスト（中核） |
| `tests/test_audit_t01_t12_regressions.py` | 論文査読監査 T-01〜T-12 統合回帰テスト（VLM・6DoF・契約・頑健性・折り紙・A4・CFD・エラスティカ） |
| `tests/test_audit_phase5_polish.py` | Phase 5 ブラインド査読仕上げ回帰テスト |
| `tests/test_professor_physics_audit.py` | 物理・幾何・空力弾性（`validation_fixes.py` 等）の監査回帰テスト |
| `tests/test_physics_architecture_audit_v2.py` | 全サブシステムのアーキテクチャ・物理不変条件監査回帰テスト |
| `tests/test_davinci_audit*_regressions.py` (4 files) | 横断監査 v1〜v3 回帰テスト（折り紙・VLM・6DoF・CFD・A4 展開図・サロゲート・トリム） |
| `tests/test_paper_readiness_regressions.py` / `tests/test_integrated_audit_improvements.py` / `tests/test_pr_aero_6dof_regressions.py` | 論文公開準備・横断改善・6DoF/空力 PR 回帰テスト |
| `tests/test_iss*.py` (59 files) | GitHub Issue・監査チケット別回帰テスト（折り紙・VLM・C99 6DoF・MAP-Elites・OpenFOAM V&V・Sim-to-Real・予算厳密制御） |
| `tests/test_t01_*.py`〜`tests/test_t16_*.py` (16 files) | 査読監査チケット T-01〜T-16 回帰テスト（VLM・シルエット・校正・統計・ドキュメント整合性） |
