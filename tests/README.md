# Test Suite Index — Milcy-algorithm

現在のテストスイートは **102 ファイル・664 テストケース**（`pytest -v` 基準：従来 99 ファイル・650 ケース＋査読対応ガードレール 3 ファイル・14 ケース）で構成されています。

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
| `tests/test_reference_golden_regression.py` | 論文参照 3 機（`ref_classic_dart`, `ref_balanced_glider`, `ref_wide_glider`）ゴールデン回帰・決定論的再現性・`docs/data/paper_benchmarks.json` スキーマ/provenance |
| `tests/test_symmetry_physics_sanity.py` | 左右対称機体の VLM（$\beta=0$ で $C_Y=C_l=C_n=0$）および無風 6DoF 飛行（$z, v_z, \phi, \psi \approx 0$）物理健全性 |
| `tests/test_doc_config_sync.py` | `config/milcy_map_elites.yaml` 単一正本と `README.md` の記述整合性・`milcy/aero/flight_6dof.py` 存在検証 |
| `tests/test_audit_regressions.py` | 全ステージ横断の物理・幾何・探索・抗チート回帰テスト（中核） |
| `tests/test_audit_t01_t12_regressions.py` | 論文査読監査 T-01〜T-12 統合回帰テスト（VLM・6DoF・契約・頑健性・折り紙・A4・CFD・エラスティカ） |
| `tests/test_audit_phase5_polish.py` | Phase 5 ブラインド査読仕上げ回帰テスト |
| `tests/test_professor_physics_audit.py` | 物理・幾何・空力弾性（`validation_fixes.py` 等）の監査回帰テスト |
| `tests/test_physics_architecture_audit_v2.py` | 全サブシステムのアーキテクチャ・物理不変条件監査回帰テスト |
| `tests/test_davinci_audit*_regressions.py` (4 files) | 横断監査 v1〜v3 回帰テスト（折り紙・VLM・6DoF・CFD・A4 展開図・サロゲート・トリム） |
| `tests/test_paper_readiness_regressions.py` / `tests/test_integrated_audit_improvements.py` / `tests/test_pr_aero_6dof_regressions.py` | 論文公開準備・横断改善・6DoF/空力 PR 回帰テスト |
| `tests/test_iss*.py` (59 files) | GitHub Issue・監査チケット別回帰テスト（折り紙・VLM・C99 6DoF・MAP-Elites・OpenFOAM V&V・Sim-to-Real・予算厳密制御） |
| `tests/test_t01_*.py`〜`tests/test_t16_*.py` (16 files) | 査読監査チケット T-01〜T-16 回帰テスト（VLM・シルエット・校正・統計・ドキュメント整合性） |

## 物理・V&V・抗チート・再現性要件とテスト対応表

学会査読および物理・工学 V&V の主要要件と、それを自動検査するテストファイルの対応関係は以下の通りです。

| 要件カテゴリ | 具体的な検証要件 | 主な対応テストファイル |
| :--- | :--- | :--- |
| **物理要件：対称性・不変条件** | 左右対称機体の VLM（$\beta=0$ で $C_Y, C_l, C_n \approx 0$）・無風 6DoF（$z, v_z, \phi, \psi \approx 0$）・VLM スケール不変性 | `test_symmetry_physics_sanity.py`, `test_iss_203_vlm_scale_invariance.py`, `test_physics_architecture_audit_v2.py` |
| **物理要件：VLM 空力・安定微係数** | 3D メッシュ直接パネル抽出・AIC/後流・上反角/ウィングレット/負エレボン・減衰法線投影・逆ヨー符号・失速後 $C_L$ | `test_vlm_aero.py`, `test_t01_negative_elevon_winglet_vlm.py`, `test_iss301_adverse_yaw_sign.py`, `test_iss304_post_stall_cl.py`, `test_iss_204_damping_normal_projection.py`, `test_iss402_vlm_panel_equivalence.py`, `test_davinci_audit*_regressions.py` |
| **物理要件：6DoF 力学・数値積分** | 単位クォータニオン `(B, 13)` 積分・RK4 剛性適応安定性・C99/スカラー/ベクトル経路一致・バッチ不変性・エネルギー受動性 | `test_flight_6dof.py`, `test_quaternion_6dof.py`, `test_iss109_c99_6dof_kernel.py`, `test_iss_205_rk4_stability.py`, `test_iss_301_6dof_fastpath_equivalence.py`, `test_iss_302_batch_invariance.py`, `test_iss401_scalar_kernel_equivalence.py`, `test_iss602_6dof_parity_and_guards.py` |
| **物理要件：空力弾性・構造座屈** | 折り紙翼の座屈・空力弾性フラッタ/たわみゲート・ウィングレット連続剛性補強・頑健性評価連携 | `test_iss201_aeroelastic_buckling_gate.py`, `test_iss711_robustness_aeroelastic_gate.py`, `test_iss_202_continuous_winglet_stiffening.py`, `test_professor_physics_audit.py` |
| **V&V 要件：OpenFOAM CFD 校正・格子収束** | ASME V&V 20 格子収束（GCI）・$y^+$・非定常 PIMPLE・4 パラメータ校正同期・発散/NaN 検出・薄肉水密 CSG STL | `test_cfd_calibration.py`, `test_iss_505_openfoam_vv_suite.py`, `test_iss_m03_phase_b_vv_report.py`, `test_iss502_cfd_vv_doc_parity.py`, `test_t03_cfd_calibration_sync.py`, `test_t07_openfoam_nan_divergence.py`, `test_iss82_csg_watertight_stl.py`, `test_audit2026_t002_csg_stl_connectivity_and_normals.py` |
| **V&V 要件：Sim-to-Real・A4 展開図** | 実機 A4 飛行試験キット・層別統計解析（Spearman 等）・A4 印刷スケール整合性・折り手順整合性 | `test_iss_511_sim_to_real_kit.py`, `test_iss803_field_test_kit.py`, `test_iss503_a4_scale_and_doc_parity.py`, `test_t05_sim_to_real_stats_regressions.py`, `test_t09_spearman_guards.py`, `test_davinci_audit*_regressions.py` |
| **抗チート・折り紙製造性要件** | 純 A4 80gsm・無バラスト（0g）・無切欠き連続エレボン・川崎/前川定理・Gallivan 紙厚限界・把持部・墜落/NaN 失格ゲート | `test_iss801_strict_uncut_elevon.py`, `test_iss802_pure_a4_80gsm_no_ballast.py`, `test_iss102_kawasaki_maekawa_audit.py`, `test_iss_101_uncut_continuity.py`, `test_iss_102_flat_fold_audit.py`, `test_iss202_keel_layers_and_gallivan.py`, `test_iss303_crash_validity_gate.py`, `test_iss601_nan_gsm_guardrails.py`, `test_t08_kawasaki_maekawa_guards.py`, `test_audit_regressions.py` |
| **再現性・ベンチマーク・探索厳密性要件** | 参照 3 機ゴールデン回帰・決定論的再現性・厳密評価予算＆チェックポイント・プラセボ遺伝子禁止・サロゲート/MCTS 決定論性・統計検定 | `test_reference_golden_regression.py`, `test_iss501_paper_benchmarks_rigor.py`, `test_iss81_exact_budget_and_checkpoint.py`, `test_iss603_seed_and_placebo_genes.py`, `test_iss_305_surrogate_mcts_det.py`, `test_iss_404_cli_ablation_repro.py`, `test_t04_random_search_uniform_box.py`, `test_t13_paper_benchmarks_rigor.py` |
| **設定・文書整合性（SSOT）要件** | `config/milcy_map_elites.yaml` 単一正本と `README.md`・コードの同期、論文検証ドキュメントの数値整合性、エージェントガードレール | `test_doc_config_sync.py`, `test_iss104_stability_range_and_stiff_factor.py`, `test_iss_401_map_elites_stability_range.py`, `test_t16_paper_doc_consistency.py`, `test_agent_guards.py` |
