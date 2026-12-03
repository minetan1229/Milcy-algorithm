# Milcy-algorithm リポジトリ構造マップ（AI・開発者向け索引）

本ドキュメントは、コード探索コストを最小化するための**単一ナビゲーション索引**です。
詳細な設計意図・物理トレードオフは [ARCHITECTURE_AND_ROADMAP.md](ARCHITECTURE_AND_ROADMAP.md)、作業規約は [../AGENTS.md](../AGENTS.md) を参照してください。

## 1. エントリーポイント別コールフロー

### メイン探索パイプライン (`milcy/cli.py:main` -> `run_pipeline`)
1. **設定読込**: `config/milcy_map_elites.yaml` (`_load_yaml_config`)
2. **Stage 1 (折り紙生成・Tier 0 検証)**:
   - `milcy/origami/mcts.py:MCTSOrigamiGenerator` -> `milcy/origami/adapter.py:OrigamiAdapter.compile_and_validate`
   - 内部呼び出し: `compiler.py:ParametricOrigamiCompiler` + `kernel_25d.py:compile_macro_origami` + `genome.py:fold_genome` + `domain.py:fold_sequence` + `adapter.py:validate_tier0` / `extract_airframe_geometry`
3. **Stage 2 (3D VLM + 6DoF バッチ評価 + 3D MAP-Elites)**:
   - `milcy/search/engine.py:MAPElitesEngine.run_batch_iterations`
   - 候補生成: `search/mutation.py:mutate_parametric_config` + `search/surrogate.py:RBFSurrogateModel`（事前スクリーニングのみ）
   - 物理評価: `aero/benchmark.py:DeterministicFlightBenchmark.evaluate_batch`
     - 3D VLM: `aero/vlm.py:VLMSolver.evaluate_mesh`（校正値 `config/cfd_calibration.json` を `cfd/calibration.py` 経由で適用）
     - 空力弾性: `aero/benchmark.py:compute_aeroelastic_flex`
     - 6DoF 積分: `aero/flight_6dof.py:LightweightFlight6DoF.simulate_batch`（単位クォータニオン `(B, 13)` RK4、CPU/CUDA は `aero/backend.py`）
     - スコア集計: `interfaces.py:EvaluationMetric.deterministic_score`
   - アーカイブ登録: `search/grid.py:MAPElitesGridArchive.try_insert`
4. **Stage 3 (局所トリム最適化)**:
   - `milcy/trim/nelder_mead.py:NelderMeadTrimOptimizer.optimize`（解析初期解 `estimate_analytical_trim_elevon_deg` 付き）
5. **Stage 2.5 (高忠実度 VLM 再評価)**:
   - `aero/benchmark.py:DeterministicFlightBenchmark.evaluate_high_fidelity`（`12x6` 格子＋速度別 Re）
6. **Stage 4 (16フライト頑健性ストレステスト)**:
   - `milcy/eval/robustness.py:RobustnessEvaluator.evaluate`

### 補助 CLI (`tools/`)
| スクリプト | 役割 | 主な依存先 |
| :--- | :--- | :--- |
| `tools/view_milcy_elite.py` | 探索結果 JSON から Three.js 3D ビューア HTML を生成 | `interfaces`, `origami.adapter`, `origami.genome` |
| `tools/generate_printable_a4.py` | 印刷用 A4 展開図 PDF/PNG・折り方マニュアル生成 | `interfaces`, `origami.adapter` |
| `tools/export_origami_stl.py` | エリート JSON → 水密薄肉 STL + OpenFOAM ケース出力 | `interfaces`, `origami.adapter`, `cfd.stl_export`, `cfd.openfoam_case` |
| `tools/calibrate_from_openfoam.py` | OpenFOAM 3D 粘性 CFD 実行 → `config/cfd_calibration.json` 校正 | `aero.vlm`, `cfd.*`, `interfaces`, `origami.adapter` |
| `tools/verify_elites_with_cfd.py` | 上位エリートの OpenFOAM スポット監査 CLI | `cfd.openfoam_case`, `cfd.stl_export`, `interfaces`, `origami.adapter` |

## 2. 関心事別「どこを直せばよいか」逆引き表

| 関心事 | 担当ファイル | 主要クラス・関数 |
| :--- | :--- | :--- |
| データ契約・速度定数・抗チート評価式 | `milcy/interfaces.py` | `ParametricOrigamiConfig`, `AirframeGeometry`, `EvaluationMetric.deterministic_score` |
| 折り紙20工程コンパイル・折り可能性監査 | `milcy/origami/compiler.py` | `ParametricOrigamiCompiler`, `validate_crease_pattern_physics` |
| 2.5D 逐次折り畳みカーネル | `milcy/origami/kernel_25d.py` | `Sequential2DOrigamiKernel`, `compile_macro_origami` |
| Tier 0 検証・自己貫通・慣性テンソル抽出 | `milcy/origami/adapter.py` | `OrigamiAdapter`, `validate_tier0`, `extract_airframe_geometry`, `detect_strict_self_intersections` |
| 3D 折り畳み幾何・レイヤー順序・メッシュ生成 | `milcy/origami/domain.py` | `fold_sequence`, `assign_layers`, `build_pattern_mesh` |
| 折り紙ゲノム・把持判定・SVG/レシピ出力 | `milcy/origami/genome.py` | `OrigamiGenome`, `fold_genome`, `evaluate_grip`, `crease_pattern_svg` |
| 紙の直交異方性剛性・非線形エラスティカ・紙厚 | `milcy/origami/mechanics.py` (re-export: `validation_fixes.py`) | `orthotropic_spanwise_modulus`, `elastica_cantilever_tip`, `folded_nose_thickness_m` |
| 3D VLM パネル抽出・馬蹄渦 AIC・横方向安定微係数 | `milcy/aero/vlm.py` | `VLMSolver`, `VLMPolar`, `extract_vlm_panels_from_faces`, `estimate_lateral_derivatives_from_faces` |
| 6DoF クォータニオン RK4・Dryden 乱流 | `milcy/aero/flight_6dof.py` | `LightweightFlight6DoF.simulate_batch`, `quaternion_from_euler` |
| 無風水平ベンチマーク・ポーラキャッシュ・空力弾性接続 | `milcy/aero/benchmark.py` | `DeterministicFlightBenchmark`, `compute_aeroelastic_flex`, `evaluate_high_fidelity` |
| CPU / CUDA GPU バックエンド切替 | `milcy/aero/backend.py` | `ComputeBackend`, `resolve_backend` |
| MAP-Elites 探索・島モデル・SAIL サロゲート | `milcy/search/` | `MAPElitesEngine`, `MAPElitesGridArchive`, `RBFSurrogateModel`, `mutate_parametric_config` |
| トリム最適化（Nelder-Mead + 解析初期解） | `milcy/trim/nelder_mead.py` | `NelderMeadTrimOptimizer`, `estimate_analytical_trim_elevon_deg` |
| Stage 4 16フライト頑健性評価 | `milcy/eval/robustness.py` | `RobustnessEvaluator.evaluate` |
| STL 出力・OpenFOAM ケース生成・CFD 校正 | `milcy/cfd/` | `export_candidate_to_stl`, `generate_openfoam_case`, `fit_parsimonious_cfd_calibration` |
| 探索パラメータ / CFD 校正値（設定正本） | `config/` | `config/milcy_map_elites.yaml`, `config/cfd_calibration.json` |
| AI ガードレール・検証ゲート・AST 索引 | `.agents/` | `verify.py`, `policy.yaml`, `code_index.py`, `scope_manager.py`, `checks/` |

## 3. テストファイル対応表 (`tests/`)

| テストファイル | 主な検証対象 |
| :--- | :--- |
| `tests/test_agent_guards.py` | `.agents/` ガードレール・スコープロック・AST 索引・フック |
| `tests/test_vlm_aero.py` | `milcy/aero/vlm.py`（VLM パネル抽出・空力係数） |
| `tests/test_flight_6dof.py` | `milcy/aero/flight_6dof.py`, `benchmark.py`（6DoF 軌道・ベンチマーク） |
| `tests/test_quaternion_6dof.py` | `milcy/aero/flight_6dof.py`（単位クォータニオン姿勢・特異点回避） |
| `tests/test_perf_and_batch.py` | `milcy/aero/backend.py`, `vlm.py`, `flight_6dof.py`（バッチ一致性・キャッシュ） |
| `tests/test_cfd_calibration.py` | `milcy/cfd/`（STL 出力・OpenFOAM 生成・校正フィット） |
| `tests/test_milcy_pipeline.py` | `milcy/cli.py`（Stage 1〜4 エンドツーエンド疎通） |
| `tests/test_milcy_reliability.py` | `interfaces.py`, `benchmark.py`, 物理整合・収束性全般 |
| `tests/test_iter1_physics_robustness_trim.py` | `flight_6dof.py`, `eval/robustness.py`（16フライト）, `trim/nelder_mead.py` |
| `tests/test_iter2_origami_and_cfd.py` | `origami/` 連続性・A4 幅制約・CFD 整合 |
| `tests/test_loop_iter1_physics_geometry.py` | `origami/` 幾何・VLM/空力物理の P0 回帰 |
| `tests/test_loop_iter2_search_cfd_a4.py` | `search/` QD 探索・OpenFOAM/STL・`tools/generate_printable_a4.py` |
| `tests/test_audit_regressions.py` | VLM・6DoF・ベンチマーク・パイプライン横断 P0/P1 回帰（39件） |
| `tests/test_davinci_audit_regressions.py` | 学際監査18件の回帰（折り紙・空力・トリム・探索横断） |
| `tests/test_professor_physics_audit.py` | 物理不変条件・エラスティカ・慣性・空力監査回帰（v1） |
| `tests/test_physics_architecture_audit_v2.py` | 物理・アーキテクチャ監査回帰（v2） |
