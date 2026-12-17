# Test Suite Guide (`tests/`)

`tests/` は機能ドメイン別のサブディレクトリと、`.agents/policy.yaml` の `module_test_map` に直結するルートコアテストで構成されています。

## ディレクトリ構成

| パス | 役割 |
| :--- | :--- |
| `tests/test_*.py` (13ファイル) | コア単体・結合・ゴールデン・ガードレールテスト（`.agents/policy.yaml` の `module_test_map` 直結） |
| `tests/origami/` (26ファイル) | 展開図・3D折り畳み・川崎/前川定理・4価ガセット・Tier 0・A4無切断制約 |
| `tests/aero/` (47ファイル) | VLM・6DoF・空力弾性・付加質量・Polhamus・回転減衰・トリム・頑健性・監査回帰 |
| `tests/cfd/` (10ファイル) | OpenFOAM V&V・STL/CSG水密2-manifold・CFD校正 |
| `tests/search/` (12ファイル) | MAP-Elites・MCTS・サロゲート・CMA-ME・予算/チェックポイント |
| `tests/tools/` (15ファイル) | 論文図表・ベンチマーク・A4展開図・実機試験キット・統計検定 |
| `tests/doc_parity/` (6ファイル) | ドキュメント・設定同期およびV&Vデータ整合チェック（`make verify` 対象） |

## 実行コマンド

```bash
pytest -q                         # 全テスト実行
pytest -m "not benchmark" -q      # 壁時計マイクロベンチマークを除外して実行
make verify                       # ドキュメント・V&V整合チェックのみ実行
```
