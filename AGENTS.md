# Agent Core Protocol — Milcy-algorithm

本リポジトリ（`minetan1229/Milcy-algorithm`）は、紙飛行機の**形態創発 (Morphogenetic Emergence)** を担う **Quality-Diversity (MAP-Elites + MCTS + Nelder-Mead) + 3D メッシュ直接 VLM 空力** 専用リポジトリです。
軽量 6DoF シミュレータ＆可視化ツールは [`minetan1229/air_simulation`](https://github.com/minetan1229/air_simulation)（`v1-frozen`）へ分離済みであり、本リポジトリから `air_simulation` の内部モジュール（`physics.*`, `core.*`, `geometry.*`, `optimization.*`）への直接 import は禁止します。

## 1. アーキテクチャ構成（正本）
- `milcy/interfaces.py`: データ契約・ベンチマーク速度定数（`SPEED_LOW_MPS=6.0`, `SPEED_MID_MPS=10.0`）・抗チート評価式（`EvaluationMetric.deterministic_score`）の単一正本。
- `milcy/origami/`: 20 工程パラメトリック折り紙文法・2.5D 展開・Tier 0 検証・MCTS 骨格探索。
- `milcy/aero/`:
  - `vlm.py`: 折りたたまれた 3D メッシュ（`FoldedFace.poly3d`）から構造化スパン×コード格子を抽出し、後流ダウンウォッシュ込みの Kutta-Joukowski 法で $C_L, C_{Di}, C_m, C_{l0}, C_{n0}$ を直接計算する 3D VLM ソルバー。
  - `flight_6dof.py`: `VLMPolar` で駆動する最小・エネルギー受動 6DoF RK4 積分器（`dt <= 0.002s`）。
  - `benchmark.py`: 無風水平射出ベンチマーク（`DeterministicFlightBenchmark`）。
- `milcy/search/`・`milcy/trim/`・`milcy/eval/`: 3D MAP-Elites、Nelder-Mead トリム最適化、Stage 4 頑健性評価（Dryden 乱流・射出ジッター・高ピッチ回復）。
- `milcy/cli.py`・`config/milcy_map_elites.yaml`: CLI エントリーポイントとグリッド・ベンチマーク・トリム設定の単一正本。

## 2. Guardrails（常駐制約）
- **Plan & Todo 先行**: 変更・調査に着手する前に方針とタスクを整理してから実行する。
- **Zero-Placeholder**: `TODO`・`...`・空関数・スタブでの完了を禁止する。
- **収束的監査ルール（無限モグラ叩き禁止）**:
  - 抽象的な「物理の粗探し」を際限なく続けない。変更・指摘は必ず **最小再現 `pytest`（または再現候補 JSON）** を伴う P0/P1 欠陥（保存則違反・最適化チート・座標系/符号誤り・設定断絶・クラッシュ）に限定する。
  - P0/P1 を修正したら必ず `tests/test_audit_regressions.py` 等の回帰テストへ固定してから完了とする。
- **Branch & CI 運用**:
  - 大規模変更は `mission/<slug>` または `fix/<slug>` ブランチで作業し、ローカルで `pytest -v` を通してからプッシュする。
  - GitHub Actions（`.github/workflows/ci.yml`）の `shell` は `bash` 固定。

## 3. Critical Traps（物理・数値・最適化の不変条件）
- **座標系（厳守）**: `milcy/origami/domain.py`・`vlm.py`・`flight_6dof.py` はすべて **`+X` 前方（機首）、`+Y` 上向き（揚力）、`+Z` 右/スパン方向** の右手系。
  - 回転行列は $R = R_y(\psi) R_z(\theta) R_x(\phi)$。オイラー角微分は必ず `euler_rates_from_body_omega` を使用（`[p, r, q]` 直結禁止）。
  - `+Y` 上向き系では正のヨー角が機首左向きのため、方向静安定（風見鶏安定）は **`cn_beta < 0`** が必須。
  - MCTS 等の左右対称性評価は Y 軸ではなく **Z 軸（`cg_m[2]`）** を使う。
- **エネルギー受動性**: 迎え角は符号保持 `atan2(-vy, vx)`（`abs(vx)` 禁止）とし、抗力は常に相対風速と逆向き（`-D * v_hat`）に作用させて、後退気流・テールスライドでも無風下で $\mathbf{F}_{\text{aero}} \cdot \mathbf{v}_{\text{body}} \le 0$ を保証する。
- **VLM 構造化格子と二重計上禁止**:
  - 非構造三角形に馬蹄渦を貼ると上流後縁渦が下流選点を貫通して AIC が破綻するため、構造化格子サンプリングを維持する（全対角負・低条件数）。
  - `ParametricOrigamiCompiler` が既に 3D メッシュへエレボン折りを反映しているため、`benchmark.py` から `vlm.evaluate_mesh` へは `elevon_deg=0.0` を渡す（二重計上禁止）。
  - 揚力パネル `< 2` の退化メッシュは `VLMPolar.valid=False` として棄却する（合成グライダー極線へのフォールバック禁止）。
- **抗チート評価**:
  - `benchmark.py` は `EvaluationMetric.deterministic_score` を使用し、墜落 0 点化・地面スレスレ罰則を維持する。
  - `robustness.py` は最低滞空時間・最低滑空距離を満たさない自由落下（非飛行レンガ）を生存扱いしない。
- **折り紙変異制約**: 100gsm A4 紙では `crease_offset_u != 0.5` で Kawasaki/Maekawa 違反、`fold_count >= 6` で Gallivan 厚み限界違反が 100% 発生するため、コンパイラを連動改修しない限り変異範囲を逸脱させない。

## 4. 検証コマンド
```bash
pytest -v
python -m milcy.cli --iterations 10 --seed 42 --output-dir output/milcy
```
