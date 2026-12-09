# Milcy-algorithm

紙飛行機の**形態創発 (Morphogenetic Emergence)** を行うための **Quality-Diversity (QD / MAP-Elites)** 自律探索アルゴリズムです。

[`minetan1229/air_simulation`](https://github.com/minetan1229/air_simulation) から責務を分離し、経験式 6DoF（マクロ変数サロゲート）ではなく **「3D 折り紙メッシュ → 3D 渦格子法 (VLM) による直接空力計算 → 軽量 6DoF 軌道積分」** のクリーンな構成で再設計しています。

## アーキテクチャ

1. **Stage 1: 9〜17 工程パラメトリック折り紙文法 + MCTS (`milcy/origami/`)**
   - 折り紙展開図から 3D メッシュ (`FoldedFace.poly3d`) を構築し、川崎・前川定理、Gallivan 紙厚限界、把持部、自己貫通制約（Tier 0）を検証します。
2. **Stage 2: 3D メッシュ直接 VLM + 軽量 6DoF + 3D MAP-Elites (`milcy/aero/`, `milcy/search/`)**
   - `milcy/aero/vlm.py`: 折りたたまれた 3D ポリゴン群を直接馬蹄渦パネルへ変換し、ウィングレット・上反角・エレボン・キール・重心位置から $C_L(\alpha), C_{Di}(\alpha), C_m(\alpha)$ および横・方向安定微係数を直接算出します（`config/cfd_calibration.json` による OpenFOAM 校正を適用）。
   - `milcy/aero/flight_6dof.py`: VLM 極曲線で駆動するエネルギー受動・単位クォータニオン `(B, 13)` 6DoF RK4 積分器です。
   - `milcy/search/`: 翼面荷重 `[0.18, 0.34]`・静安定余裕 `[0.10, 0.65]`・アスペクト比 `[0.62, 1.25]` の 3 次元行動空間（`6×6×6 = 216` ニッチ）を探索します（SAIL 型 RBF/GP 事前スクリーニング対応）。
3. **Stage 3: Nelder-Mead 局所トリム最適化 (`milcy/trim/`)**
   - 上位エリートのエレボン角・上反角を解析トリム初期解から連続最適化します。
4. **Stage 4: 多次元頑健性ストレステスト (`milcy/eval/`)**
   - Dryden 乱流（5）・射出ジッター（4）・高ピッチ 18° 回復（1）・手折り左右非対称（2）・CG シフト（2）・複合外乱（2）の計 **16 フライト**を一括バッチで評価します。
5. **CFD 校正・STL 出力 (`milcy/cfd/`, `config/cfd_calibration.json`)**
   - `milcy/cfd/stl_export.py` / `openfoam_case.py` / `calibration.py`: 薄肉 STL 生成、OpenFOAM `kOmegaSSTLM` ケース生成、VLM 4 パラメータ校正とホールドアウト検証を行います。

## クイックスタート

```bash
pip install -e ".[dev]"
pytest -q
python -m milcy.cli --iterations 20 --seed 42
# アブレーション実行例（SAIL/MCTS/トリム無効化・摂動重み変更、summary.json に qd_score / config_snapshot を出力）
python -m milcy.cli --iterations 20 --seed 42 --no-surrogate --no-mcts --no-trim --perturbation-weight 0.0
```

## 補助ツール (`tools/`)

| スクリプト | 用途 |
| :--- | :--- |
| `tools/view_milcy_elite.py` | 探索結果 JSON から Three.js 3D ビューア＆折り紙展開図 HTML を生成 |
| `tools/generate_printable_a4.py` | エリート機体 JSON から印刷用 A4 展開図・折り手順マニュアルを生成 |
| `tools/export_origami_stl.py` | 機体 JSON から薄肉重畳閉角柱 STL（非単一多様体）および OpenFOAM ケースを出力 |
| `tools/calibrate_from_openfoam.py` | OpenFOAM 3D 粘性 CFD 結果を用いた VLM 校正（`config/cfd_calibration.json`）を実行 |
| `tools/verify_elites_with_cfd.py` | 上位エリート機体の OpenFOAM スポット監査を実行 |
| `tools/run_paper_benchmarks.py` | 多シード比較・アブレーション実験（`docs/data/paper_benchmarks.json` / `.md`）を実行 |
| `tools/run_openfoam_vv_suite.py` | OpenFOAM 格子収束（ASME V&V 20 GCI）・$y^+$・非定常 PIMPLE・低 AR 検証スイートを実行 |
| `tools/analyze_sim_to_real.py` | A4 実機 Sim-to-Real 飛行試験テンプレート生成および層別統計解析を実行 |

## ドキュメント

- [アーキテクチャ & 物理忠実・高効率ロードマップ](docs/ARCHITECTURE_AND_ROADMAP.md)
- [milcy プロジェクト実践ガイド](docs/MILCY_PROJECT_GUIDE.md)
- [高校生でもわかる！AI紙飛行機研究所「milcy」完全入門](docs/MILCY_FOR_HIGH_SCHOOL.md)
- [学術論文向け検証・妥当性確認・限界開示ガイド](docs/PAPER_VERIFICATION_AND_LIMITATIONS.md)
- [エージェント運用規約・ガードレール](AGENTS.md)

## GPU・バッチ高速化

`milcy/aero/vlm.py`（AIC・後流計算）および `milcy/aero/flight_6dof.py`（`simulate_batch`）は NumPy (CPU) / CuPy (CUDA GPU) の共通テンソル実装になっています。

```bash
# CUDA GPU 環境（CuPy 導入）
pip install -e ".[gpu]"
python -m milcy.cli --device cuda --batch-size 32 --iterations 200
```
