# Milcy-algorithm

紙飛行機の**形態創発 (Morphogenetic Emergence)** を行うための **Quality-Diversity (QD / MAP-Elites)** 自律探索アルゴリズムです。

[`minetan1229/air_simulation`](https://github.com/minetan1229/air_simulation) から責務を分離し、経験式 6DoF（マクロ変数サロゲート）ではなく **「3D 折り紙メッシュ → 3D 渦格子法 (VLM) による直接空力計算 → 軽量 6DoF 軌道積分」** のクリーンな構成で再設計しています。

## アーキテクチャ

1. **Stage 1: 20 工程パラメトリック折り紙文法 + MCTS (`milcy/origami/`)**
   - 折り紙展開図から 3D メッシュ (`FoldedFace.poly3d`) を構築し、把持部・自己貫通・厚み制約（Tier 0）を検証します。
2. **Stage 2: 3D メッシュ直接 VLM + 軽量 6DoF + 3D MAP-Elites (`milcy/aero/`, `milcy/search/`)**
   - `milcy/aero/vlm.py`: 折りたたまれた 3D ポリゴン群を直接馬蹄渦パネルへ変換し、ウィングレット・上反角・エレボン・キール・重心位置から $C_L(\alpha), C_{Di}(\alpha), C_m(\alpha)$ を直接算出します。
   - `milcy/aero/flight_6dof.py`: VLM 極曲線で駆動するエネルギー受動・チート耐性付きの軽量 6DoF RK4 積分器です。
   - `milcy/search/`: 翼面荷重・静安定余裕・アスペクト比の 3 次元行動空間を探索します。
3. **Stage 3: Nelder-Mead 局所トリム最適化 (`milcy/trim/`)**
   - 上位エリートのエレボン角・上反角を連続最適化します。
4. **Stage 4: 多次元頑健性ストレステスト (`milcy/eval/`)**
   - Dryden 乱流、射出ロール/ヨー摂動、高ピッチ投射、手折り非対称、CGずれ、複合外乱の 16 フライトを一括評価します。
5. **オフライン CFD 校正・可視化・A4 展開図 (`milcy/cfd/`, `tools/`, `config/`)**
   - `milcy/cfd/`: 水密薄肉 STL 出力、OpenFOAM `kOmegaSSTLM` ケース生成、VLM/6DoF 校正（`config/cfd_calibration.json`）。
   - `tools/`: Three.js 3D ビューア、印刷用 A4 展開図・折り方マニュアル生成、OpenFOAM 校正/スポット検証 CLI。

## クイックスタート

```bash
pip install -e ".[dev]"
pytest -q
python -m milcy.cli --iterations 20 --seed 42
```

## ドキュメント

- [リポジトリ構造マップ（AI・開発者向け索引）](docs/REPO_MAP.md)
- [アーキテクチャ & 物理忠実・高効率ロードマップ](docs/ARCHITECTURE_AND_ROADMAP.md)
- [milcy プロジェクト実践ガイド](docs/MILCY_PROJECT_GUIDE.md)
- [高校生でもわかる！AI紙飛行機研究所「milcy」完全入門](docs/MILCY_FOR_HIGH_SCHOOL.md)

## GPU・バッチ高速化

`milcy/aero/vlm.py`（AIC・後流計算）および `milcy/aero/flight_6dof.py`（`simulate_batch`）は NumPy (CPU) / CuPy (CUDA GPU) の共通テンソル実装になっています。

```bash
# CUDA GPU 環境（CuPy 導入）
pip install -e ".[gpu]"
python -m milcy.cli --device cuda --batch-size 32 --iterations 200
```
