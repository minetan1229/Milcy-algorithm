# Related Work, Research Questions, and Contributions

本ドキュメントは、`Milcy-algorithm` の学術的位置付けを **3 つの研究軸** に沿って体系整理し、先行研究との差分比較、明確な **Research Questions (RQ1〜RQ3)**、および **シミュレーション内（in simulation）に厳密限定した Contributions** を定義する。

---

## 1. 関連研究の体系整理（3 軸）

### 軸 1: Quality-Diversity (QD) 最適化とサロゲート支援探索

従来の単目的・多目的最適化が単一最適解やパレート前線の探索に焦点を当てるのに対し、**Quality-Diversity (QD)** 最適化は行動記述子（Behavior Descriptor; BD）空間を網羅的に照明（illumination）しつつ、各ニッチ内で高性能なエリート集合を同時に獲得する枠組みである [Mouret & Clune, 2015; Pugh et al., 2016]。

- **MAP-Elites と基盤理論**: Mouret & Clune (2015) は特徴空間を離散格子に分割して各セルの最高性能個体を保持する MAP-Elites を提案し、Cully et al. (2015) はロボット損傷適応におけるレパートリ生成へ応用した。Cully & Demiris (2018) は QD アルゴリズムをアーカイブ構造と選択・変異機構に分解した統一的モジュラー枠組みを整理している。
- **高次元化・効率化の拡張**: Vassiliades et al. (2018) は重心ボロノイ分割を用いる CVT-MAP-Elites により高次元行動空間でのセル爆発を抑制した。Fontaine et al. (2020) は共分散行列適応（CMA-ES）のエミッタを MAP-Elites に統合した CMA-ME を提案し、連続空間での収束速度を大幅に高めた。Hagg et al. (2018) は QD により空力形状のプロトタイプ群を自動抽出する設計支援を示した。
- **サロゲート支援 QD（SAIL）**: 空力数値解析のように評価コストが高い領域では、Gaier et al. (2018) の **SAIL (Surrogate-Assisted Illumination)** がガウス過程（GP）サロゲートと上側信頼限界（UCB）獲得関数を用いて候補を事前選別し、実シミュレーション評価回数を削減する手法を確立した。

`Milcy-algorithm` は 3 次元行動空間（翼面荷重・静安定余裕・アスペクト比、`6×6×6 = 216` ニッチ）上の MAP-Elites（SAIL 型 RBF/GP 事前スクリーニング付き）および CMA-ME エミッタを統一評価し、**アーカイブ登録を全件物理評価実測値に限定**する設計をとる。

### 軸 2: 計算折り紙と折り紙工学設計

単一平板（A4 コピー用紙）を切り込みや接着なしで 3 次元構造へ変換する問題には、計算幾何学および構造工学の厳密な幾何学的制約が課される [Demaine & O'Rourke, 2007]。

- **平坦折り畳み可能性の必要十分条件**: 単一頂点まわりの平坦折り畳み（flat-foldability）は、山折り・谷折りの本数差に関する **前川の定理（$|M - V| = 2$）** [Kasahara & Takahama, 1987] と、交互セクタ角和に関する **川崎の定理（$\sum \theta_{2k} = \sum \theta_{2k+1} = 180^\circ$）** [Kawasaki, 1989] に支配される。
- **計算折り紙設計と剛体折り紙**: Lang (1996, 2018) は TreeMaker や展開図幾何理論を通じて、目標骨格から展開図を体系生成するアルゴリズムを確立した。Tachi (2009, 2010) は 4-valent 頂点を中心とする剛体折り紙（rigid-foldable origami）および任意多面体の展開図化を定式化した。Filipov et al. (2015) は折紙チューブ結合により高剛性かつ再構成可能な軽量構造が得られることを示した。
- **有限紙厚の物理制約**: ゼロ厚理想シートの仮定は実機製作時に破綻するため、Gallivan (2002) は単一方向への $n$ 回折り畳みに必要な最小紙長 $L_{\min}(t, n) = \frac{\pi t}{6}(2^n + 4)(2^n - 1)$ を導出した。

`Milcy-algorithm` は、これら計算折り紙制約（川崎・前川定理、Gallivan 紙厚曲げ限界、自己貫通・把持制約、および `strict_v2` 時のヒンジ層貫通・積層上限 20 層検査；非 strict モードでは無切断 4-Valent 対角ガセットも対応）を **Tier 0 物理ゲート** として探索ループ前段へ組み込み、手折り可能な純粋 A4 無バラスト（`80 g/m²`, `0.0 g`）機体のみを空力評価へ通す点に特徴がある。

### 軸 3: 低レイノルズ数・低アスペクト比平板空力と紙飛行機・MAV 飛行力学

紙飛行機の飛行領域は弦長レイノルズ数 $Re \approx 10^4\text{--}10^5$、アスペクト比 $\text{AR} \approx 0.6\text{--}1.3$ の極低 AR・低 Re 平板翼領域に属し、古典的な高 AR 揚力線理論だけでは精度が不十分である。

- **低 AR 揚力勾配と前縁剥離渦揚力**: Helmbold (1942) は低 AR 翼の揚力傾斜近似式を導出し、Polhamus (1966) は前縁吸引アナロジーにより鋭利な前縁を持つ低 AR デルタ翼の非線形渦揚力 $C_{L,v} = K_v \sin^2\alpha \cos\alpha$ を定式化した。
- **低 Re 平板翼の風洞実験・レビュー**: Pelletier & Mueller (2000)、Mueller & DeLaurier (2003)、および Torres & Mueller (2004) は $Re \approx 10^4\text{--}10^5$・低 AR 平板翼の風洞データを系統計測し、薄い平板の急激な非線形揚力特性・層流剥離泡・低抗力下限を明らかにした。Wang (2005) は非定常渦力学の観点から低 Re 飛翔体の流体力を総説している。
- **パネル法・飛行力学・CFD 検証**: Katz & Plotkin (2001) は 3 次元渦格子法（VLM）および Trefftz 面誘導抗力の数値解法を体系化した。Stengel (2004) は 6 自由度剛体飛行力学・静安定余裕・動安定微係数・Dryden 乱流モデルの標準定式化を与えている。さらに CFD の離散化不確かさ評価には Celik et al. (2008) による ASME V&V 20-2009 Grid Convergence Index (GCI) が標準手順として用いられる。

`Milcy-algorithm` は、折り畳まれた 3D メッシュから直接 3D VLM パネルを構築し、OpenFOAM 3D 粘性 RANS（`kOmegaSSTLM`）による 4 パラメータ MAP-Huber 校正（`polhamus_kv`, `cd0_form_offset`, `oswald_efficiency_cap`, `x_ac_shift_c`）と単一正本（SSOT）空力モデルを介して、決定論的 6DoF RK4 軌道積分および準静的エラスティカ空力弾性ゲートへ接続する。

---

## 2. 先行研究との差分比較表

| 研究群 / フレームワーク | 表現・製造制約（折り紙物理） | 空力モデル忠実度 | 6DoF 飛行力学・空力弾性 | 多様性探索（QD） | 多忠実度 CFD 校正・V&V | 実機検証（Sim-to-Real） |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **古典 QD / SAIL** [Mouret & Clune, 2015; Gaier et al., 2018; Fontaine et al., 2020] | 連続パラメータ翼型・ロボット関節（折り畳み制約なし） | 2D XFoil あるいは静的力学モデル | なし（静的 $L/D$ 等） | あり（MAP-Elites / SAIL / CMA-ME） | なし（単一忠実度） | 一部ロボットで実施 [Cully et al., 2015] |
| **計算折り紙設計** [Lang, 1996, 2018; Tachi, 2009, 2010; Filipov et al., 2015] | 厳密な展開図・剛体折り・平坦折り条件 | なし（幾何・構造剛性中心） | なし | なし | なし | 物理試作あり（構造用途） |
| **低 Re・低 AR 空力研究** [Pelletier & Mueller, 2000; Torres & Mueller, 2004; Polhamus, 1966] | 剛体平板・デルタ翼モデル（単一シート多層折りなし） | 風洞実験・解析渦揚力モデル | 静的極曲線中心 | なし | 実験基準 | 風洞実験で検証済み |
| **Milcy-algorithm（本研究）** | **純粋 A4 無切断・無バラスト・Tier 0 `strict_v2`（川崎/前川/Gallivan/ヒンジ層貫通/積層上限）** | **3D メッシュ直接 VLM + Polhamus/低 Re 校正（SSOT）** | **決定論的 6DoF RK4 + 準静的エラスティカ + Stage 4 Dryden 乱流** | **3D MAP-Elites + SAIL / CMA-ME（実測値のみ登録）** | **OpenFOAM 21 ケース 4-param MAP 校正 + ASME GCI + 解析解照合** | **未実施（シミュレーション内限定；Issue `#74` で計画中）** |

---

## 3. Research Questions (RQ1〜RQ3)

本研究は、**シミュレーション内（in simulation）の厳密な評価条件**のもとで以下の 3 つのリサーチクエスチョンを設定する。

- **RQ1（厳格手折り制約下での QD 探索有効性とバックエンド比較）**: 純粋 A4 無切断・無バラスト・Tier 0 `strict_v2` 物理折り畳み制約を満たす設計空間において、3D QD 探索（`full_milcy` および `cma_me`）は同一物理評価回数予算下のランダム探索（`random_search`）、単目的 `cma_es`、および手設計参照機体（3 種）と比較し、シミュレーション内の滑空性能（Best Score）と行動多様性（QD Score）をどのように向上できるか？
- **RQ2（各構成要素および多忠実度ゲートの寄与）**: 補助探索要素（SAIL サロゲート事前選別、Stage 2 モデル摂動ゲート、Stage 1 MCTS 骨格初期化）および物理・多忠実度ゲート（空力弾性座屈ゲート、Stage 2.5 高忠実度再評価、CFD 校正）は、低予算（150 評価）および高予算（1,000 評価）の厳密な多重比較（Holm-Bonferroni 補正・Cliff's $\delta$）のもとで、どの要素が統計的に有意な寄与を持ち、どの要素が帰無結果となるか？
- **RQ3（多忠実度 VLM–CFD 校正の精度と限界）**: 3D メッシュ直接 VLM に対し、統一純粋 A4 機体群の OpenFOAM 3D 粘性 RANS データから少数（4 パラメータ）MAP-Huber 校正を行うことで、未見機体（Leave-One-Airframe-Out CV）に対する空力係数（$C_L, C_D, C_m$）および $L/D$ 順位保存をどこまで改善でき、どのような数値的・物理的限界（格子収束性、外挿レジームの $C_m$ バイアス、手折り公差・湿度に対する失敗境界）が残存するか？

---

## 4. Contributions（in-simulation 範囲への厳密限定）

本研究の貢献は現時点で **シミュレーション内（in simulation）** における定式化・実装・再現可能な数値検証に限定され、実機での物理的優位性は主張しない（実機検証は Issue `#74` の課題とする）。

1. **C1: 厳格手折り物理制約統合型パラメトリック折り紙＋3D メッシュ直接 VLM/6DoF パイプライン**:
   純粋 A4 (`80 g/m²`, `0.0 g` バラスト) 無切断 4-Valent ガセット展開図（SO(3) 閉合・非スリバー検証済み）を `6〜24` 工程（コンパイラ出力 `9〜19` 工程）で生成し、Tier 0 `strict_v2` ゲート（川崎・前川定理、Gallivan 紙厚限界、把持・自己貫通・ヒンジ層貫通・積層上限 20 層）→ 3D メッシュ直接 VLM → 決定論的単位クォータニオン 6DoF RK4 → 準静的エラスティカ評価までを単一正本（SSOT）で接続し、解析解照合（Helmbold 揚力勾配・平衡滑空距離）まで含めたオープンソース基盤を構築した。
2. **C2: 現行 HEAD `strict_v2` 多シード QD ベンチマークによるバックエンド比較とアブレーションの誠実な実証**:
   現行クリーンツリー上の `strict_v2` ベンチマーク（`docs/data/paper_benchmarks.json`: 10 シード × 150 評価 × 7 変種、および §5.4.2 外部 20 シード × 1,000 評価 × 6 変種）において、QD 探索が `random_search`（`0.000`）および手設計 3 参照機体（`0.211–0.229`）を強く上回ること、低予算では SAIL サロゲートが有意に効く一方、高予算（1,000 評価）では `cma_me` が `full_milcy` を QD で有意に上回り（`7.515` vs `5.785`, Holm $p < 10^{-4}$）、`no_aeroelastic`・`no_stage25`・`no_perturbation` が有意に寄与する一方 `no_surrogate`・`no_mcts` は有意差未達であるというネガティブ結果を含めて完全開示した。
3. **C3: 統一純粋 A4 機体群による 4 パラメータ OpenFOAM 校正・ASME V&V 20 監査・報酬ハッキング検定**:
   CSG 水密 STL を用いた 7 機体 21 ケースの OpenFOAM `kOmegaSSTLM` データにより、境界張り付きゼロ（`active_bound_count = 0`）の 4 パラメータ校正を達成し（7-fold LOAO CV: $C_D$ RMSE `0.0153 → 0.0050`、$C_m$ 符号一致率 `76.2% → 85.7%`）、123 万セル ASME 3 格子 GCI（$C_D$ 単調収束 $\text{GCI}_{\text{fine}} = 2.46\%$）、エリート 10 機 vs 対照 10 機の報酬ハッキング検定（$L/D$ 過大評価なし）、および未解消課題（$C_m$ 振動収束・局所 $y^+ > 1$・Leave-Regime-Out 外挿劣化・手折り公差失敗境界）を定量報告した。
4. **C4: 実機 Sim-to-Real 検証へ直結する再現性・統計検定プロトコルの整備**:
   1:1 原寸 A4 展開図生成、設計レベル両側 Mann-Whitney U 検定（最低 4 vs 4 設計）、速度層別 Spearman 順位相関解析を行う検証ツール群（`tools/prepare_field_test_kit.py`, `tools/analyze_sim_to_real.py`）を整備し、Issue `#74` による今後の実機検証の再現基盤を確立した。

---

## 5. 参考文献 (References)

1. Celik, I. B., Ghia, U., Roache, P. J., Freitas, C. J., Coleman, H., & Raad, P. E. (2008). Procedure for Estimation and Reporting of Uncertainty Due to Discretization in CFD Applications. *Journal of Fluids Engineering*, 130(7), 078001.
2. Cully, A., Clune, J., Tarapore, D., & Mouret, J.-B. (2015). Robots that can adapt like animals. *Nature*, 521(7553), 503–507.
3. Cully, A., & Demiris, Y. (2018). Quality and Diversity Optimization: A Unifying Modular Framework. *IEEE Transactions on Evolutionary Computation*, 22(2), 245–259.
4. Demaine, E. D., & O'Rourke, J. (2007). *Geometric Folding Algorithms: Linkages, Origami, Polyhedra*. Cambridge University Press.
5. Filipov, E. T., Tachi, T., & Paulino, G. H. (2015). Origami tubes assembled into stiff, yet reconfigurable structures and metamaterials. *Proceedings of the National Academy of Sciences (PNAS)*, 112(40), 12321–12326.
6. Fontaine, M. C., Togelius, J., Nikolaidis, S., & Hoover, A. K. (2020). Covariance Matrix Adaptation for the Rapid Illumination of Behavior Space. In *Proceedings of the 2020 Genetic and Evolutionary Computation Conference (GECCO '20)*, 94–102.
7. Gaier, A., Asteroth, A., & Mouret, J.-B. (2018). Data-Efficient Design Exploration through Surrogate-Assisted Illumination. *Evolutionary Computation*, 26(3), 381–410.
8. Gallivan, B. C. (2002). *How to Fold Paper in Half Twelve Times: An "Impossible Challenge" Solved and Explained*. Historical Society of Pomona Valley.
9. Hagg, A., Asteroth, A., & Bäck, T. (2018). Prototype Discovery using Quality-Diversity. In *Parallel Problem Solving from Nature – PPSN XV*, LNCS 11101, 500–511. Springer.
10. Helmbold, H. B. (1942). Der unverwundene Ellipsenflügel als tragende Fläche. *Jahrbuch 1942 der Deutschen Luftfahrtforschung*, I, 111–113.
11. Kasahara, K., & Takahama, T. (1987). *Origami for the Connoisseur*. Japan Publications.
12. Katz, J., & Plotkin, A. (2001). *Low-Speed Aerodynamics* (2nd ed.). Cambridge University Press.
13. Kawasaki, T. (1989). On the relation between mountain-creases and valley-creases of a flat origami. In *Proceedings of the First International Meeting of Origami Science and Technology*, 229–237.
14. Lang, R. J. (1996). A computational algorithm for origami design. In *Proceedings of the Twelfth Annual Symposium on Computational Geometry (SoCG '96)*, 98–105.
15. Lang, R. J. (2018). *Twists, Tilings, and Tessellations: Mathematical Methods for Geometric Origami*. A K Peters / CRC Press.
16. Mouret, J.-B., & Clune, J. (2015). Illuminating search spaces by mapping elites. *arXiv preprint arXiv:1504.04909*.
17. Mueller, T. J., & DeLaurier, J. D. (2003). Aerodynamics of Small Vehicles. *Annual Review of Fluid Mechanics*, 35, 89–111.
18. Pelletier, A., & Mueller, T. J. (2000). Low Reynolds Number Aerodynamics of Low-Aspect-Ratio, Thin/Flat/Cambered-Plate Wings. *Journal of Aircraft*, 37(5), 825–832.
19. Polhamus, E. C. (1966). *A Concept of the Vortex Lift of Sharp-Edge Delta Wings Based on a Leading-Edge-Suction Analogy*. NASA Technical Note TN D-3767.
20. Pugh, J. K., Soros, L. B., & Stanley, K. O. (2016). Quality Diversity: A New Frontier for Evolutionary Computation. *Frontiers in Robotics and AI*, 3, 40.
21. Stengel, R. F. (2004). *Flight Dynamics*. Princeton University Press.
22. Tachi, T. (2009). Generalization of Rigid-Foldable Quadrilateral-Mesh Origami. *Journal of the International Association for Shell and Spatial Structures (IASS)*, 50(3), 173–179.
23. Tachi, T. (2010). Origamizing Polyhedral Surfaces. *IEEE Transactions on Visualization and Computer Graphics*, 16(2), 298–311.
24. Torres, G. E., & Mueller, T. J. (2004). Low-Aspect-Ratio Wing Aerodynamics at Low Reynolds Numbers. *AIAA Journal*, 42(5), 865–873.
25. Vassiliades, V., Chatzilygeroudis, K., & Mouret, J.-B. (2018). Using Centroidal Voronoi Tessellations to Scale Up the Multidimensional Archive of Phenotypic Elites Algorithm. *IEEE Transactions on Evolutionary Computation*, 22(4), 623–630.
26. Wang, Z. J. (2005). Dissecting Insect Flight. *Annual Review of Fluid Mechanics*, 37, 183–210.
