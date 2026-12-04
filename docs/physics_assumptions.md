# Milcy-algorithm 物理仮定・数理定式化および適用限界リファレンス

本ドキュメントは、`Milcy-algorithm` の各物理モジュール（3D 渦格子法 VLM、OpenFOAM 較正、6自由度剛体力学、準静的空力弾性、折り紙幾何）における数理モデル、意図的な設計トレードオフ、および物理的適用限界を整理したリファレンスです。

## 1. 座標系・無次元化・基本不変条件

- **右手系機体座標系** (`milcy/origami/domain.py`, `milcy/aero/vlm.py`, `milcy/aero/flight_6dof.py`, `milcy/cfd/openfoam_case.py`):
  - `+X`: 機首方向（前方）
  - `+Y`: 上向き（揚力方向）
  - `+Z`: 右翼方向（スパン方向）
- **回転行列と単位クォータニオン**:
  - 機体座標系から慣性（世界）座標系への変換は $R = R_y(\psi) R_z(\theta) R_x(\phi)$。
  - 姿勢積分は単位クォータニオン $\dot{q} = \frac{1}{2} q \otimes (0, p, q, r)$ を用い、RK4 各段およびステップ終了時に正規化する。
- **角速度と静安定の符号**:
  - $p$（$+X$ 軸まわり右翼下げロール）、$q$（$+Y$ 軸まわり機首左向きヨー）、$r$（$+Z$ 軸まわり機首上げピッチ）。
  - 縦静安定: $C_{m\alpha} < 0$。方向静安定（風見鶏安定）: $C_{n\beta} < 0$。上反角効果: $C_{l\beta} < 0$。
- **モーメント無次元化の統一**:
  - ピッチモーメント係数 $C_m = M_z / (q_\infty S_{\text{ref}} c_{\text{ref}})$。
  - ロール・ヨーモーメント係数 $C_l = M_x / (q_\infty S_{\text{ref}} b_{\text{ref}})$, $C_n = M_y / (q_\infty S_{\text{ref}} b_{\text{ref}})$。
  - OpenFOAM `forceCoeffs` は全 3 軸モーメントを `lRef = c_ref` かつ風軸（`dragDir` / `liftDir`）で出力するため、`milcy/cfd/openfoam_case.py:parse_openfoam_force_coeffs` で $(c_{\text{ref}} / b_{\text{ref}})$ スケーリングおよび迎角 $\alpha$ による風軸→機体軸回転変換を行う。

## 2. 3D 渦格子法 (VLM) と OpenFOAM `kOmegaSSTLM` 4パラメータ較正

### 2.1 順モデル（SSOT: `milcy/aero/aero_model.py`）
VLM ポーラ構築 (`milcy/aero/vlm.py`)、6DoF 積分 (`milcy/aero/flight_6dof.py`)、CFD 較正 (`milcy/cfd/calibration.py`) は同一の付着流順モデルを共有する:
- 低アスペクト比粘性揚力傾斜補正: `low_ar_cl_scale(AR, blend)`
- Polhamus 前縁剥離渦揚力:
  $$C_{L,v} = K_{v,\text{eff}}(\text{AR}) \sin^2\alpha \, |\cos\alpha| \, \operatorname{sgn}(\alpha), \quad K_{v,\text{eff}} = K_v \max\!\left(0, 1 - \frac{\text{AR}}{3}\right)$$
- 渦抗力・誘導抗力:
  $$C_D = C_{D0}(Re) + k_{\text{eff}} C_{L,\text{lin}}^2 + |C_{L,v} \tan\alpha|, \quad k_{\text{eff}} = \frac{1}{\pi \, e_{\text{cap}} \, e_{\text{VLM}} \, \text{AR}}$$
- 渦ピッチングモーメント寄与:
  $$C_{m,v} = (x_{\text{ac,rel}} + \Delta x_{\text{vortex}}) C_{L,v}, \quad x_{\text{ac,rel}} = \frac{C_{m\alpha}}{C_{L\alpha}} = x_{\text{ac,VLM}} + \Delta x_{\text{ac,cal}}$$
  ここで $\Delta x_{\text{vortex}} = +0.08$ は前縁剥離渦の圧力中心が線形空力中心より前方にある効果を表現する。

### 2.2 適用限界と根拠
1. **固定後流方向 (`wake_dir = (-1, 0, 0)`)**:
   - 線形 VLM の定石（Katz & Plotkin）に従い、小迎角領域（$|\alpha| \le 10^\circ$）では後流を機体 $-X$ 方向に固定する。主流方向との差による誘導抗力・揚力傾斜の誤差は $O(1 - \cos\alpha) \approx 1.5\%$ 以下であり、高迎角の非線形渦揚力・渦抗力は Polhamus 項と OpenFOAM 較正で補完する。
2. **低レイノルズ数 ($Re \sim 5\times 10^4 - 2\times 10^5$) と Polhamus 上限・渦崩壊**:
   - `config/cfd_calibration.json` において `polhamus_kv = 2.20` であっても、A4 紙飛行機の典型アスペクト比 $\text{AR} \in [1.0, 1.5]$ では実効値 $K_{v,\text{eff}} \in [1.10, 1.47]$ となり、低 AR デルタ翼の実験範囲と整合する。
   - 迎角が失速角（$\alpha_{\text{stall}} \approx 16^\circ - 20^\circ$）を超え前縁渦崩壊（vortex breakdown）が生じる領域では、Hoerner 平板モデル（$C_L = 2\sin\alpha\cos\alpha|\cos\alpha|$, $C_D = C_{D0} + 2\sin^2\alpha$）へ $C^1$ 滑らかに遷移する。
3. **OpenFOAM STL 数値厚みと較正データ規模**:
   - `snappyHexMesh` によるメッシュ生成安定性のため、CFD 検証用 STL は数値厚み `2.0 mm`（実紙厚約 `0.125 mm` に対し約 16 倍）で水密シェル化する。この数値厚みによる形状抗力の増加分は `cd0_form_offset` に吸収されるため、絶対抗力値ではなく実機比較・順位相関（Spearman $\rho$）および Leave-One-Airframe-Out ホールドアウト誤差で妥当性を評価する。
   - 自由度 4 の MAP 正則化較正（`polhamus_kv`, `cd0_form_offset`, `oswald_efficiency_cap`, `x_ac_shift_c`）を採用し、少数 CFD ケースでの過学習を抑制する。

## 3. 6自由度剛体力学と時間積分 (`milcy/aero/flight_6dof.py`)

- **エネルギー受動性**:
  - 抗力・揚力・横力を互いに直交する 3D 風軸基底 $(e_D = -\hat{v}, e_L, e_Y = \hat{v} \times e_L)$ で構成することで、任意の $(\alpha, \beta)$（後退気流を含む）において無風下の空力並進仕事率 $\mathbf{F}_{\text{body}} \cdot \mathbf{v}_{\text{body}} = -D V \le 0$ を厳密保証する。
- **見かけ質量（Added Mass）と非定常空力の適用限界**:
  - A4 紙飛行機（質量 $m \approx 5\text{ g}$、翼面積 $S \approx 0.025\text{ m}^2$、代表翼弦 $c \approx 0.25\text{ m}$）では、無次元質量比 $\mu = m / (\rho S c) \approx 0.6 - 1.2$ となり、一般航空機（$\mu \gg 10$）に比べて周囲空気の見かけ質量効果が相対的に大きい。
  - 定常滑空（加速度・角加速度が十分小さい領域）では見かけ質量項が消滅するため、滑空比および静釣合いへの影響はない。一方、射出直後の急激な引き起こしや強突風応答（Stage 4）では実効慣性が過小評価され得る点、および非定常ダウンウォッシュ遅れを準定常近似 $C_{m\dot{\alpha}} = 0.35 C_{mq}$ としている点を適用限界として明記する。

## 4. 準静的空力弾性モデル (`milcy/aero/aeroelastic.py`, `milcy/aero/benchmark.py`)

- **直交異方性紙剛性と非線形 Elastica 梁**:
  - 紙の抄紙方向（MD/CD）の異方性を古典積層理論（4 階コンプライアンステンソル変換）でスパン方向有効ヤング率 $E_{\text{span}}$ へ変換する。
  - 代表荷重速度 `10 m/s`（最大 3.5g 制限）における片持ち翼の大変形を、非伸長 Cosserat/Elastica 方程式（法線フォロワー荷重 IVP）で解き、先端たわみ比・実効上反角増加・座屈ペナルティを算出する。
- **適用限界**:
  - デルタ翼のスパン方向テーパーによる $EI(z)$ 変化と楕円/三角揚力分布を、平均翼弦 $c_{\text{mean}}$ の一様 $EI$ および等価荷重係数 `0.45` で代表する低次スクリーニングモデルである。
  - 翼弦方向のねじり変形（washout）および動的フラッターは対象外であり、過大たわみ・座屈を起こす極薄・過大スパン設計を構造的に排除することを主目的とする。

## 5. 折り紙幾何・質量分布・Tier 0 制約 (`milcy/origami/`)

- **A4 無切断・面積保存**:
  - $210\text{ mm} \times 297\text{ mm}$ の単一シートに対する剛体回転連鎖（ヒンジツリー）により、展開後の全面積和は A4 面積 $0.06237\text{ m}^2$ を機械精度（相対誤差 $< 10^{-14}$）で保存する。
- **質量分布・完全 3x3 慣性テンソル**:
  - 多層折りの各三角形パネルの厳密 2 次モーメント積分により重心および完全 3x3 慣性テンソル $(I_{xx}, I_{yy}, I_{zz}, I_{xy}, I_{xz}, I_{yz})$ を算出し、ノーズバラスト（最大 `1.5 g`）は平行軸の定理で厳密合成する。
- **折畳み性・把持・自己貫通ゲート**:
  - Gallivan 紙厚曲げ限界、川崎・前川定理（2.5D 反射リプレイ含む）、3D 辺貫通・共面交差検査、キール把持寸法（高さ $\ge 8\text{ mm}$、長さ $\ge 30\text{ mm}$、層数 $\ge 2$）を Tier 0 で強制する。
