# Methods & Equation-to-Code 1-to-1 Map

本ドキュメントは、`Milcy-algorithm` の論文手法節で参照する全数式（**Eq. 1〜Eq. 28**）と、リポジトリ内の実装ファイル・関数／メソッド・行番号との **1 対 1 対応表** を提供する。座標系は全モジュール共通で右手系（$+X$: 機首前方、$+Y$: 上向き揚力方向、$+Z$: 右スパン方向）とする。

---

## 1. 数式–コード 1対1 クイックインデックス

| Eq. | 数式・物理モデル概要 | 実装ファイル | 関数 / メソッド / シンボル | 行番号 |
| :---: | :--- | :--- | :--- | :---: |
| Eq. 1 | 紙厚 $t = (\text{gsm}\times 10^{-3})/\rho_{\text{paper}}$ | `milcy/origami/compiler.py` | `paper_thickness_m` | L54–L62 |
| Eq. 2 | 機首積層厚（スプリングバック含む） | `milcy/origami/compiler.py` | `folded_nose_thickness_m` | L65–L78 |
| Eq. 3 | Gallivan 紙厚曲げ限界長 $L_{\min}(t, n)$ | `milcy/origami/compiler.py` | `gallivan_min_fold_length_m` | L81–L96 |
| Eq. 4 | 川崎の定理・前川の定理（平坦折り頂点監査） | `milcy/origami/compiler.py` | `check_vertex_kawasaki_maekawa` / `validate_crease_pattern_physics` | L112–L138 / L163–L618 |
| Eq. 5 | 有限束縛渦 Biot-Savart 誘導速度（コア正則化付き） | `milcy/aero/vlm.py` | `VLMSolver._bound_vortex_tensor_xp` | L720–L753 |
| Eq. 6 | 半無限後流渦 Biot-Savart 誘導速度 | `milcy/aero/vlm.py` | `VLMSolver._trailing_wake_tensor_xp` | L662–L708 |
| Eq. 7 | AIC 行列構築と Tikhonov 正則化・循環連立方程式 | `milcy/aero/vlm.py` | `VLMSolver._build_aic` / `solve_alpha` | L759–L778 / L793–L824 |
| Eq. 8 | Kutta-Joukowski パネル流体力・重心まわりモーメント | `milcy/aero/vlm.py` | `VLMSolver.solve_alpha` / `evaluate_mesh_multi_speed` | L828–L849 / L1208–L1224 |
| Eq. 9 | 2 点 Gauss-Legendre Trefftz 面誘導抗力 $C_{Di}$ | `milcy/aero/vlm.py` | `VLMSolver.solve_alpha` / `evaluate_mesh_multi_speed` | L852–L885 / L1189–L1205 |
| Eq. 10 | Blasius 層流摩擦・形状・積層・鈍頭 $C_{D0}(Re)$ | `milcy/aero/vlm.py` | `VLMSolver.evaluate_mesh_multi_speed` (`_cd0_components_for_speed`) | L1139–L1153 |
| Eq. 11 | 垂直面 Helmbold 横・方向静安定およびストリップ動安定微係数 | `milcy/aero/vlm.py` | `_estimate_lateral_derivatives_full` / `evaluate_mesh_multi_speed` | L157–L266 / L1259–L1300 |
| Eq. 12 | 低 AR 揚力傾斜スケーリング係数 | `milcy/aero/aero_model.py` | `low_ar_cl_scale` | L16–L21 |
| Eq. 13 | 実効 Polhamus 前縁剥離渦係数 $K_v(\text{AR})$ | `milcy/aero/aero_model.py` | `polhamus_kv_effective` | L24–L27 |
| Eq. 14 | 実効誘導抗力係数 $k_{\text{eff}}$ | `milcy/aero/aero_model.py` | `induced_k_effective` | L30–L35 |
| Eq. 15 | SSOT 付着流空力モデル $(C_L, C_{L,v}, C_D, C_m)$ | `milcy/aero/aero_model.py` | `evaluate_attached_aero` / `evaluate_attached_aero_scalar` | L38–L87 / L88–L98 |
| Eq. 16 | 静安定余裕正規化と失速迎え角・最大揚力係数 | `milcy/aero/vlm.py` | `VLMSolver.evaluate_mesh_multi_speed` | L1248–L1255 |
| Eq. 17 | CFD 校正順方向予測写像（VLM → 校正済み空力係数） | `milcy/cfd/calibration.py` | `_predict_point` | L102–L147 |
| Eq. 18 | 4 パラメータ MAP 正則化 Huber 最小二乗目的関数 | `milcy/cfd/calibration.py` | `fit_parsimonious_cfd_calibration` (`_huber_equiv`, `_residuals`) | L384–L464 |
| Eq. 19 | Leave-One-Airframe-Out 交差検証 RMSE・Spearman $\rho$ | `milcy/cfd/calibration.py` | `evaluate_calibration_kfold` / `_spearman_rank_corr` | L304–L363 / L150–L180 |
| Eq. 20 | 古典積層理論（4 階コンプライアンス変換）スパン方向弾性率 $E(\phi)$ | `milcy/aero/aeroelastic.py` | `orthotropic_spanwise_modulus` | L18–L68 |
| Eq. 21 | 非伸縮エラスティカ片持ち梁（Cosserat 追従荷重／鉛直死荷重） | `milcy/aero/aeroelastic.py` | `elastica_cantilever_tip` | L74–L216 |
| Eq. 22 | 単位クォータニオン姿勢運動学と回転行列 $R(q)$ | `milcy/aero/flight_6dof.py` | `LightweightFlight6DoF.simulate_batch` (`deriv_batch`) | L494–L513 |
| Eq. 23 | Hoerner 滑らか失速後ブレンドと動的 $C_{D0}(Re)$ スケーリング | `milcy/aero/flight_6dof.py` | `LightweightFlight6DoF.simulate_batch` (`deriv_batch`) | L530–L563 |
| Eq. 24 | 直交 3D 風軸力三つ組と完全 $3\times 3$ Euler 剛体運動方程式 | `milcy/aero/flight_6dof.py` | `LightweightFlight6DoF.simulate_batch` (`deriv_batch`) | L565–L652 |
| Eq. 25 | 4 次 Runge-Kutta 積分・Dryden 乱流フィルタ・接地判定 | `milcy/aero/flight_6dof.py` | `LightweightFlight6DoF.simulate_batch` | L454–L472, L706–L778 |
| Eq. 26 | 抗チート決定論的スコア・3D 行動記述子・MCTS 静的ヒューリスティック | `milcy/interfaces.py` | `EvaluationMetric.deterministic_score` / `AirframeGeometry.compute_behavior_descriptor` / `GeometricStaticScore.total_value` | L59–L125 / L229–L245 / L387–L395 |
| Eq. 27 | 3D 低 AR 平板見かけ質量・付加慣性（オプトイン） | `milcy/aero/flight_6dof.py` | `compute_low_ar_added_mass_inertia` | L200–L206 |
| Eq. 28 | `strict_v2` 手折り物理制約ゲート（スプリングバック・最小クリース/面幅） | `milcy/origami/adapter.py` | `validate_tier0` | L893–L955 |

---

## 2. 詳細数式仕様

### 2.1 計算折り紙・Tier 0 物理制約 (`milcy/origami/compiler.py`)

- **Eq. 1 — 単層紙厚** (`paper_thickness_m`, L54–L62):
  $$t = \frac{\max(\text{gsm},\, 20) \times 10^{-3}}{\rho_{\text{paper}}}, \qquad \rho_{\text{paper}} = 800.0\ \text{kg/m}^3$$
- **Eq. 2 — 機首積層厚** (`folded_nose_thickness_m`, L65–L78):
  $$n_{\text{layers}} = \begin{cases} 2^{n_f} & (n_f \le 4) \\ 20 & (n_f \in \{5, 6\}) \end{cases}, \qquad t_{\text{nose}} = \operatorname{clip}\!\left(s_{\text{spring}}\, t\, n_{\text{layers}},\, 0.8\text{ mm},\, 8.0\text{ mm}\right)$$
  既定スプリングバック係数は $s_{\text{spring}} = 1.8$。
- **Eq. 3 — Gallivan 紙厚曲げ限界長** (`gallivan_min_fold_length_m`, L81–L96):
  $$L_{\min}(t, n) = \frac{\pi t}{6}(2^n + 4)(2^n - 1)$$
  なお `validate_crease_pattern_physics`（L185–L198）では $n_f = 5, 6$ の局所カラー／タック折りに応じた増分補正を適用し、$L_{\text{req}} \le L_{\text{avail}}$ を検証する。
- **Eq. 4 — 川崎の定理・前川の定理** (`check_vertex_kawasaki_maekawa`, L112–L138):
  次数 $2k \ge 4$ の内部平坦折り頂点において、セクタ角 $\theta_i$ と山谷符号 $s_i \in \{+1, -1\}$ が以下を満たすことを要求する（許容誤差 $\varepsilon_K = 1.5^\circ$）：
  $$\max\!\left(\left|\sum_{i:\text{even}} \theta_i - 180^\circ\right|,\ \left|\sum_{i:\text{odd}} \theta_i - 180^\circ\right|\right) \le 1.5^\circ, \qquad \left|\sum_{i=1}^{2k} s_i\right| = 2$$

---

### 2.2 3D メッシュ直接 VLM 空力ソルバー (`milcy/aero/vlm.py`)

- **Eq. 5 — 有限束縛渦 Biot-Savart 誘導速度** (`VLMSolver._bound_vortex_tensor_xp`, L720–L753):
  パネル束縛渦端点 $\mathbf{a}_j, \mathbf{b}_j$、評価点 $\mathbf{p}_i$ に対し $\mathbf{r}_1 = \mathbf{p}_i - \mathbf{a}_j$, $\mathbf{r}_2 = \mathbf{p}_i - \mathbf{b}_j$, $\mathbf{r}_0 = \mathbf{b}_j - \mathbf{a}_j$、コア正則化 $\epsilon = \epsilon_{\text{core}}\cdot \operatorname{median}(\|\mathbf{r}_0\|)$ として：
  $$\mathbf{v}^{\text{bound}}_{ij} = \frac{1}{4\pi}\frac{\mathbf{r}_1 \times \mathbf{r}_2}{\|\mathbf{r}_1 \times \mathbf{r}_2\|^2 + \epsilon^2 \|\mathbf{r}_0\|^2}\left(\frac{\mathbf{r}_0 \cdot \mathbf{r}_1}{\sqrt{\|\mathbf{r}_1\|^2 + \epsilon^2}} - \frac{\mathbf{r}_0 \cdot \mathbf{r}_2}{\sqrt{\|\mathbf{r}_2\|^2 + \epsilon^2}}\right)$$
- **Eq. 6 — 半無限後流渦 Biot-Savart 誘導速度** (`VLMSolver._trailing_wake_tensor_xp`, L662–L708):
  単位後流方向 $\hat{\mathbf{w}} = (-1, 0, 0)$（機体軸固定）に対し：
  $$\mathbf{v}^{\text{wake}}_{ij} = \frac{1}{4\pi}\left(\frac{\hat{\mathbf{w}} \times \mathbf{r}_2}{r_2(r_2 - \hat{\mathbf{w}}\cdot\mathbf{r}_2) + \epsilon^2} - \frac{\hat{\mathbf{w}} \times \mathbf{r}_1}{r_1(r_1 - \hat{\mathbf{w}}\cdot\mathbf{r}_1) + \epsilon^2}\right)$$
  ここで $r_k = \sqrt{\|\mathbf{r}_k\|^2 + \epsilon^2}$。
- **Eq. 7 — AIC 行列と循環方程式** (`VLMSolver._build_aic`, L759–L778; `solve_alpha`, L817–L824):
  $$A_{ij} = \left(\mathbf{v}^{\text{bound}}_{ij} + \mathbf{v}^{\text{wake}}_{ij}\right)\cdot \mathbf{n}_i - \lambda_{\text{reg}}\, \bar{d}\,\delta_{ij}, \qquad \mathbf{A}\boldsymbol{\Gamma} = -(\mathbf{N}\mathbf{V}_\infty)$$
  ここで $\bar{d} = \max(\text{mean}|A_{ii}|, 10^{-12})$、$\mathbf{V}_\infty = (-V\cos\alpha, V\sin\alpha, 0)$。
- **Eq. 8 — Kutta-Joukowski 力・モーメント** (`VLMSolver.solve_alpha`, L834–L849):
  $$\mathbf{F}_i = \rho \Gamma_i \left(\mathbf{V}_\infty + \sum_j \mathbf{v}^{\text{wake}}_{ij}(\mathbf{m}_i)\Gamma_j\right) \times (\mathbf{b}_i - \mathbf{a}_i), \qquad \mathbf{M}_{\text{cg}} = \sum_i (\mathbf{m}_i - \mathbf{x}_{\text{cg}}) \times \mathbf{F}_i$$
- **Eq. 9 — 2 点 Gauss-Legendre Trefftz 面誘導抗力** (`VLMSolver.solve_alpha`, L852–L885; `evaluate_mesh_multi_speed`, L1189–L1205):
  後流直交面（$Y$–$Z$ 面）上の各線分 $[\mathbf{a}_i^\perp, \mathbf{b}_i^\perp]$ に 2 点 Gauss-Legendre 求積点 $\xi \in \{\frac{1}{2} \mp \frac{1}{2\sqrt{3}}\}$ を配置し、
  $$D_i = -\frac{1}{2}\rho \sum_i \Gamma_i \int_{\mathbf{a}_i^\perp}^{\mathbf{b}_i^\perp} \mathbf{v}_T \cdot \mathbf{n}_T\, \mathrm{d}s, \qquad C_{Di} = \frac{D_i}{q_\infty S_{\text{ref}}}$$
- **Eq. 10 — 成分別ゼロ揚力抗力 $C_{D0}(Re)$** (`_cd0_components_for_speed`, L1143–L1150):
  $$C_{D0}(V) = \max\!\left(2\cdot\frac{1.328}{\sqrt{Re}}\,r_{\text{wet}} + C_{D0,\text{form}}\!\left(\max\!\left(\frac{Re_{\text{ref}}}{Re}, 0.25\right)\right)^{\gamma} + C_{D0,\text{layer}}\max(0, N_{\text{layer}}-2) + C_{D0,\text{thick}},\ 0.008\right)$$
- **Eq. 11 — 横・方向静安定およびストリップ動安定微係数** (`_estimate_lateral_derivatives_full`, L157–L266; `evaluate_mesh_multi_speed`, L1259–L1300):
  垂直面投影（ランプ重み $w_v = \operatorname{clip}((|n_z|-0.55)/0.25, 0, 1)$）の各ゾーンに対し Helmbold 勾配 $C_{L\alpha,v} = \frac{2\pi \text{AR}_v}{2 + \sqrt{4 + \text{AR}_v^2}}$ を適用し $C_{Y\beta}, C_{n\beta}, C_{l\beta}, C_{nr}$ を積算する。ピッチ・ロール減衰はパネル法線投影モーメント腕の二乗和により：
  $$C_{mq,\text{strip}} = -2 C_{L\alpha}\frac{\sum_p A_p \left[(x_p - x_{\text{cg}})n_{y,p} - (y_p - y_{\text{cg}})n_{x,p}\right]^2}{S_{\text{ref}} c_{\text{ref}}^2}, \qquad C_{lp,\text{strip}} = -2 C_{L\alpha}\frac{\sum_p A_p \left[(z_p - z_{\text{cg}})n_{y,p} - (y_p - y_{\text{cg}})n_{z,p}\right]^2}{S_{\text{ref}} b_{\text{ref}}^2}$$

---

### 2.3 SSOT 校正済み付着流空力モデル (`milcy/aero/aero_model.py`)

VLM 極曲線構築・6DoF 積分・OpenFOAM 校正の 3 箇所すべてが同一関数を呼び出し、数式ドリフトを防止する。

- **Eq. 12 — 低 AR 揚力傾斜スケーリング** (`low_ar_cl_scale`, L16–L21):
  $$s_{\text{AR}} = (1 - \beta_{\text{blend}}) + \beta_{\text{blend}} \cdot \frac{1}{1 + 0.34 / (1 + (\text{AR}/0.85)^2)}$$
- **Eq. 13 — 実効 Polhamus 渦揚力係数** (`polhamus_kv_effective`, L24–L27):
  $$K_{v,\text{eff}}(\text{AR}) = K_v \max\!\left(0,\, 1 - \frac{\text{AR}}{3.0}\right)$$
- **Eq. 14 — 実効誘導抗力係数** (`induced_k_effective`, L30–L35):
  $$k_{\text{eff}} = \frac{1}{\pi\, e_{\text{cap}}\, e_{\text{vlm}}\, \text{AR}}$$
- **Eq. 15 — 付着流空力係数 $(C_{L,\text{att}}, C_{L,v}, C_{D,\text{att}}, C_{m,\text{att}})$** (`evaluate_attached_aero`, L38–L87):
  $$C_{L,v} = K_{v,\text{eff}} \sin^2\alpha\, |\cos\alpha|\, \operatorname{sgn}(\alpha), \qquad C_{L,\text{att}} = \operatorname{clip}\!\left(C_{L,\text{lin}} + C_{L,v},\, -C_{L,\max},\, C_{L,\max}\right)$$
  $$C_{D,\text{att}} = C_{D0} + k_{\text{eff}} C_{L,\text{lin,eff}}^2 + \left|C_{L,v}\tan\big(\operatorname{clip}(\alpha, -1.2, 1.2)\big)\right|$$
  $$C_{m,\text{att}} = C_{m,\text{lin}} + \left(x_{\text{ac,rel}} + \Delta x_{\text{vortex}}\right) C_{L,v}, \qquad \Delta x_{\text{vortex}} = 0.08$$
- **Eq. 16 — 静安定余裕と失速迎え角** (`VLMSolver.evaluate_mesh_multi_speed`, L1248–L1255):
  $$\text{SM} = -\frac{C_{m\alpha}}{\max(C_{L\alpha}, 0.2)}, \qquad \alpha_{\text{stall}} = \operatorname{clip}\!\left(22.0^\circ - 2.5^\circ\text{AR} + \Delta\alpha_{\text{stall}},\, 10^\circ,\, 24^\circ\right)$$

---

### 2.4 OpenFOAM 4 パラメータ MAP-Huber 校正 (`milcy/cfd/calibration.py`)

- **Eq. 17 — 順方向校正写像** (`_predict_point`, L102–L147):
  Raw VLM 出力 $(C_{L,\text{vlm}}, C_{D,\text{vlm}}, C_{m,\text{vlm}})$ に `low_ar_cl_scale`・`polhamus_kv_effective`・`induced_k_effective`・$C_{D0}$ 粘性項および $\Delta x_{\text{ac}}/c$ シフトを適用し、`evaluate_attached_aero` を通じて $(\hat{C}_L, \hat{C}_D, \hat{C}_m)$ を算出する。
- **Eq. 18 — 4 パラメータ MAP 正則化 Huber 最小二乗目的関数** (`fit_parsimonious_cfd_calibration`, L384–L464):
  活性パラメータ $\boldsymbol{\theta} = (K_v,\, C_{D0,\text{form}},\, e_{\text{cap}},\, \Delta x_{\text{ac}}/c)^\top$ に対し、Huber 損失 $\rho_\delta$（$\delta = 0.05$）とガウス事前分布（$\lambda_{\text{reg}}$）の和を最小化する：
  $$\min_{\mathbf{l} \le \boldsymbol{\theta} \le \mathbf{u}} \sum_{k=1}^{N} \left[ \rho_\delta\!\left(\hat{C}_{L,k} - C_{L,k}^{\text{CFD}}\right) + \rho_\delta\!\left(4(\hat{C}_{D,k} - C_{D,k}^{\text{CFD}})\right) + \rho_\delta\!\left(3(\hat{C}_{m,k} - C_{m,k}^{\text{CFD}})\right) \right] + \lambda_{\text{reg}}^2 \sum_{j} \left(\frac{\theta_j - \mu_j}{\sigma_j}\right)^2$$
- **Eq. 19 — Leave-One-Airframe-Out 交差検証と Spearman 順位相関** (`evaluate_calibration_kfold`, L304–L363; `_spearman_rank_corr`, L150–L180):
  機体 ID ごとに $K$ 分割し、ホールドアウト機体群上で RMSE（$C_L, C_D, C_m$）および $L/D$ の Spearman 順位相関係数 $\rho_S$ を評価する。

---

### 2.5 準静的空力弾性 (`milcy/aero/aeroelastic.py`)

- **Eq. 20 — 古典積層理論によるスパン方向実効ヤング率** (`orthotropic_spanwise_modulus`, L18–L68):
  繊維目角度 $\theta_{\text{grain}}$ に対しスパン方向角 $\phi = \theta_{\text{grain}} + 90^\circ$、面内せん断弾性率 $G_{12} = \frac{\sqrt{E_{\text{MD}} E_{\text{CD}}}}{2(1 + \sqrt{\nu_{12}\nu_{21}})}$ として：
  $$\frac{1}{E(\phi)} = \frac{\cos^4\phi}{E_{\text{MD}}} + \left(\frac{1}{G_{12}} - \frac{2\nu_{12}}{E_{\text{MD}}}\right)\sin^2\phi\cos^2\phi + \frac{\sin^4\phi}{E_{\text{CD}}}$$
- **Eq. 21 — 非伸縮エラスティカ片持ち梁方程式** (`elastica_cantilever_tip`, L74–L216):
  追従法線分布荷重 $w$（`follower_load=True`、Cosserat 後退 IVP）では自由端 $s=L$ の初期条件 $N(L)=Q(L)=\kappa(L)=0$ から：
  $$\frac{\mathrm{d}N}{\mathrm{d}s} = \kappa Q, \qquad \frac{\mathrm{d}Q}{\mathrm{d}s} = -\kappa N - |w|, \qquad \frac{\mathrm{d}\kappa}{\mathrm{d}s} = -\frac{Q}{EI}$$
  鉛直死荷重（`follower_load=False`）では $\frac{\mathrm{d}\theta}{\mathrm{d}s} = \kappa$, $\frac{\mathrm{d}\kappa}{\mathrm{d}s} = -\frac{|w|(L-s)\cos\theta}{EI}$ を $\theta(0)=0$ へシューティング法で解き、$z_{\text{tip}} = \int_0^L \cos\theta\,\mathrm{d}s$, $y_{\text{tip}} = \int_0^L \sin\theta\,\mathrm{d}s$ を求める。

---

### 2.6 決定論的バッチ 6DoF 飛行力学 (`milcy/aero/flight_6dof.py`)

- **Eq. 22 — 単位クォータニオン姿勢運動学** (`deriv_batch`, L494–L513):
  状態ベクトル $\mathbf{y} = [\mathbf{p}, \mathbf{v}, \mathbf{q}, \boldsymbol{\omega}]^\top \in \mathbb{R}^{13}$ に対し、各 RK4 段内で $\mathbf{q} \leftarrow \mathbf{q}/\|\mathbf{q}\|$ と正規化し：
  $$\dot{\mathbf{q}} = \frac{1}{2}\,\mathbf{q} \otimes (0, p, q, r)^\top, \qquad \mathbf{v}_{\text{body}} = \mathbf{R}(\mathbf{q})^\top (\mathbf{v} - \mathbf{w}_{\text{wind}})$$
- **Eq. 23 — Hoerner 滑らか失速後ブレンド** (`deriv_batch`, L530–L563):
  エルミート平滑関数 $w_s = t_s^2(3 - 2t_s)$（$t_s = \operatorname{clip}((|\alpha|-\alpha_{\text{stall}})/(\alpha_{\text{blend}}-\alpha_{\text{stall}}), 0, 1)$）を用いて、付着流 $(C_{L,\text{att}}, C_{D,\text{att}}, C_{m,\text{att}})$ と平板失速後モデル（$C_{L,\text{plate}} \propto 2\sin\alpha\cos\alpha|\cos\alpha|$, $C_{D,\text{plate}} = C_{D0,\text{dyn}} + 2\sin^2\alpha$, $C_{m,\text{plate}} = -0.35\,\text{SM}_{\text{post}}\sin\alpha$）を補間する。
- **Eq. 24 — 直交 3D 風軸力三つ組と完全 $3\times 3$ Euler 剛体方程式** (`deriv_batch`, L565–L652):
  エネルギー受動性 $\mathbf{F}_{\text{body}}\cdot\mathbf{v}_{\text{body}} = -D\|\mathbf{v}_{\text{body}}\| \le 0$ を保証する直交基底 $(\mathbf{e}_D, \mathbf{e}_L, \mathbf{e}_Y)$ で空気力を組み立て、完全慣性テンソル $\mathbf{I}$ に対し：
  $$m\dot{\mathbf{v}} = \mathbf{R}(\mathbf{q})\mathbf{F}_{\text{body}} - m g \hat{\mathbf{e}}_y, \qquad \mathbf{I}\dot{\boldsymbol{\omega}} = \boldsymbol{\tau}_{\text{aero}} - \boldsymbol{\omega} \times (\mathbf{I}\boldsymbol{\omega})$$
- **Eq. 25 — 4 次 Runge-Kutta 積分と Dryden 乱流フィルタ** (`simulate_batch`, L454–L472, L706–L778):
  最大ステップ幅 $\Delta t \le 0.002\ \text{s}$ の 4 次 RK4（適応サブステッピング対応）で時間積分し、Stage 4 では 2 段 AR(1) 構成の離散 Dryden 乱流フィルタ（$c_1 = \sqrt{1.5}$, $c_2 = (1-\sqrt{3})/\sqrt{2}$）により風速およびロール突風を印加する。

---

### 2.7 評価契約・抗チートスコア (`milcy/interfaces.py`)

- **Eq. 26 — 決定論的評価スコアと 3D 行動記述子** (`EvaluationMetric.deterministic_score`, L59–L125; `compute_behavior_descriptor`, L229–L245):
  エネルギー保存チェック（$h_{\max} \le h_0 + \frac{v_0^2}{2g} + 0.5$ および $D / t_{\text{flight}} \le \sqrt{v_0^2 + 2gh_0} + 0.5$）を通過した有効飛行に対し、比エネルギー高さ $h_E = \max(0.25, h_0) + \frac{v_0^2}{2g}$ から実効滑空比 $(L/D)_{\text{eff}} = \min((L/D)_{\max},\, D/h_E,\, 25)$ を定義し：
  $$S_{\text{det}} = t_{\text{flight}} \sqrt{(L/D)_{\text{eff}}} \cdot f_{\text{glide}} \cdot f_{\text{stab}} \cdot f_{\text{speed}} \cdot P_{\text{bounce}} \cdot P_{\text{roll}} \cdot P_{\text{skim}} \cdot P_{\text{timeout}}$$
  3D MAP-Elites 行動記述子は $\mathbf{b} = \left(\frac{m}{S},\ \operatorname{clip}(\text{SM}, 0, 1),\ \frac{b^2}{S}\right)$ で定義される。

---

### 2.8 見かけ質量および `strict_v2` 手折り物理制約（拡張仕様）

- **Eq. 27 — 3D 低 AR 平板見かけ質量・付加慣性** (`compute_low_ar_added_mass_inertia`, `milcy/aero/flight_6dof.py` L200–L206):
  アスペクト比 $\text{AR} = b^2 / S$、3D 低 AR 補正係数 $k_3 = \text{AR} / \sqrt{1 + \text{AR}^2}$ に対し、法線方向見かけ質量およびロール・ピッチ付加慣性モーメントを以下で定義する（既定 `enable_added_mass=False`、オプトイン有効）：
  $$m_{yy,\text{add}} = \frac{\pi}{4}\rho S c\, k_3, \qquad I_{xx,\text{add}} = \frac{\pi}{64}\frac{\rho S b^2 c}{\sqrt{1 + \text{AR}^2}}, \qquad I_{zz,\text{add}} = \frac{\pi}{64}\rho S c^3\, k_3$$
- **Eq. 28 — `strict_v2` 手折り物理制約ゲート** (`validate_tier0`, `milcy/origami/adapter.py` L893–L955):
  純粋 A4 `80 g/m²` 手折り製作可能性を保証するため、`strict_v2=True` 時に以下を強制する：
  $$|\delta_{\text{elevon}}| \in \{0\} \cup [2.0^\circ, \infty), \quad L_{\text{crease}} \ge L_{\min,\text{hand}}, \quad w_{\text{face}} = \frac{2 A_{\text{face}}}{e_{\max}} \ge w_{\min,\text{hand}}, \quad N_{\text{layers}} \le 20$$
  加えて、活性化した 4-valent ウィングレット–エレボン複合ガセットおよび位相的ヒンジ層貫通（`detect_hinge_layer_penetrations`）を棄却する。
