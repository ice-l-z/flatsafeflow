# Mathematical & Continuous-Time Safety Audit (`FlatSafeFlow` v2)

> **Audit Date**: 2026-12-21  
> **Derived Audit Data**: [dataset_anchor_and_gap_audit.json](../results/pilot/dataset_anchor_and_gap_audit.json)  
> **Original Dataset SHA256 (verified read-only, untouched)**:  
> - `train_dataset.npz`: `58edfb5b5b4356932a19632c3a5a624ecc9f5effd56dc4eda70808acc745f96c` (49,064 samples / 240 episodes)  
> - `val_dataset.npz`: `a571cfb5246a60215b7c2a7f446f4ebb1cb31086cc858eb4bf43b43ef06b59c8` (9,208 samples / 45 episodes)

---

## 1. Snap Metric Spectrum, Cubic Nullspace Drift & Alternative Metrics

### 1.1 Exact Hessian & Nullspace Structure ($T = 1.6\text{ s}$)
For degree-7 Bernstein free control points $\mathbf{z} \in \mathbb{R}^{15}$ with fixed $(\mathbf{p}_0, \mathbf{v}_0, \mathbf{a}_0)$:
- $\operatorname{rank}(Q_{zz}^{\mathrm{exact}}) = 12$; **3-D cubic nullspace** $\mathrm{span}\{\mathbf{e}_x t^3, \mathbf{e}_y t^3, \mathbf{e}_z t^3\}$.
- At $\lambda_{\mathrm{snap}} = 1.0$, $W = I_{15} + \lambda_{\mathrm{snap}} Q_{zz}$ has condition number **$\kappa(W) = 146{,}673.3$**.
- Physical units: $[Q_{zz}] = \text{s}^{-7}$, so $Q_{zz}(T) = T^{-7} Q_{zz}(1)$ ($1.6^7 = 26.8435\text{ s}^7$). Dimensionless weight: $\tilde{\lambda}_s = \lambda_{\mathrm{snap}} / T^7$.
- Fixed SPD whitening $\tilde{\mathbf{z}} = W^{1/2}\mathbf{z}$ is a **linear coordinate change**, NOT new Riemannian geometry.

### 1.2 Independent Verification of Low-Frequency Drift Counterexample
Single linear displacement constraint $\Delta p_x(0.4\text{ s}) \ge 0.02\text{ m}$, initial rest, fixed first 3 anchors, $T = 1.6\text{ s}$:

| Metric $W$ | $\kappa(W)$ | Snap Energy $\Delta\mathbf{z}^\top Q_{\mathrm{snap}}\Delta\mathbf{z}$ | Jerk Energy | Peak Jerk | Terminal Drift $\|\Delta\mathbf{p}(T)\|_2$ | Max Pos Shift |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Euclidean (I)` | `1.0` | `252.2160` | `3.0789` | `5.312` | **`0.00004 m`** | `0.0394 m` |
| `Snap (lam=1.0)` | `146,673.3` | `0.1186` | `4.5320` | `1.916` | **`1.2037 m`** | **`1.2037 m`** |
| `Snap (lam=0.01)` | `1,467.7` | `28.0166` | `4.5320` | `2.585` | `0.1191 m` | `0.1792 m` |
| `Snap (lam=0.001)` | `147.7` | `53.2710` | `2.7097` | `3.224` | `0.0259 m` | `0.0983 m` |
| `Snap(0.01) + 10*Phi_T^T Phi_T` | `422.8` | `33.0144` | `6.3296` | `2.626` | `0.0146 m` | `0.1460 m` |
| **`Snap(0.01) + 100*Phi_T^T Phi_T`** | **`390.5`** | **`33.6662`** | `6.5777` | `2.631` | **`0.0016 m`** | `0.1427 m` |
| `Snap(1.0) + 100*Phi_T^T Phi_T` | `2,205.3` | `23.1142` | `4.4544` | `2.419` | `0.2131 m` | `0.2349 m` |
| `Snap(0.01) + 50*Q_pos/T` | `268.1` | `42.7894` | `5.4356` | `2.919` | `0.0819 m` | `0.1084 m` |
| `Snap(0.01) + 0.1*Q_jerk` | `1,699.1` | `26.3018` | `1.3330` | `2.748` | `0.2918 m` | `0.2918 m` |
| `PCA/Cov Whitening (Sigma^-1)` | **`3,166,281.5`** | `82.4795` | `1.3266` | `3.903` | `0.1752 m` | `0.1752 m` |

**Interpretation**: Pure `Snap (lam=1.0)` suppresses snap energy by dumping energy into the cubic $t^3$ nullspace (**1.2037 m** terminal drift). Adding only one dimensionless term $\lambda_T \Phi_p(T)^\top \Phi_p(T)$ (`W_DB`) eliminates the nullspace strictly, cuts terminal drift by **752×** (`1.2037 -> 0.0016 m`), cuts condition number by **376×** (`146,673 -> 390.5`), and keeps snap energy **7.5× lower** than Euclidean (`33.67` vs `252.22`).

---

## 2. Offline Full-Anchor Single-Seed Evaluation (`val_dataset.npz`, 9,208 samples, CPU, $K=1$, `noise=0`, 4-step RK2)

True expert anchors recovered in float64 via $C_{\mathrm{anc}} = B_{\mathrm{anc}}^+ (Y_{\mathrm{wp}} - B_{\mathrm{free}} Z_{\mathrm{exp}})$:
- Train max residual: **`3.807e-7 m`** (median `5.579e-8 m`).
- Val max residual: **`3.484e-7 m`** (median `5.553e-8 m`).
- Expert full physical Snap energy mean: Train **`134.52`** (median `15.20`), Val **`125.53`** (median `12.76`).
- *(Deprecated free-only proxy `z^T Q_zz z`: ~`48,577` — NOT physical snap energy! Renamed to `val_free_control_snap_proxy` in `train_policies.py`.)*

| Model (`seed=0`, isotropic norm, 80 epochs) | Best Ep | `0.32s` RMSE (m) | `0.40s` RMSE (m) | `1.60s` RMSE (m) | `z` RMSE (m) | `j(0)` RMSE | Full Pred Snap | Error Snap |
| :--- | :-: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bernstein_unwhitened` ($\lambda=0$) | 48 | `0.01309` | `0.02320` | `0.20441` | `0.41133` | `3.47524` | `165.5762` | `83.3186` |
| `bernstein_whitened` ($\lambda=1.0$) | 76 | **`0.01182`** | **`0.02119`** | `0.25640` | `0.43593` | **`2.95001`** | `122.3481` | **`45.7807`** |
| `bernstein_whitened_lam001` ($\lambda=0.01$) | 77 | `0.01244` | `0.02225` | **`0.19958`** | **`0.40247`** | `3.12186` | **`121.1196`** | `51.3794` |
| *Expert ground truth* | — | `0` | `0` | `0` | `0` | `0` | `125.5291` | `0` |

**Key empirical insight**: `bernstein_whitened_lam001` ($\lambda=0.01$) outperforms Euclidean on **all five** error metrics simultaneously, while $\lambda=1.0$ achieves slightly better short-horizon & initial-jerk accuracy at the cost of a **+25%** worse terminal RMSE (`0.2564 m` vs `0.2044 m`). This motivates Phase 3–5 controlled evaluation of $\lambda_s$ and $W_{\mathrm{DB}}$.

---

## 3. Dataset Gap Audit (`train seed=2041`)

Exact headless PyBullet replay of `T4_NarrowDynamicSlalom seed=2041` (`PERCEPTION_CONFIG` matching `scripts/collect_dataset.py`):
- **Only 1 time gap > 0.06 s** across all 240 train episodes (`0` in all 45 val episodes).
- Exactly **4 frames skipped** at `t = 2.70, 2.75, 2.80, 2.85 s` (steps 54–57).
- Every skipped frame had **`feasible=True, fallback=True`** (expert recovery plan with clearance `1.107–1.184 m`).
- Excluded strictly by `scripts/collect_dataset.py:84` (`and not plan.info.get("fallback", False)`). Confirmed NOT a simulator crash or collision.

---

## 4. P0/P1 Safety & Mathematical Fixes (Implemented in Phase 2 Staging)

### 4.1 P0-1: Strict Certification Flag Lattice (`math/certificate.py`)
Seven orthogonal properties are strictly separated — geometric pass can **never** masquerade as HOCBF pass:
1. `solver_feasible`: Final linearized QP satisfied within tolerance (`max_violation <= 1e-6`, `max_slack <= 1e-7`).
2. `continuous_envelope`: Speed, acceleration, altitude bounds verified as degree-14/7 Bernstein polynomials.
3. `continuous_clearance`: Continuous obstacle exterior clearance (including quadratic acceleration tube on $[0, T_c]$ and exact solid box/cylinder swept-ball checks).
4. `continuous_hocbf`: `True` **iff** `dynamic=True`, **zero** non-spherical solids, **initial condition** $\psi_1(0) = \dot{h}(0) + \gamma_1 h(0) \ge -10^{-8}$, **AND** full-interval $\psi_2(t) \ge \epsilon_\psi$ verified continuously.
5. `exec_geom_certified` / `full_geom_certified`: `continuous_envelope ∧ continuous_clearance` (plus 3D arena bounds) on $[0, T_c]$ / $[0, T]$.
6. `exec_hocbf_certified` / `full_hocbf_certified`: `exec_geom_certified ∧ continuous_hocbf` on $[0, T_c]$ / $[0, T]$.
7. `exec_horizon_certified` / `full_horizon_certified`: Equals `exec_hocbf_certified` / `full_hocbf_certified` when `require_continuous_hocbf=True` (and `dynamic=True` with zero non-spherical solids); otherwise equals `exec_geom_certified` / `full_geom_certified`, while `continuous_hocbf` and `hocbf_errors` are **always** computed and returned honestly so geometric-only results can never be reported as HOCBF-certified.
8. Actual closed-loop collision-free flight (240 Hz PyBullet contacts & `min_clearance > 0`) is always reported separately.

### 4.2 P0-2: 3D Arena Bounds
`arena_bounds=(arena_min, arena_max)` is enforced across all 3 axes $(x, y, z)$ with `drone_radius + tracking_error_bound` in both QP linearization (`dynamic_hocbf.py`) and continuous Bernstein hull verification (`certificate.py`).

### 4.3 P0-3: Tracking-Error Robustness
Added explicit `tracking_error_bound` parameter to `SnapHOCBFProjector`. All safety guarantees without a proven upper bound on closed-loop tracking error are explicitly scoped as **conditional reference-trajectory safety**.

### 4.4 P0-4: Certified Fallback Hierarchy (`planners/base.py:certified_fallback_plan`)
1. `certified_reuse`: re-verify remaining segment of the last certified Bernstein curve against the latest obstacle set & arena bounds (`feasible=True` only if verified).
2. `certified_braking`: independently verify `make_braking_bernstein` against latest obstacles & arena bounds (`feasible=True` only if verified).
3. `uncertified_emergency_braking`: return stopping curve with **`feasible=False`** (never counted as certified/safe).

### 4.5 P0-5: Exact 3D Isotropic Gaussian Coverage (`env/perception.py`)
For 3D independent isotropic Gaussian error $\mathbf{e} \sim \mathcal{N}(\mathbf{0}, \sigma^2 I_3)$, $\|\mathbf{e}\|_2^2 / \sigma^2 \sim \chi^2_3$:
- At $k = 2.0$: $P(\|\mathbf{e}\|_2 \le 2\sigma) = F_{\chi^2_3}(4) \approx \mathbf{73.85\%}$ (**NOT** 95.4% marginal per-axis!).
- At $k = \sqrt{F_{\chi^2_3}^{-1}(0.95)} \approx \mathbf{2.7955}$ (`CHI2_3D_95_SCALE`): $95.0\%$ single-obstacle, single-time 3D spherical containment.
- Across $M$ obstacles and $K$ independent steps, union-bound failure probability scales up to $1 - (1 - \alpha)^{MK}$ (or bounded by $MK\alpha$). No Gaussian bound can claim absolute deterministic safety.

### 4.6 P1: Root Cause of `psi2_nodes` Hover Failures (T2 `seed=6000` & T4 `seed=7000`)
After 0.05 s hover from start (exact noisy/delayed perception):
- `T2 seed=6000`, `obs[2]` (`dyn=True, A_obs=4.68 m/s²`, distance **6.72 m**):
  - `R(0.4)=1.66 m`, `Rd(0.4)=2.39 m/s`, `h(0.4)=+42.10`, `hd(0.4)=-8.55`, `hdd(0.4)=-26.63`, **`psi2(0.4)=-8.34`**, spurious tube penalty `(-2*Rd² - 2*R*Rdd) = -26.94`.
- `T4 seed=7000`, `obs[2]` (`dyn=True, A_obs=7.06 m/s²`, distance **7.10 m**):
  - `R(0.4)=1.82 m`, `Rd(0.4)=3.42 m/s`, `h(0.4)=+48.93`, `hd(0.4)=-7.12`, `hdd(0.4)=-46.14`, **`psi2(0.4)=-19.81`**, spurious tube penalty `(-2*Rd² - 2*R*Rdd) = -49.12`.

**Resolution (`hocbf_tube_mode`)**: Default `"linear_hocbf_plus_tube_clearance"` enforces the **full quadratic acceleration tube** for geometric continuous clearance on $[0, T_c]$ while applying 2nd-order HOCBF `psi1/psi2` to the nominal constant-velocity barrier on `[0, T_c]` (masked to `in_window[1:]` in QP to match verifier!). `"tube_hocbf"` and `"geometry_only"` remain available as ablation switches.
