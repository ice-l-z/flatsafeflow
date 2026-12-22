# Novelty Redesign & Falsifiable Research Positioning (`FlatSafeFlow` v2)

> **Date**: 2026-12-21  
> **Status**: Design specification prior to Phase 3–5 controlled ablations. **Zero unproven hypotheses are claimed as established results.**

---

## 1. Disposition of Original Claims

| Original Claim | Audit Verdict | Action | Rationale |
| :--- | :--- | :--- | :--- |
| **Claim 1**: Snap-Whitened FM + Snap-HOCBF unified Riemannian manifold | **Overclaimed & partially overlapped** (`2612.06910`, `2606.20135`) | **Redesigned & Sharpened** | Fixed SPD $W^{1/2}$ is a linear coordinate transform, NOT new Riemannian geometry. Unregularized $W = I + \lambda Q_{\mathrm{snap}}$ has a 3-D cubic nullspace causing **1.2037 m** terminal drift on a **0.02 m** constraint (`lam=1.0`, $\kappa=146{,}673$). Pivot to **nullspace-regularized, horizon-invariant spectral error-propagation alignment** between FM learning and safety projection. |
| **Claim 2**: Continuous-time Dynamic HOCBF certification | **Sound goal, flawed implementation** (P0-1..P0-5, P1) | **Redesigned & Honestly Scoped** | `2612.06910` certifies only discrete waypoints; `2610.03132` certifies only 1 discrete Euler step. True gap: continuous-time receding-window certification **resolving the reachable-tube 2nd-order HOCBF differentiation paradox**, enforcing 3D arena bounds + explicit tracking-error robustness + verified fallback hierarchy (`reuse` -> `certified braking` -> `uncertified emergency`). |
| **Claim 3**: $K=8$ Multi-Homotopy candidate generation | **Empirically unsupported** (`eff_candidates ≈ 1.10–1.13`, 5.2 mm median spread at 0.4 s) | **Demoted to ablation factor** | Single-winner expert supervision causes mode collapse. Retain $K \in \{1, 4, 8\}$ purely as an inference-time ablation unless Phase 3/5 demonstrates genuine multi-side detour diversity and closed-loop gain. |

---

## 2. Core Scientific Questions (Revised)

1. **Q1 (Spectral Error Propagation & Nullspace Drift in Constrained Flatness-Space FM)**:  
   *Under fixed network capacity, finite ODE steps (4-step RK2 = 8 NFE), and matched QP budgets, how does a horizon-invariant, nullspace-regularized flatness metric $W_{\mathrm{DB}}$ control both high-order derivative error (jerk/snap) and low-frequency terminal drift during both generative sampling and terminal safety projection?*  
   - **Why `2612.06910` does not solve this**: `2612.06910` uses data-driven PCA covariance whitening ($\Sigma^{-1}$, condition number **3.17 × 10⁶** on our quadrotor dataset!) and discrete-waypoint projection; it does not isolate or bound the analytic polynomial derivative nullspace ($t^3$ mode in degree-7 snap) or test $2\times 2$ training-vs-projection interaction effects.
   - **Why `2606.20135` does not solve this**: FAFM uses training-side $H^1_\mu$ DCT weighting with no safety projection, no cubic snap nullspace, and no coupling between generation covariance and QP projection distortion.
   - **Why our pilot data motivates Q1**: On all 9,208 val samples (recovered true anchors, $K=1$, `noise=0`, 4-step RK2):
     - `Euclidean` ($\lambda=0$): `0.32s RMSE = 0.01309 m`, `1.60s RMSE = 0.20441 m`, `j0 RMSE = 3.475`, `snap_err = 83.32`
     - `Snap (lam=1.0)`: `0.32s RMSE = 0.01182 m`, `1.60s RMSE = 0.25640 m`, `j0 RMSE = 2.950`, `snap_err = 45.78`
     - `Snap (lam=0.01)`: `0.32s RMSE = 0.01244 m`, `1.60s RMSE = 0.19958 m`, `j0 RMSE = 3.122`, `snap_err = 51.38`
     Notice that moderate $\lambda_s = 0.01$ **already beats Euclidean on every single metric** (`0.32s`, `0.40s`, `1.60s`, `j0`, and `snap_err`), while $\lambda_s = 1.0$ trades away terminal accuracy for slightly lower `j0`/snap error.

2. **Q2 (Continuous-Time Receding-Window Reachable-Tube Certification & the Tube-HOCBF Paradox)**:  
   *How should continuous-time safety certification couple a quadratic dynamic-obstacle acceleration reachable tube over an execution window $[0, T_c]$ with 2nd-order HOCBF constraints without creating infeasible spurious barrier-rate blow-ups?*  
   - **Exact paradox verified in this audit**: Differentiating the conservative quadratic tube radius $R_{\mathrm{tube}}(t) = R_{\mathrm{lin}}(t) + \frac{1}{2}A_{\mathrm{obs}}(t+\tau)^2$ twice inside $\psi_2 = \ddot{h} + (\gamma_1+\gamma_2)\dot{h} + \gamma_1\gamma_2 h$ injects a purely artificial penalty $-2\dot{R}_{\mathrm{tube}}^2 - 2R_{\mathrm{tube}}\ddot{R}_{\mathrm{tube}}$. At $t = 0.4\text{ s}$ during hover with the obstacle **6.7–7.1 m away**, this term equals **$-26.94$** (`T2 seed=6000`) and **$-49.12$** (`T4 seed=7000`), causing even stationary hover to fail `psi2_nodes`!
   - **Minimum principled fix**: Enforce **full continuous quadratic-tube geometric clearance** on $[0, T_c]$ (via De Casteljau left-subdivision) *decoupled from* nominal constant-velocity 2nd-order HOCBF rate constraints (`linear_hocbf_plus_tube_clearance`), while strictly separating geometric certification (`exec_geom_certified`), continuous HOCBF certification (`continuous_hocbf`, `exec_hocbf_certified`), 3D arena bounds, tracking-error robustness, and fallback verification (`certified_reuse` / `certified_braking` / `uncertified_emergency_braking`).

---

## 3. Candidate Minimal Metric: Drift-Bounded Snap Metric ($W_{\mathrm{DB}}$)

### 3.1 Definition (Dimensionally Homogeneous & Horizon-Invariant)
For degree-7 Bernstein free control points $\mathbf{z} = [\mathbf{c}_3^\top,\dots,\mathbf{c}_7^\top]^\top \in \mathbb{R}^{15}$ over horizon $T$:
$$W_{\mathrm{DB}}(\tilde{\lambda}_s, \lambda_T) = I_{15} + \tilde{\lambda}_s\,T^7 Q_{\mathrm{snap}} + \lambda_T\,\Phi_p(T)^\top \Phi_p(T)$$
where:
- $\tilde{\lambda}_s = \lambda_{\mathrm{snap}} / T^7 \ge 0$ is dimensionless (for $T=1.6\text{ s}$, $T^7 = 26.8435\text{ s}^7$; $\lambda_{\mathrm{snap}}=0.01 \Leftrightarrow \tilde{\lambda}_s \approx 3.725\times 10^{-4}$).
- $\Phi_p(T) = [0_{3\times 12},\; I_3]$ extracts the exact terminal displacement $\Delta\mathbf{p}(T) = \Delta\mathbf{c}_7$, so $\Phi_p(T)^\top \Phi_p(T)$ is dimensionless.
- Minimal parameter count: **only 2 dimensionless scalars** $(\tilde{\lambda}_s, \lambda_T)$ (no ad-hoc floor, no jerk term, no position integral unless ablation demands it).

### 3.2 Formal Properties (Proofs)
1. **Proposition A (Elimination of Cubic Nullspace / Strict SPD Without Floor)**:  
   Since $\mathbf{p}(t)$ is a degree-7 polynomial with fixed $(\mathbf{p}_0, \mathbf{v}_0, \mathbf{a}_0)$, any perturbation $\Delta\mathbf{p}(t)$ lies in $\mathrm{span}\{t^3, t^4, t^5, t^6, t^7\}$ per axis. Thus $\Delta\mathbf{p}^{(4)}(t) \equiv \mathbf{0} \iff \Delta\mathbf{p}(t) = \mathbf{d}\,t^3$ for some $\mathbf{d} \in \mathbb{R}^3$.  
   Evaluating at $t = T > 0$ gives $\Phi_p(T)\Delta\mathbf{z} = \Delta\mathbf{p}(T) = \mathbf{d}\,T^3 = \mathbf{0} \iff \mathbf{d} = \mathbf{0}$.  
   Therefore $\mathcal{N}(Q_{\mathrm{snap}}) \cap \mathcal{N}(\Phi_p(T)) = \{\mathbf{0}\}$, so $\tilde{\lambda}_s T^7 Q_{\mathrm{snap}} + \lambda_T \Phi_p(T)^\top \Phi_p(T) \succ 0$ for all $\tilde{\lambda}_s > 0, \lambda_T > 0$ — **strictly full rank 15 without any numerical $10^{-9}$ floor**.

2. **Proposition B (Closed-Form Drift vs. Snap Perturbation Upper Bounds)**:  
   For any projection perturbation $\Delta\mathbf{z} = \mathbf{z}^* - \mathbf{z}_{\mathrm{pred}}$ with metric cost $\delta_W = \|\Delta\mathbf{z}\|_{W_{\mathrm{DB}}}$:
   $$\|\Delta\mathbf{p}(T)\|_2 \le \frac{\delta_W}{\sqrt{1 + \lambda_T}}, \qquad \sqrt{\Delta\mathbf{z}^\top Q_{\mathrm{snap}} \Delta\mathbf{z}} \le \frac{\delta_W}{\sqrt{\tilde{\lambda}_s T^7}}.$$
   *Proof*: Directly from $(1+\lambda_T)\|\Delta\mathbf{c}_7\|_2^2 \le \Delta\mathbf{z}^\top W_{\mathrm{DB}} \Delta\mathbf{z}$ (since the terminal diagonal block of $I + \lambda_T\Phi_p(T)^\top\Phi_p(T)$ is $(1+\lambda_T)I_3$ and $Q_{\mathrm{snap}} \succeq 0$) and $\tilde{\lambda}_s T^7 \Delta\mathbf{z}^\top Q_{\mathrm{snap}} \Delta\mathbf{z} \le \Delta\mathbf{z}^\top W_{\mathrm{DB}} \Delta\mathbf{z}$. $\square$

3. **Proposition C (Linear Equivalence & Spectral Conditioning Control)**:  
   Adding $\lambda_T \Phi_p(T)^\top \Phi_p(T)$ raises the smallest eigenvalues (cubic nullspace modes) from $1$ to $O(1+\lambda_T)$ while leaving the high-frequency snap eigenvalue almost unchanged, **lowering the condition number $\kappa(W)$**:
   - Original `Snap (lam=1.0)`: $\kappa = 146{,}673.3$
   - Original `Snap (lam=0.01)`: $\kappa = 1{,}467.7$
   - `Snap(0.01) + 10*Phi_T^T Phi_T`: $\kappa = 422.8$ (**3.5× lower than lam=0.01, 347× lower than lam=1.0**)
   - `Snap(0.01) + 100*Phi_T^T Phi_T`: $\kappa = 390.5$ (**376× lower than lam=1.0**)
   - PCA / Covariance whitening ($\Sigma^{-1}$): $\kappa = 3{,}166{,}281.5$ (**8,108× worse** than `W_DB`!).

### 3.3 Comparison Against Alternative Metrics (Single-Constraint Counterexample $\Delta p_x(0.4\text{ s}) \ge 0.02\text{ m}$)
All numbers verified directly in Python (`BernsteinManifold(horizon=1.6)`):
- `Euclidean (I)`: `cond=1.0`, `snap=252.216`, `term=0.00004 m`, `maxP=0.0394 m`
- `Snap (lam=1.0)`: `cond=146,673`, `snap=0.119`, **`term=1.2037 m`**, `maxP=1.2037 m`
- `Snap (lam=0.01)`: `cond=1,468`, `snap=28.017`, `term=0.1191 m`, `maxP=0.1792 m`
- `Snap(0.01) + 100*Phi_T^T Phi_T`: **`cond=390.5`**, **`snap=33.666` (7.5× lower than Euclidean)**, **`term=0.0016 m` (752× lower than Snap lam=1.0)**, `maxP=0.1427 m`
- `Snap(0.01) + 50*Q_pos/T`: `cond=268.1`, `snap=42.789`, `term=0.0819 m`, `maxP=0.1084 m`
- `PCA/Cov Whitening (Sigma^-1)`: **`cond=3,166,281`**, `snap=82.480`, `term=0.1752 m`, `maxP=0.1752 m`

---

## 4. Falsifiability Criteria (Phase 3–5 Stop/Go Rules)

$W_{\mathrm{DB}}$ and metric alignment are **NOT accepted as validated contributions** unless controlled experiments show:
1. **No-retrain projection test (Phase 3)**: On fixed existing `seed=0` checkpoints, `W_DB` must prevent low-frequency goal drift / stalling and reduce peak physical jerk or snap perturbation relative to Euclidean AND/OR original Snap ($\lambda=1.0$).
2. **Hard-constraint alternative check**: Compare soft terminal penalty $\lambda_T \Phi_p(T)^\top\Phi_p(T)$ against simply imposing a box/hard constraint $\|\Delta\mathbf{p}(T)\| \le \delta_T$ inside Euclidean or Snap QP. If a hard box achieves strictly better Pareto trade-off, report honestly and prefer the simpler hard constraint.
3. **2×2 Interaction check (Phase 3–5)**: Evaluate training main effect $\frac{1}{2}(C+D-A-B)$, projection main effect $\frac{1}{2}(B+D-A-C)$, and interaction $D-B-C+A$ (accounting for metric polarity: lower is better for jerk/collision/energy). If training-side whitening provides no benefit over projection-only Snap/$W_{\mathrm{DB}}$, downgrade to a projection-side contribution and report the negative training-side result transparently.
