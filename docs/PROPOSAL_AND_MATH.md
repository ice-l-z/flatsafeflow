# FlatSafeFlow: Continuous-Time Dynamic High-Order CBF Safe Flow Matching on the Differentially-Flat Manifold for Agile 6-DoF Quadrotors

> **Target Venues**: IEEE Transactions on Aerospace and Electronic Systems (T-AES) / IEEE Robotics and Automation Letters (RA-L) / Robotics and Autonomous Systems (RAS) / Aerospace Science and Technology (AST)
> **Workspace**: `/home/ice/vla无人机项目/new_research_flatsafeflow/`
> **Physics Engine**: PyBullet (240 Hz Bullet C++ rigid-body dynamics, `gym-pybullet-drones` compatible, 100% Windows 10/11 `p.GUI` & Ubuntu Linux `p.DIRECT` native)
> **Hardware**: Single NVIDIA RTX 5060 8GB (peak VRAM < 3 GB; CPU-only during development & testing)

---

## 1. Focused Problem Statement & Scientific Gap

Recent generative motion planners based on Conditional Flow Matching (CFM) have demonstrated fast, multimodal trajectory generation for agile robots (*FlowPilot*, IEEE RA-L 2026, `arXiv:2608.00635`), while safety-critical extensions integrate Control Barrier Functions (CBFs) either via post-hoc discrete waypoint projection (*SafeFlowMatcher*, ICLR 2026, `arXiv:2509.24243`) or intermediate-step barrier gradient guidance (*Barrier-Enhanced Flow* / *AeroTrajGen*, `arXiv:2604.17527`).

However, deploying existing safe flow-matching planners onto **underactuated high-speed 6-DoF quadrotors navigating dense dynamic obstacles under wind disturbances** exposes **four coupled fundamental failure modes**:
1. **Kinodynamic Infeasibility & Rotor Saturation**: Unweighted Euclidean projection on discrete waypoints introduces sharp curvature / jerk discontinuities; when tracked by a real 6-DoF geometric SE(3) controller under individual motor thrust limits and first-order motor lag, jerk spikes saturate rotors and cause tracking divergence or collision.
2. **Inter-Sample Obstacle Tunneling**: Enforcing pointwise barrier constraints $h(\mathbf{p}(t_k)) \ge 0$ at coarse discrete knots fails to prevent the continuous trajectory curve between $t_k$ and $t_{k+1}$ from clipping fast-moving obstacles.
3. **Relative-Degree-2 Braking Blindness**: First-order spatial CBFs ($h(\mathbf{p}) \ge 0$) ignore relative closing velocity $\mathbf{v} - \mathbf{v}_{\text{obs}}$; at high relative speeds (up to $12\text{ m/s}$), braking margins are violated before spatial clearance vanishes.
4. **Intermediate Latent Distortion & Single-Mode Deadlocks**: Injecting barrier gradients inside intermediate ODE steps distorts the learned probability path (causing stalling/mode drift), while single-sample post-hoc projection or reactive HOCBF-QP traps the quadrotor in local deadlocks when dynamic obstacles pinch a corridor.

**`FlatSafeFlow`** resolves all four limitations in one unified, mathematically certified framework:
1. **$C^2$-Anchored Differentially-Flat Bernstein Flow Manifold** (Theorem 1);
2. **Continuous-Time Dynamic High-Order CBF (D-HOCBF) with Provable Taylor Inter-Sample Margin** (Theorem 2);
3. **Minimum-Snap Riemannian Metric Projection** acting as a spectral low-pass operator over control points (Theorem 3);
4. **Parallel Multi-Homotopy Batched Flow Sampling & Certified Selection** ($K=8$ modes in a single 4-step GPU forward pass, $< 5\text{ ms}$).

---

## 2. Exact Physical Conventions & 6-DoF Quadrotor Model (PyBullet 240 Hz)

- **World Frame $\mathcal{W}$**: Right-handed **ENU** (`+X` East, `+Y` North, `+Z` Up), $\mathbf{g} = [0, 0, -9.81]^\top\text{ m/s}^2$.
- **Body Frame $\mathcal{B}$**: Right-handed **FLU** (`+x_b` Forward, `+y_b` Left, `+z_b` Up).
- **Quaternion Convention**: Scalar-first $\mathbf{q} = [q_w, q_x, q_y, q_z]^\top \in \mathbb{S}^3$ in our Python API (explicitly converted to/from PyBullet's scalar-last `[qx, qy, qz, qw]` at the PyBullet adapter boundary!), mapping $\mathcal{B} \to \mathcal{W}$.
- **X-Quadrotor Parameters** (agile 1.0 kg research quadrotor in PyBullet URDF):
  - $m = 1.0\text{ kg}$, arm $L = 0.17\text{ m}$, $d = L/\sqrt{2}$, $c_\tau = 0.016\text{ m}$
  - $J = \text{diag}(0.0082, 0.0082, 0.0149)\text{ kg}\cdot\text{m}^2$, motor lag $\tau_m = 0.03\text{ s}$
  - Rotor thrusts: $f_i \in [0.0, 7.5]\text{ N}$ ($T_{\max} = 30.0\text{ N}$, TWR $= 3.06$)
  - Aerodynamic drag: $\mathbf{f}_{\text{drag}} = -k_{d1}\mathbf{v}_{\text{air}} - k_{d2}\|\mathbf{v}_{\text{air}}\|\mathbf{v}_{\text{air}}$, $k_{d1} = 0.12$, $k_{d2} = 0.025$, $\mathbf{v}_{\text{air}} = \mathbf{v} - \mathbf{v}_{\text{wind}}(t)$ (3D Ornstein-Uhlenbeck wind process)
  - Exact FLU X-rotor allocation matrix:
    $$M_{\text{alloc}} = \begin{bmatrix} 1 & 1 & 1 & 1 \\ +d & -d & -d & +d \\ -d & -d & +d & +d \\ -c_\tau & +c_\tau & -c_\tau & +c_\tau \end{bmatrix}$$
- **Geometric SE(3) Controller (Lee et al., 2010)**: Tracks flat references $(\mathbf{p}_d, \mathbf{v}_d, \mathbf{a}_d, \mathbf{j}_d, \psi_d, \dot{\psi}_d)$ at 240 Hz with exact differential-flatness angular rate feedforward $\boldsymbol{\omega}_d$ and exact skew-vee attitude error $\mathbf{e}_R = \frac{1}{2}(R_d^\top R - R^\top R_d)^\vee$.

---

## 3. Core Mathematical Theorems

### Theorem 1 ($C^2$-Anchored Differentially-Flat Bernstein Flow Manifold)
For degree-$N=7$ Bernstein polynomial $\mathbf{p}(\tau) = \sum_{i=0}^7 b_{i,7}(\tau)\mathbf{c}_i$, $\tau = t/T \in [0, 1]$ ($T = 1.6\text{ s}$), anchoring:
$$\mathbf{c}_0 = \mathbf{p}_0, \quad \mathbf{c}_1 = \mathbf{p}_0 + \frac{T}{7}\mathbf{v}_0, \quad \mathbf{c}_2 = \mathbf{p}_0 + \frac{2T}{7}\mathbf{v}_0 + \frac{T^2}{42}\mathbf{a}_0$$
yields exact affine maps in free control points $\mathbf{z} = [\mathbf{c}_3, \dots, \mathbf{c}_7]^\top \in \mathbb{R}^{5 \times 3}$ (flattened $\mathbf{z} \in \mathbb{R}^{15}$):
$$\mathbf{p}(t;\mathbf{z}) = \mathbf{\Phi}_0(t)\mathbf{z} + \tilde{\mathbf{p}}_0(t), \quad \mathbf{v}(t;\mathbf{z}) = \mathbf{\Phi}_1(t)\mathbf{z} + \tilde{\mathbf{v}}_0(t), \quad \mathbf{a}(t;\mathbf{z}) = \mathbf{\Phi}_2(t)\mathbf{z} + \tilde{\mathbf{a}}_0(t)$$
with exact $k$-th basis derivative:
$$\frac{d^k}{d\tau^k} b_{i,n}(\tau) = \frac{n!}{(n-k)!} \sum_{r=0}^{k} (-1)^r \binom{k}{r} b_{i - k + r,\, n-k}(\tau)$$
and strictly convex integrated snap energy $E_{\text{snap}}(\mathbf{z}) = \int_0^T \|\mathbf{p}^{(4)}(t)\|^2\,dt = \mathbf{z}^\top Q_{zz}\mathbf{z} + 2\mathbf{q}_z^\top \mathbf{z} + q_0$ with constant SPD Hessian $Q_{zz} \succ 0$ (exact via 8-point Gauss-Legendre quadrature).

### Theorem 2 (Continuous-Time Inter-Sample Dynamic HOCBF Certificate)
For dynamic obstacle $j$ with predicted motion $\hat{\mathbf{p}}_j(t) = \hat{\mathbf{p}}_{j,0} + \hat{\mathbf{v}}_j t$ and time-inflated radius $R_j(t) = r_j + r_{\text{drone}} + r_{\text{buf}} + \sigma_v t$:
$$h_j(t;\mathbf{z}) = \|\mathbf{p}(t;\mathbf{z}) - \hat{\mathbf{p}}_j(t)\|^2 - R_j(t)^2$$
$$\dot{h}_j = 2\mathbf{d}_j^\top \Delta\mathbf{v}_j - 2 R_j \sigma_v, \quad \ddot{h}_j = 2\|\Delta\mathbf{v}_j\|^2 + 2\mathbf{d}_j^\top \mathbf{a} - 2\sigma_v^2$$
$$\psi_{2,j}(t;\mathbf{z}) = \ddot{h}_j + (\gamma_1 + \gamma_2)\dot{h}_j + \gamma_1\gamma_2 h_j$$
with exact analytic Jacobians w.r.t. $\mathbf{z} \in \mathbb{R}^{15}$:
$$\nabla_{\mathbf{z}} h_j = 2\mathbf{d}_j^\top \mathbf{\Phi}_0, \quad \nabla_{\mathbf{z}} \dot{h}_j = 2\Delta\mathbf{v}_j^\top \mathbf{\Phi}_0 + 2\mathbf{d}_j^\top \mathbf{\Phi}_1$$
$$\nabla_{\mathbf{z}} \ddot{h}_j = 4\Delta\mathbf{v}_j^\top \mathbf{\Phi}_1 + 2\mathbf{a}^\top \mathbf{\Phi}_0 + 2\mathbf{d}_j^\top \mathbf{\Phi}_2$$
On collocation grid $t_k = k\Delta t_{\text{col}}$ ($k=0,\dots,M$, $\Delta t_{\text{col}} = 0.10\text{ s}$), within active distance $D_{\text{act}}$ and bounded kinematics $(\|\mathbf{v}\|\le V_{\max}, \|\mathbf{a}\|\le A_{\max}, \|\mathbf{a}_j\|\le A_{\text{obs}})$:
$$|\ddot{h}_j(t)| \le L_{2,j} := 2(V_{\max} + \|\hat{\mathbf{v}}_j\|)^2 + 2 D_{\text{act}}(A_{\max} + A_{\text{obs}}) + 2\sigma_v^2$$
By Taylor's theorem on every interval $[t_k, t_{k+1}]$, enforcing $h_j(t_k;\mathbf{z}) \ge \epsilon_{h,j} := \frac{1}{8}(\Delta t_{\text{col}})^2 L_{2,j}$ and $\psi_{2,j}(t_k;\mathbf{z}) \ge \epsilon_\psi$ guarantees **$h_j(t;\mathbf{z}) \ge 0$ for ALL continuous $t \in [0, T]$**, formally eliminating inter-sample tunneling!

### Theorem 3 (Minimum-Snap Metric Projection & Multi-Homotopy Selection)
Solving the sequentially convexified QP in the **Snap-Riemannian metric** $W = I_{15} + \lambda_{\text{snap}} Q_{zz} \succ 0$:
$$\mathbf{z}^* = \arg\min_{\mathbf{z}} \; \frac{1}{2}(\mathbf{z} - \mathbf{z}_{\text{pred}})^\top W (\mathbf{z} - \mathbf{z}_{\text{pred}}) \quad \text{s.t.} \quad G\mathbf{z} \ge \mathbf{b}$$
with dual solution $\mathbf{z}^* = \mathbf{z}_{\text{pred}} + W^{-1} G^\top \boldsymbol{\mu}^*$ spreads barrier corrections smoothly across $[0, T]$ via the low-pass operator $W^{-1}$, strictly reducing peak jerk and rotor saturation compared to unweighted Euclidean projection. Sampling $K=8$ diverse homotopy candidates in a single batched 4-step rectified-flow ODE pass, certifying top candidates with `SnapHOCBFProjector`, and choosing the lowest composite cost (goal progress + snap energy + safety clearance) resolves local deadlocks.

---

## 4. Benchmark, Fair Baselines & Statistical Protocol

### 4.1 PyBullet 4-Tier Dynamic Benchmark (`PyBulletQuadEnv`, 240 Hz)
- **`T1_StaticClutter`**: 10–12 static pillars/boxes, start-to-goal 28 m.
- **`T2_DynamicCrossing`**: 5 static + 7 fast moving crossing obstacles ($2.5\text{–}4.5\text{ m/s}$).
- **`T3_OOD_DenseWind`**: OOD $1.6\times$ obstacle density (14–16 mixed static + pinching dynamic) + strong 3D OU wind gusts ($\sigma_w = 2.8\text{ m/s}^2$, unseen during training).
- **`T4_NarrowSlalom`**: Narrow dynamic slalom gates / corridor pinch where unimodal planners deadlock.

### 4.2 6 Fair Compared Methods (Identical PyBullet 240 Hz Engine & Sensor Envelope)
1. **`NMPC`**: Receding-horizon nonlinear trajectory optimization (SLSQP warm-started over smooth spline/control horizon).
2. **`Reactive-HOCBF-QP`**: Classical acceleration-space 2nd-order Dynamic HOCBF-QP safety filter.
3. **`Unconstrained-FM`**: Conditional Rectified Flow Matching on $C^2$-Bernstein manifold without inference-time barrier certification (*FlowPilot*-style).
4. **`SafeFlowMatcher-2026`**: ICLR 2026 discrete Euclidean waypoint Flow Matching + post-hoc 1st-order static spatial CBF projection (unweighted Euclidean metric, $K=1$).
5. **`BarrierGuided-FM-2026`**: 2026 Barrier-Enhanced Flow Matching injecting CBF gradient guidance inside intermediate ODE integration steps.
6. **`FlatSafeFlow` (Ours)**: $C^2$-Bernstein Multi-Homotopy Flow Matching ($K=8$) + Minimum-Snap Continuous-Time Dynamic HOCBF Certification (with explicit inter-sample margin).

### 4.3 Multi-Seed Rigor & Controlled Ablations
- **3 independent training seeds** (`seed = 0, 1, 2`) per learned method $\times$ 40 unseen held-out test episodes per tier (= 160 episodes/seed = 480 episodes/method!) reporting **`mean ± std`** + paired **Wilcoxon signed-rank test ($p$-values)**!
- Full controlled ablations: `w/o Snap Metric`, `w/o Dynamic HOCBF`, `w/o Inter-Sample Margin`, `w/o Multi-Homotopy (K=1)`, `w/o Flat Manifold`, plus `N_ODE in {1, 2, 4, 8, 16}` & `K in {1, 2, 4, 8, 16}` sweeps!
- All timings authentically measured on RTX 5060 GPU (and CPU fallback), plus explicit failure case taxonomy and honest limitations.
