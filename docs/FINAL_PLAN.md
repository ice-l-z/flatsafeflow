# FlatSafeFlow — Finalized Research Plan & Technical Specification (Windows-Ready Transfer Package)

> **Target Venues**: IEEE T-AES / IEEE RA-L / Robotics and Autonomous Systems (RAS) / Aerospace Science and Technology (AST)
> **Core Thesis**: *Snap-Whitened Riemannian Flow Matching with Continuous-Time Dynamic High-Order Control Barrier Functions for Agile 6-DoF Quadrotor Navigation*
> **Primary Windows Benchmark**: **MuJoCo** (`bitcrazy_crazyflie_2` official model from `mujoco_menagerie`, pure `pip install mujoco` prebuilt Windows wheel, 60 fps native 3D GUI) + cross-validation with the existing 200 Hz RK4 6-DoF module (`src/flatsafeflow/physics/quadrotor_6dof.py`).

---

## 1. Unified Core Theory: Snap-Whitened Riemannian Flow Matching + Continuous-Time Dynamic HOCBF

To eliminate any reviewer objection of "two-stage metric mismatch / patchwork" between an unconstrained Euclidean generative model and a separate snap-weighted safety filter, **FlatSafeFlow** formulates **training, multi-homotopy sampling, and continuous-time safety certification inside a single unified Snap-Whitened Riemannian coordinate system**.

### 1.1 $C^2$-Anchored Differentially-Flat Bernstein Manifold (Theorem 1)
Over horizon $T = 1.6\text{ s}$ ($\tau = t/T \in [0, 1]$), represent the 3D flat output $\mathbf{p}(\tau) = \sum_{i=0}^{7} b_{i,7}(\tau)\mathbf{c}_i$. Analytically anchor the first three control points to the current physical state $(\mathbf{p}_0, \mathbf{v}_0, \mathbf{a}_0)$:
$$\mathbf{c}_0 = \mathbf{p}_0, \quad \mathbf{c}_1 = \mathbf{p}_0 + \frac{T}{7}\mathbf{v}_0, \quad \mathbf{c}_2 = \mathbf{p}_0 + \frac{2T}{7}\mathbf{v}_0 + \frac{T^2}{42}\mathbf{a}_0$$
leaving free coordinates $\mathbf{z} = [\mathbf{c}_3, \dots, \mathbf{c}_7]^\top \in \mathbb{R}^{15}$ (in ego-yaw frame). Every point $\mathbf{z} \in \mathbb{R}^{15}$ yields:
- Exact $C^2$ continuity at every replanning boundary $t = 0$;
- Exact affine derivative maps $\mathbf{p}(t;\mathbf{z}) = \mathbf{\Phi}_0(t)\mathbf{z} + \tilde{\mathbf{p}}_0(t)$, $\mathbf{v}(t;\mathbf{z}) = \mathbf{\Phi}_1(t)\mathbf{z} + \tilde{\mathbf{v}}_0(t)$, $\mathbf{a}(t;\mathbf{z}) = \mathbf{\Phi}_2(t)\mathbf{z} + \tilde{\mathbf{a}}_0(t)$, $\mathbf{j}(t;\mathbf{z}) = \mathbf{\Phi}_3(t)\mathbf{z} + \tilde{\mathbf{j}}_0(t)$, mapping cleanly via differential flatness to collective thrust $T(t)$, $SO(3)$ attitude $R(t)$, and body rates $\boldsymbol{\omega}(t)$;
- Exact integrated snap energy $E_{\text{snap}}(\mathbf{z}) = \int_0^T \|\mathbf{p}^{(4)}(t)\|^2\,dt = \mathbf{z}^\top Q_{zz} \mathbf{z} + 2\mathbf{q}_z^\top \mathbf{z} + q_0$ with constant symmetric positive-definite Hessian $Q_{zz} \succ 0$ (machine-exact via 8-point Gauss-Legendre quadrature).

### 1.2 Snap-Whitened Riemannian Metric Unification (Theorem 2 — Core Unification)
Define the constant SPD **Minimum-Snap Riemannian metric tensor** on $\mathbb{R}^{15}$:
$$W = I_{15} + \lambda_{\text{snap}} Q_{zz} \succ 0, \qquad W = L_W L_W^\top \;\text{ (exact Cholesky / symmetric square root } W^{1/2}\text{)}$$
Define the **Snap-Whitened Coordinate Transform**:
$$\tilde{\mathbf{z}} := W^{1/2}\mathbf{z}, \qquad \mathbf{z} = W^{-1/2}\tilde{\mathbf{z}}$$
Under this single linear isometry $\mathcal{T}_W: (\mathbb{R}^{15}, \|\cdot\|_W) \xrightarrow{\sim} (\mathbb{R}^{15}, \|\cdot\|_2)$, **all three pipeline stages become geometrically identical**:

1. **Riemannian Optimal-Transport Flow Matching Training (Unified Metric)**:
   - Standard Gaussian base prior $\tilde{\mathbf{z}}_0 \sim \mathcal{N}(\mathbf{0}, I_{15})$ corresponds in control-point space to a **Minimum-Snap Gaussian Process prior** $\mathbf{z}_0 \sim \mathcal{N}(\mathbf{0}, W^{-1})$ — suppressing high-frequency jerk modes *before* a single network layer executes!
   - Linear conditional probability path $\tilde{\mathbf{z}}_s = (1 - s)\tilde{\mathbf{z}}_0 + s\tilde{\mathbf{z}}_1$ ($s \in [0, 1]$) is the **exact constant-speed geodesic** of $(\mathbb{R}^{15}, W)$.
   - The Conditional Flow Matching objective in whitened space:
     $$\mathcal{L}_{\text{SW-FM}}(\theta) = \mathbb{E}_{s, \tilde{\mathbf{z}}_0, (\tilde{\mathbf{z}}_1, c)}\!\left[\big\|\tilde{v}_\theta(\tilde{\mathbf{z}}_s, s \mid c) - (\tilde{\mathbf{z}}_1 - \tilde{\mathbf{z}}_0)\big\|_2^2\right] \equiv \mathbb{E}\!\left[\big\|v_\theta(\mathbf{z}_s, s \mid c) - (\mathbf{z}_1 - \mathbf{z}_0)\big\|_W^2\right]$$
     directly penalizes high-snap velocity errors during learning!
2. **Parallel Multi-Homotopy Geodesic Sampling**:
   - Sampling $K$ orthogonal/low-discrepancy seeds $\{\tilde{\mathbf{z}}_0^{(k)}\}_{k=1}^K$ in ONE batched $N_{\text{ODE}}$-step midpoint ODE pass generates $K$ smooth, kinodynamically well-conditioned topological candidates (left/right/over/under maneuvers) with zero high-frequency noise amplification.
3. **Metric-Consistent Dynamic HOCBF Certification**:
   - In whitened coordinates, the Minimum-Snap Riemannian projection onto the sequentially linearized Continuous-Time Dynamic HOCBF + kinodynamic envelope constraints $G\mathbf{z} \ge \mathbf{b}$ becomes an **exact unweighted isotropic projection**:
     $$\tilde{\mathbf{z}}^* = \arg\min_{\tilde{\mathbf{z}}} \; \frac{1}{2}\|\tilde{\mathbf{z}} - \tilde{\mathbf{z}}_{\text{pred}}\|_2^2 \quad \text{s.t.} \quad \underbrace{(G W^{-1/2})}_{\tilde{G}}\,\tilde{\mathbf{z}} \ge \mathbf{b}$$
     with dual solution $\tilde{\mathbf{z}}^* = \tilde{\mathbf{z}}_{\text{pred}} + \tilde{G}^\top \boldsymbol{\mu}^*$ and $\mathbf{z}^* = W^{-1/2}\tilde{\mathbf{z}}^* = \mathbf{z}_{\text{pred}} + W^{-1} G^\top \boldsymbol{\mu}^*$.
   - The pre-whitened operator $W^{-1/2}$ acts as a provable spectral low-pass filter on barrier gradients, distributing obstacle-avoidance perturbations smoothly over $[0, T]$ to strictly suppress peak jerk and rotor saturation.

### 1.3 Continuous-Time Dynamic HOCBF & Inter-Sample Safety Theorem (Theorem 3)
For each locally perceived obstacle $j$ with estimated state $(\hat{\mathbf{p}}_{j,0}, \hat{\mathbf{v}}_j)$ and latency- & noise-inflated safety radius $R_j(t)$ (Section 3):
$$h_j(t;\mathbf{z}) = \|\mathbf{p}(t;\mathbf{z}) - \hat{\mathbf{p}}_j(t)\|^2 - R_j(t)^2$$
$$\psi_{1,j} = \dot{h}_j + \gamma_1 h_j, \qquad \psi_{2,j} = \ddot{h}_j + (\gamma_1 + \gamma_2)\dot{h}_j + \gamma_1\gamma_2 h_j$$
On collocation grid $t_k = k\Delta t_{\text{col}}$ ($k = 0, \dots, M$), given bounded quadrotor kinematics $(\|\mathbf{v}\|\le V_{\max}, \|\mathbf{a}\|\le A_{\max})$ and obstacle acceleration $\|\mathbf{a}_j\| \le A_{\text{obs}}$ inside active range $D_{\text{act}}$:
$$|\ddot{h}_j(t)| \le L_{2,j} := 2(V_{\max} + \|\hat{\mathbf{v}}_j\|)^2 + 2 D_{\text{act}}(A_{\max} + A_{\text{obs}}) + 2\dot{R}_j^2 + 2 R_j \ddot{R}_j$$
By Taylor's quadratic remainder theorem on $[t_k, t_{k+1}]$, enforcing $h_j(t_k;\mathbf{z}) \ge \epsilon_{h,j} := \frac{1}{8}(\Delta t_{\text{col}})^2 L_{2,j}$ and $\psi_{2,j}(t_k;\mathbf{z}) \ge \epsilon_\psi$ guarantees **$h_j(t;\mathbf{z}) \ge 0$ for ALL continuous $t \in [0, T]$**, formally eliminating inter-sample obstacle tunneling!

---

## 2. Physics Benchmark Architecture (Windows-First MuJoCo + 200 Hz RK4 Cross-Validation)

### 2.1 Primary Community Benchmark: MuJoCo (`bitcrazy_crazyflie_2`)
- **Simulator**: Official **MuJoCo** (`pip install mujoco` — precompiled Windows 10/11 wheels, zero C++ compilation issues, deterministic C physics engine, **native 60 fps 3D interactive GUI** via `mujoco.viewer.launch_passive`).
- **Vehicle Model**: Official **`bitcrazy_crazyflie_2`** (`mujoco_menagerie/bitcrazy_crazyflie_2`, scaled/parameterized for both micro-agile Crazyflie 2.1 specs and agile 1.0 kg X-quadrotor config) with genuine 4-motor thrust/torque actuators, first-order motor lag $\tau_m$, individual rotor saturation, quadratic aerodynamic drag, 3D Ornstein-Uhlenbeck wind gusts, and MuJoCo continuous C contact detection (`data.ncon` + exact signed clearance across all physics substeps at $\ge 200\text{–}500\text{ Hz}$).
- **Cross-Validation with Existing 200 Hz RK4 6-DoF Module**:
  - Retain `src/flatsafeflow/physics/quadrotor_6dof.py` (200 Hz RK4 analytical 6-DoF rigid-body model) and `src/flatsafeflow/physics/se3_controller.py` (Lee et al. SE(3) geometric controller).
  - Run a formal **Physics Cross-Validation Suite** comparing MuJoCo step responses vs analytical 200 Hz RK4 trajectories (hover under wind, step thrust, roll/pitch torque, 3D Lissajous tracking) to confirm model fidelity and provide a fast headless analytical verifier alongside MuJoCo!

### 2.2 Multi-Tier Dynamic Obstacle & Wind Test Suite
1. **`T1_StaticClutter`**: Dense static cylindrical/box pillar forest.
2. **`T2_DynamicCrossing`**: Fast crossing spherical/cylindrical obstacles ($2.5\text{–}4.5\text{ m/s}$, relative closing speeds up to $12\text{ m/s}$).
3. **`T3_OOD_DenseWind`**: $1.6\times$ unseen obstacle density + pinching dynamic obstacles + unseen 3D OU turbulent wind gusts ($\sigma_w = 2.0\text{–}3.5\text{ m/s}$).
4. **`T4_NarrowSlalom`**: Narrow dynamic slalom corridors/gates designed to expose unimodal local minima & reactive deadlocks.

---

## 3. Realistic Local Noisy & Delayed Perception Protocol

All planners operate under the **exact same realistic onboard local perception envelope** (zero global oracle obstacles at test time):
- **Finite Sensing Range**: $R_{\text{sense}} \in [8.0, 10.0]\text{ m}$ (default $9.0\text{ m}$).
- **End-to-End Perception Latency**: $\tau_{\text{lat}} \in [20, 50]\text{ ms}$ (implemented as a causal ring buffer delaying obstacle state measurements by $\tau_{\text{lat}}$).
- **Measurement Noise**: Additive Gaussian position noise $\boldsymbol{\eta}_p \sim \mathcal{N}(0, \sigma_p^2 I)$ ($\sigma_p = 0.04\text{ m}$) and velocity estimation noise $\boldsymbol{\eta}_v \sim \mathcal{N}(0, \sigma_v^2 I)$ ($\sigma_v = 0.15\text{–}0.25\text{ m/s}$).
- **Formal Uncertainty-Inflated Dynamic Safety Radius** (used inside our Continuous-Time D-HOCBF):
  $$R_j(t) = r_j + r_{\text{drone}} + r_{\text{buf}} + 2\sigma_p + \big(2\sigma_v\big)(t + \tau_{\text{lat}}) + \frac{1}{2} A_{\text{obs}} (t + \tau_{\text{lat}})^2$$
  where the latency-compensated predicted center uses the delayed state $\hat{\mathbf{p}}_j(t) = \tilde{\mathbf{p}}_j(t_0 - \tau_{\text{lat}}) + \tilde{\mathbf{v}}_j(t_0 - \tau_{\text{lat}})(t + \tau_{\text{lat}})$.

---

## 4. Complete 6 Fair Baselines + Ours

Every baseline is evaluated in the **identical MuJoCo physics loop**, identical SE(3) inner-loop controller, identical local noisy/delayed perception buffer, and matched training data / network capacity for learned methods:

| # | Method | Category & Purpose |
| :--- | :--- | :--- |
| 1 | **`Motion-Primitives + Snap-HOCBF`** | Non-learning handcrafted multi-primitive trajectory library certified by the **exact same** Snap-HOCBF projector — **critical fairness baseline isolating the true gain of learned multimodal Snap-Whitened Flow Matching**! |
| 2 | **`CasADi / SQP NMPC`** | Classical receding-horizon nonlinear MPC (CasADi IPOPT/SQP or SciPy SLSQP warm-started) over smooth horizon with dynamic obstacle & thrust constraints. |
| 3 | **`Reactive Dynamic-HOCBF-QP`** | Classical acceleration-space 2nd-order Dynamic HOCBF-QP safety filter over nominal PD/goal controller. |
| 4 | **`FlowPilot-Style`** *(RA-L 2026)* | Unconstrained Conditional Flow Matching on the $C^2$-Bernstein manifold without inference-time safety barriers. |
| 5 | **`SafeFlowMatcher`** *(ICLR 2026)* | Discrete Euclidean waypoint Flow Matching + post-hoc 1st-order static spatial CBF under unweighted Euclidean metric ($K=1$). |
| 6 | **`Barrier-Guided Flow`** *(2026)* | Intermediate-ODE-step CBF gradient guidance injected during flow integration ($s \in [0, 1]$). |
| 7 | **`FlatSafeFlow` (Ours)** | Unified **Snap-Whitened Riemannian Flow Matching** ($\tilde{\mathbf{z}} = W^{1/2}\mathbf{z}$) + Multi-Homotopy Parallel Sampling ($K=8$) + Continuous-Time Dynamic HOCBF Certification (with inter-sample margin & latency-aware $R_j(t)$). |

---

## 5. Rigorous Evaluation, Stress Curves, Theory Bounds & Statistical Protocol

1. **Multi-Seed Statistical Rigor**:
   - **$\ge 5$ independent random seeds** (`seed = 0, 1, 2, 3, 4`) for every learned model and evaluation split.
   - Report **`mean ± std`** across seeds for ALL main-table and ablation metrics: Success Rate (SR), SPL, Continuous Collision Rate (CR), Minimum Continuous Clearance ($d_{\min}$), Peak Jerk, Rotor Saturation Ratio (%), Mean SE(3) Tracking Error, Mean Speed, and Deadlock/Timeout Rate.
   - Compute formal paired significance tests (**Wilcoxon signed-rank test & paired $t$-test `p-value`**) comparing `FlatSafeFlow` against every baseline.
2. **Controlled Ablations**:
   - `w/o Snap-Whitening` (unwhitened Euclidean FM + Euclidean projection vs unwhitened FM + post-hoc Snap projection — directly proving the unified whitened formulation beats two-stage metric mismatch!);
   - `w/o Dynamic HOCBF` (1st-order static spatial CBF only);
   - `w/o Inter-Sample Margin` ($\epsilon_{h,j} = 0$);
   - `w/o Multi-Homotopy` ($K \in \{1, 2, 4, 8, 16\}$);
   - `w/o Flat Manifold` (discrete waypoints);
   - `ODE Step Sweep` ($N_{\text{ODE}} \in \{1, 2, 4, 8, 16\}$).
3. **Stress-Test Degradation Curves**:
   - Systematic sweeps showing graceful degradation vs baseline collapse across:
     - Dynamic obstacle speed ($1.5 \to 6.5\text{ m/s}$);
     - Obstacle clutter density ($0.6\times \to 2.2\times$);
     - Perception latency ($0 \to 80\text{ ms}$) and sensing range ($12 \to 6\text{ m}$);
     - 3D wind gust intensity ($\sigma_w: 0 \to 4.5\text{ m/s}$).
4. **Inter-Sample Safety Theorem Tightness & Failure Boundary Analysis**:
   - Empirical measurement of actual max inter-sample dip $\max_{t \in [t_k, t_{k+1}]} (h_j(t_k) - h_j(t))$ vs theoretical Taylor bound $\epsilon_{h,j} = \frac{1}{8}(\Delta t_{\text{col}})^2 L_{2,j}$ across $\Delta t_{\text{col}} \in \{0.05, 0.10, 0.15, 0.20\}\text{ s}$, quantifying conservatism vs zero-tunneling guarantee;
   - Explicit characterization & taxonomy of failure boundaries (infeasible corridor pinch beyond thrust envelope, extreme perception latency $> 60\text{ ms}$, unmodeled obstacle acceleration spikes exceeding $A_{\text{obs}}$).
5. **Authentic Wall-Clock Latency Profiling (GPU + CPU)**:
   - Measure and report `p50 / mean / p95 / p99` end-to-end replanning time (`ms/step` and effective `Hz`) separately on **NVIDIA RTX 5060 8GB GPU** AND **pure CPU** (including ODE forward pass + whitened D-HOCBF certification + selection breakdown).

---

## 6. Windows 10/11 Quickstart (After Unzipping `flatsafeflow_for_win.zip`)

```powershell
# 1. Unzip flatsafeflow_for_win.zip and enter directory
cd new_research_flatsafeflow

# 2. Create clean Windows Python 3.10+ venv
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install core dependencies (MuJoCo prebuilt wheel + PyTorch CUDA + CasADi + plotting)
pip install --upgrade pip
pip install mujoco numpy scipy matplotlib pytest casadi tqdm einops
# Install PyTorch matching your Windows CUDA version (e.g. cu128 for RTX 5060):
pip install torch --index-url https://download.pytorch.org/whl/cu128

# 4. Run existing physics & math unit tests
$env:PYTHONPATH = "src"
pytest -v tests/test_physics_and_math.py
```

### Current Module Inventory & Next Windows Milestones
- **Already implemented in `src/flatsafeflow/`** (see test audit report before continuing):
  - `physics/quadrotor_6dof.py` (200 Hz RK4 ENU/FLU 6-DoF rigid-body model + OU wind field)
  - `physics/se3_controller.py` (Lee et al. geometric SE(3) controller)
  - `math/bernstein.py` ($C^2$-anchored degree-7 Bernstein manifold + exact Snap Hessian $Q_{zz}$)
  - `math/dynamic_hocbf.py` (Continuous-Time Dynamic HOCBF, Snap-metric projector, Euclidean waypoint CBF, reactive HOCBF-QP)
  - `tests/test_physics_and_math.py`
- **Next steps on Windows**:
  1. Refactor `bernstein.py` + `dynamic_hocbf.py` to expose the unified **Snap-Whitening transform** $\tilde{\mathbf{z}} = W^{1/2}\mathbf{z}$ and latency-inflated $R_j(t)$;
  2. Build `env/mujoco_quad_env.py` around official `bitcrazy_crazyflie_2` + local noisy/delayed perception buffer + 200 Hz RK4 cross-validation test;
  3. Implement all 6 baselines (`Motion-Primitives+Snap-HOCBF`, `CasADi/SQP NMPC`, `Reactive-HOCBF-QP`, `FlowPilot-Style`, `SafeFlowMatcher`, `Barrier-Guided Flow`) + `FlatSafeFlow`;
  4. Generate dataset, run $\ge 5$-seed training & stress/ablation/timing benchmarks, render MuJoCo 3D videos & paper figures, and draft the journal manuscript.
