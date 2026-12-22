# Related Work & Novelty Overlap Audit (`FlatSafeFlow` v2)

> **Audit Date**: 2026-12-21  
> **Status**: Primary-source review of methods, equations, and ablations (arXiv HTML/abstracts fetched and verified on 2026-12-21; APISAT 2026 marked metadata-only).  
> **Target Venues**: *IEEE RA-L*, *IEEE T-AES*, *Robotics and Autonomous Systems* (RAS), and MPhil research portfolio.

---

## 1. High-Priority Primary-Source Paper Reviews

### 1.1 Physics-Aware Generative Trajectory Planning at the Limits of Vehicle Handling (`arXiv:2612.06910`, v1, 04 Dec 2026)
- **Authors**: Seokjun Lee, Seung-Hyun Kong (KAIST).
- **Verified Primary Text**: arXiv HTML Sections III-A, III-B, III-D, III-F, IV-C fetched and read.
- **Exact Method & Equations**:
  - **Sec III-B (Initial-State-Constrained Trajectory Representation)**: Generates $\tau = [X, Y, \psi] \in \mathbb{R}^{(n+1)\times 3}$ through affine decoder (Eq. 2):
    $$\tau_q = \mathbf{p}_q + B_q(\boldsymbol{\sigma}_q \odot \mathbf{z}_{\cdot q} + \boldsymbol{\mu}_q), \quad q \in \{X, Y, \psi\}, \quad B_q \in \mathbb{R}^{(n+1)\times K}$$
    where $\mathbf{p}_q$ enforces initial pose & translational velocity (Proposition 1), and columns of $B_q$ are **PCA principal directions of training residuals restricted to the null space of initial-state constraints**.
    Crucially, they derive the **exact error-propagation identity**:
    $$\Delta \mathbf{a}_q = A_q \Delta \mathbf{z}_{\cdot q}, \quad A_q = D_2 B_q \Sigma_q, \quad \mathbb{E}\|\Delta \mathbf{a}_q\|^2 = \operatorname{tr}(A_q C_e A_q^\top).$$
    They explicitly note: *"An invertible change of coordinates alone would leave the physical error unchanged if the error covariance transformed accordingly. Differences arise because the generator is trained, weighted, and sampled in the chosen coordinates."*
  - **Sec III-D (Feasibility-Aware Supervised Learning)**: Variance-weighted CFM loss $W_{kq} \propto \sigma_{kq}^2$ plus 1-step endpoint friction penalty $\mathcal{L}_{\mathrm{SL}} = \mathcal{L}_{\mathrm{CFM}} + \lambda_{\mathrm{dyn}} (\bar{\mathcal{L}}_{\mathrm{CFM}}/\bar{\mathcal{L}}_{\mathrm{dyn}})\mathcal{L}_{\mathrm{dyn}}$ (Eq. 5). Sec III-E adds reinforcement fine-tuning (RFT).
  - **Sec III-F (Inference: Certification, Projection, and Selection)**: Generates $N$ batched candidates; processes least-violating first via **terminal sequential Gauss-Newton QP projection** (Eq. 9):
    $$\min_{\Delta\mathbf{z},\,\mathbf{s}\ge 0} \|\Delta\mathbf{z}\|^2 + w_s\|\mathbf{s}\|^2 \quad \text{s.t. } \mathbf{h}(\mathbf{z}) + J(\mathbf{z})\Delta\mathbf{z} + \mathbf{s} \ge \bar{\mathbf{h}}$$
    in whitened PCA Mahalanobis metric. Uses recovery admissibility bound $\bar{g}_{k,j}$ over $T_{\mathrm{rec}}=1\text{ s}$ (Eq. 8). **Explicit limitation stated in paper**: *"Certification checks discrete waypoints ... and therefore does not exclude between-sample or short-duration force violations."* On failure, executes last certified plan for a bounded commitment interval, then uncertified minimum-violation recovery (reporting % time in uncertified recovery).
  - **Sec IV-C (Ablation Studies)**:
    - *Table III*: Conventional B-spline and DCT both exceed friction limits in 97.0%–99.6% of raw samples; **decorrelated B-spline and PCA** cut friction exceedance to **13.1%–15.0%** (ADE 0.79–0.88 m) and raise certification from 7.6% to 62.9%–63.9%. Demonstrates that **decorrelation/coordinate covariance shaping, not basis family alone**, drives physical admissibility.
    - *Table IV*: Terminal sequential QP projection achieves 95.3%/97.7% certified plans vs 88.3%/79.7% for CBF correction. Single-sample projection matches multi-sample certification closely (95.5%/98.4%) at 19 ms vs 65 ms p50.
- **Overlap Impact**: **CRITICAL**. Directly covers initial-state-constrained whitened trajectory coefficients, error-covariance propagation argument, batched candidates, terminal sequential QP projection, candidate selection, and commitment/recovery reporting.

### 1.2 FlowPilot: Real-Time World-Action Modeling for Agile UAV Navigation (`arXiv:2608.00635`, v2, IEEE RA-L 2026)
- **Authors**: Runqing Wang, Ding Yu, Pengyuan Min, Xinhong Zhang, Wei Xiao, Yu Hu, Jie Chen, Fu Zhang, Gang Wang.
- **Verified Primary Text**: arXiv HTML fetched; abstract & architecture verified.
- **Key Contributions**: Dual-stream Mixture-of-Transformers (MoT) World-Action Model jointly denoising future depth observations and actions via Flow Matching. Uses **degree-7 Bernstein polynomials with first 3 control points hard-bound to $(p_0, v_0, a_0)$ ($C^2$) and 5 free control points**. Action-centric deployment ~10.2 ms on Jetson Orin NX, flight up to 10 m/s. No explicit inference-time dynamic HOCBF certification.
- **Overlap Impact**: **CRITICAL**. Fully covers degree-7 Bernstein + $C^2$ 3-anchor / 5-free + conditional Flow Matching on UAVs. Our local `FlowPilot-Style` baseline lacks depth input, dual-stream MoT, and history conditioning — must be labeled *simplified state-token adaptation*.

### 1.3 SafeFlowMatcher (`arXiv:2509.24243`, ICLR 2026)
- **Authors**: Jeongyong Yang, Seunghwan Jang, SooJean Han (KAIST).
- **Verified Primary Text**: arXiv HTML Sections 3.1–3.2 and **Algorithm 1** fetched and read.
- **Exact Method & Equations**:
  - Two-phase **Prediction–Correction (PC) integrator** addressing "local traps" (Definition 2).
  - Phase 1 (Eq. 9): Free Euler integration $\boldsymbol{\tau}_1^p = \Psi_{0\to 1}^{(T^p)}(\boldsymbol{\tau}_0^p)$.
  - Phase 2 (Eq. 10, **Vanishing Time-Scaled Flow Dynamics, VTFD**):
    $$\frac{d\boldsymbol{\tau}_t^c}{dt} = \alpha(1-t)\,v_t(\boldsymbol{\tau}_t^c;\theta) \triangleq \tilde{v}_t(\boldsymbol{\tau}_t^c;\theta)$$
    **Requires re-evaluating the learned neural vector field $v_\theta$ at every correction step!**
  - Finite-time CBF-QP (Eq. 15, 17):
    $$\nabla b(\boldsymbol{\tau}_t^{c,k})^\top \mathbf{u}_t^k + \epsilon\,\mathrm{sgn}(b - \delta)|b - \delta|^\rho + w_t^k r_t^k \ge 0, \quad 0 < \rho < 1$$
    where $w_t^k$ decreases monotonically and satisfies **$w_t^k = 0$ identically for all $t \in [t_w, 1]$**.
  - Objective (Eq. 17): $\min \|\mathbf{u}_t^k - \tilde{v}_t^k\|^2 + (r_t^k)^2$.
- **Overlap Impact**: **HIGH**. Covers decoupled prediction-correction FM + CBF-QP. Our prior `SafeFlowMatcherPlanner` had **0 neural re-evaluations** in correction and never vanished $w_t$ to zero — fixed in Phase 2 (`workspace/src/flatsafeflow/planners/flow_planners.py`).

### 1.4 Frequency-Aware Flow Matching (`arXiv:2606.20135`, Jun 2026)
- **Verified Primary Text**: arXiv HTML Sections 3.1–3.2 fetched and read.
- **Exact Method**: Transforms discrete action chunks into continuous DCT-II coefficients over physical duration $T_\xi$ (Eq. 5–6). Adds analytic first-order derivative loss $\mathcal{L}_{\mathrm{FAFM}} = \mathcal{L}_{\mathrm{FM}} + \lambda \mathcal{L}_{\mathrm{vel}}$ (Eq. 11). **Theorem 1** proves equivalence to squared weighted $H^1_\mu$ Sobolev norm $\sum_{j=0}^M (1 + \lambda\omega_j^2)\delta_j^2$ (Eq. 12–13).
- **Overlap Impact**: **HIGH** on derivative/Sobolev-weighted FM training losses. Key difference: FAFM operates in training-side $H^1$ DCT space for manipulation without safety projection, nullspace drift analysis, or continuous-time collision certification.

### 1.5 Safe Streaming Flow Planning (`arXiv:2610.03132`, Oct 2026)
- **Authors**: Seunghwan Jang, Jeongyong Yang, Siddharth Ancha, SooJean Han.
- **Verified Primary Text**: arXiv HTML Sections 4.1–4.3 fetched and read.
- **Exact Method**: *SafeStreamingFlow* aligns flow sampling dynamics with single-step execution dynamics, uses a Hierarchical State Predictor (HSP) to avoid kinematic shortcuts, and certifies only the **immediate single executed step** via discrete-time relative-degree-2 HOCBFs (Eq. 17–18, QCQP on 2-step Euler prediction).
- **Overlap Impact**: **HIGH** on restricting safety certification strictly to the executed window rather than full horizon. Key difference: single discrete Euler step (no continuous Bernstein subdivision, no dynamic obstacle acceleration tube, no high-order snap error propagation analysis).

### 1.6 Other Reviewed Primary & Secondary Works
- **UniConFlow (`arXiv:2506.02955`, IEEE T-RO 2026)**: Retraining-free constrained FM unifying equality (Lyapunov) and inequality (barrier) constraints via Prescribed-Time Zeroing Functions (PTZF) and QP guidance.
- **ConFlow (`arXiv:2607.14424`, Jul 2026)**: Differentiable barrier training loss + conditional GP source prior (conceptually overlapping with correlated Gaussian prior $\mathbf{z}_0 \sim \mathcal{N}(0, W^{-1})$) + infeasible negative demos.
- **SAD-Flower (`arXiv:2511.05355`, ICML 2026)**: Virtual-control-augmented FM for safe, admissible, dynamically consistent planning without retraining.
- **ASAP (`arXiv:2611.41794`, Nov 2026)**: Control-augmented MeanFlow with affine CBFs for arbitrary-step (including 1-step) safe planning.
- **Recovery-Aware Energy-Limiting CBFs / Budget-CBLF (`arXiv:2612.00945`, Dec 2026)**: Two-stage QP balancing attitude/rate energy limits and lateral obstacle avoidance under crosswinds, actuator saturation, and delays for quadrotors.
- **Reach-Avoid Control Synthesis for a Quadrotor UAV (`arXiv:2405.20502`, May 2024)**: Geometric SE(3) control + Bézier trajectories + formal safety guarantees accounting for exponential tracking-error bounds.
- **AeroTrajGen (`arXiv:2604.17527`, Apr 2026)**: CBF-guided DiT diffusion sampling for UAV aerobatic trajectories.
- **Depth-Conditioned Barrier-Aware Flow Matching (ETRI, APISAT 2026)**: Multirotor UAV depth-conditioned CBF-supervised FM. **Information Limitation**: full PDF text unavailable in our environment; comparison restricted to conference record / session metadata (`Session 2D04`, `ksp.etri.re.kr/ksp/article/read?id=73865`).
- **RAPTOR (Zhou et al., IEEE T-RO 2021, `10.1109/TRO.2021.3071527`)**: Multi-topological path-guided optimization (PGO), active perception, risk-aware refinement, and active yaw planning.
- **Additional 2026 UAV/FM Works Identified**:
  - *Future-Aware Flow Planning for Safe UAV Target Following* (Sep 2026, arXiv): predicted target future residuals + risk-screened executable-prefix safety repair inside sampling.
  - *Flow-Opt* (Jun 2026, arXiv): centralized multi-robot FM + differentiable optimization safety filter.
- **Classical Foundations**: CHOMP (Ratliff et al., 2009 — covariant gradient descent in inner-product smoothness metrics), Minimum-Snap (Mellinger & Kumar, ICRA 2011), MINCO (Wang et al., T-RO 2022), Bernstein/De Casteljau convex-hull certification, and sampled-data HOCBF (Xiao & Belta, 2019/2021).

---

## 2. Comprehensive 17-Entry Literature Overlap Matrix

Legend: `●` Covered substantially · `◐` Partial / conceptual overlap · `○` Not addressed

| # | Work (Venue / ID) | Deg-7 Bernstein / $C^2$ Anchor | Whitened / Cov-Shaped Coeffs | Derivative / Sobolev FM Loss | Terminal Seq. QP Proj. | Continuous-Time Cert. | Exec-Window Cert. | Nullspace Drift Control | Tracking-Err / Bounds Cert. | Dynamic Accel Tube | Multi-Cand. ($K$) |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | **FlowPilot v2** (RA-L 2026, `2608.00635`) | ● | ○ | ○ | ○ | ○ | ○ | ○ | ○ | ○ | ○ |
| 2 | **SafeFlowMatcher** (ICLR 2026, `2509.24243`) | ○ | ○ | ○ | ◐ (PC CBF) | ○ | ○ | ○ | ○ | ○ | ○ |
| 3 | **UniConFlow** (T-RO 2026, `2506.02955`) | ○ | ○ | ○ | ◐ (PTZF QP) | ○ | ○ | ○ | ○ | ○ | ○ |
| 4 | **ConFlow** (`2607.14424`) | ○ | ◐ (GP prior) | ○ | ○ | ○ | ○ | ○ | ○ | ○ | ○ |
| 5 | **ETRI Depth CBF-FM** (APISAT 2026, *meta only*) | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| 6 | **RAPTOR** (T-RO 2021) | ◐ (B-spline) | ○ | ○ | ○ | ○ | ○ | ○ | ○ | ◐ (risk) | ● (topo PGO) |
| 7 | **Vehicle Handling FM** (`2612.06910`) | ◐ (PCA init) | ● (PCA) | ◐ (var wt) | ● (GN-QP) | ○ (discrete) | ◐ (rec 1s) | ○ | ◐ (road) | ○ | ● ($N$ batch) |
| 8 | **FAFM** (`2606.20135`) | ○ (DCT) | ◐ (DCT diag) | ● ($H^1_\mu$) | ○ | ○ | ○ | ○ | ○ | ○ | ○ |
| 9 | **SafeStreamingFlow** (`2610.03132`) | ○ | ○ | ○ | ◐ (1-step QCQP) | ○ (DT) | ● (1-step) | ○ | ○ | ○ | ○ |
| 10 | **SAD-Flower** (ICML 2026, `2511.05355`) | ○ | ○ | ○ | ◐ (virt ctrl) | ○ | ○ | ○ | ○ | ○ | ○ |
| 11 | **ASAP** (`2611.41794`) | ○ | ○ | ○ | ◐ (affine CBF) | ○ | ○ | ○ | ○ | ○ | ○ |
| 12 | **Budget-CBLF** (`2612.00945`) | ○ | ○ | ○ | ● (2-stage QP) | ○ (inst.) | ○ | ○ | ● (energy) | ○ | ○ |
| 13 | **Quadrotor Reach-Avoid** (`2405.20502`) | ● (Bézier) | ○ | ○ | ○ | ● | ○ | ○ | ● (exp track) | ○ | ○ |
| 14 | **AeroTrajGen** (`2604.17527`) | ○ | ○ | ○ | ◐ (CBF guid.) | ○ | ○ | ○ | ○ | ○ | ○ |
| 15 | **CHOMP / Min-Snap / MINCO** (2009–2022) | ● | ◐ ($H$-inner) | ○ | ◐ (opt) | ◐ (MINCO) | ○ | ○ | ○ | ○ | ○ |
| 16 | **Future-Aware UAV Flow** (Sep 2026) | ○ | ○ | ○ | ◐ (prefix repair) | ○ | ● (prefix) | ○ | ○ | ◐ (pred) | ○ |
| 17 | **Flow-Opt** (Jun 2026) | ○ | ○ | ○ | ● (diff opt) | ○ | ○ | ○ | ○ | ○ | ○ |
| — | **FlatSafeFlow (v2 Target)** | ● (shared) | ● (Snap/DB) | ◐ (metric) | ● (SQP) | ● (De Cast.) | ● ($T_c$) | **● (proposed)** | **● (bounds+err)** | **● (tube+paradox)** | ◐ (ablation) |

---

## 3. Strictly Forbidden Standalone Novelty Claims

The following items **MUST NOT** be presented as standalone original contributions:
1. Degree-7 Bernstein polynomial + Flow Matching (`FlowPilot v2`, `2608.00635`).
2. $C^2$ 3-anchor / 5-free control-point parameterization (`FlowPilot v2`).
3. Combining Flow Matching with CBF / HOCBF (`SafeFlowMatcher`, `UniConFlow`, `SAD-Flower`, `ASAP`, `ETRI APISAT`).
4. Whitened initial-state-constrained coordinates + batched candidates + terminal sequential QP projection (`2612.06910`).
5. Fixed SPD linear metric whitening marketed as "new Riemannian geometry" (it is a constant linear change of coordinates).
6. Derivative-weighted FM smoothness loss alone (`FAFM`, `2606.20135`).
7. $K=8$ multi-candidate sampling marketed as "multi-homotopy search" (mode collapse already observed; `RAPTOR` covers true topological PGO).
8. Simple domain transfer/combination of the above onto quadrotors.
