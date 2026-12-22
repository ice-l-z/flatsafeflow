# Experiment Protocol & Fair Comparison Design (`FlatSafeFlow`)

> **Date**: 2026-12-21  
> **Phase**: Part 3A.5 (Design & Switches) + Part 3B Pilot (`seed=0` only)  
> **Sealed Data**: `T3_OOD_DenseWind` and test seeds `[10000, 20000)` are **strictly sealed** and MUST NOT be used for training, tuning, or model selection.

---

## 1. Core 2×2 Factorial Design (A / B / C / D)

To separate the effect of the **training metric** from the **projection metric** (and remove the normalization confound discovered in `flow_policy.py`), we define four matched configurations:

| ID | Training Metric (Flow Space) | Projection Metric (QP) | `use_snap_whitening` | `norm_mode` | `use_snap_metric` |
| :---: | :--- | :--- | :---: | :---: | :---: |
| **A** | Euclidean ($I_{15}$) | Euclidean ($I_{15}$) | `False` | `isotropic` | `False` |
| **B** | Euclidean ($I_{15}$) | Snap ($W = I + \lambda Q_{zz}$) | `False` | `isotropic` | `True` |
| **C** | Snap ($W = I + \lambda Q_{zz}$) | Euclidean ($I_{15}$) | `True` | `isotropic` | `False` |
| **D** | Snap ($W = I + \lambda Q_{zz}$) | Snap ($W = I + \lambda Q_{zz}$) | `True` | `isotropic` | `True` |

### Controlled Variables (Strictly Identical Across A/B/C/D)
- **Architecture & Capacity**: `ConditionalFlowPolicy` (`1,394,127` parameters; `ObstacleSetTransformer(d_model=192, nhead=4, num_layers=2)` + `RectifiedFlowHead(hidden_dim=256, num_blocks=4)`).
- **Dataset**: `data/train_dataset.npz` (49,064 samples, 240 episodes, seeds in `[0, 5000)`), `data/val_dataset.npz` (9,208 samples, 45 episodes, seeds in `[5000, 9000)`).
- **Normalization Confound Fix**:
  - Previously, `use_snap_whitening=True` used a global scalar RMS `std` (`isotropic`), whereas `use_snap_whitening=False` used per-dimension `std` (`per_dim`).
  - Under the **primary protocol**, ALL four groups (and the `waypoints` group) use **`norm_mode="isotropic"`** so Theorem 2's conformal isometry holds cleanly and whitening vs non-whitening is isolated from axis-wise rescaling.
  - The legacy `per_dim` normalization is preserved via `norm_mode="per_dim"` as an auxiliary diagnostic ablation (not mixed into A/B/C/D).
- **Training Schedule**: Same epochs (80), batch size (256), optimizer (`AdamW(lr=3e-4, weight_decay=1e-4)`), scheduler (`CosineAnnealingLR(eta_min=1e-5)`), gradient clip (1.0), initialization seed, `time_sampling="logit_normal"`, `endpoint_weight=0.02`.
- **Shared Checkpoints**: Each random seed trains **only two** Bernstein models (`bernstein_unwhitened` and `bernstein_whitened`) plus one `waypoints` model; A/B share `bernstein_unwhitened`, C/D share `bernstein_whitened`.
- **Inference & Certification Budget**: `K = 8` generated candidates, `num_ode_steps = 4` (**8 NFE** for 2nd-order midpoint RK2), `n_certify = 4` top-ranked candidates certified, `max_outer = 8`, `cert_horizon = 0.40 s`, `use_accel_tube_in_qp = True`, `noise_scale = 1.0`, `structured_noise = True`.
- **Perception & Physics**: `PyBulletQuadEnv` (240 Hz Bullet dynamics, 20 Hz replanning, SE(3) controller, `sense_range=9.0 m`, `latency_ms=30.0 ms`, `sigma_p=0.04 m`, `sigma_v=0.18 m/s`, `add_noise=True`).

### Factorial Effect Decomposition
For any closed-loop metric $Y$ (e.g., peak physical jerk, peak reference jerk, snap energy, rotor saturation, `proj_delta_l2`, SPL, success rate):
- **Training Metric Main Effect**: $\Delta_{\text{train}} = \frac{1}{2}[(C - A) + (D - B)]$
- **Projection Metric Main Effect**: $\Delta_{\text{proj}} = \frac{1}{2}[(B - A) + (D - C)]$
- **Interaction Effect**: $\Delta_{\text{int}} = (D - C) - (B - A)$

If $\Delta_{\text{int}}$ is zero or negative (i.e., **D** shows no additional benefit over **B** or **C**), report it honestly and re-evaluate the metric-alignment claim.

---

## 2. Planned Auxiliary Controls & Ablations

Switches implemented in Part 3A.5 (full multi-seed sweeps deferred until after pilot review):

| Control / Ablation | Configuration | Purpose |
| :--- | :--- | :--- |
| `Motion-Primitives + Snap-HOCBF (matched)` | `max_outer=8, n_certify=4, cert_horizon=0.40` | Non-learning control at **matched** QP budget |
| `Motion-Primitives + Snap-HOCBF (native)` | `max_outer=30, n_certify=4, cert_horizon=0.40` | Non-learning control at **native** QP budget |
| `FlowPilot-Style` (raw unprojected) | `use_projection=False` (or `FlowPilotPlanner`) | Raw learned flow without safety projection |
| `SafeFlowMatcher-PC` | `waypoints` model + `mode="pc_cbf_qp"` | Faithful Prediction–Correction + vanishing time-scaled CBF-QP adaptation |
| `w/o Dynamic Velocity Sensing / HOCBF` | `use_dynamic_hocbf=False` | Isolates 2nd-order D-HOCBF vs 1st-order spatial CBF |
| `w/o Inter-Sample Margin` | `use_inter_sample_margin=False` (verifier still ON) | Isolates Taylor inter-sample margin effect |
| `Candidate Count Sweep` | `K in {1, 2, 4, 8, 16}` | Tests best-of-$K$ scaling vs diversity |
| `Lambda Sensitivity` | `lambda_snap in {1e-3, 1e-2, 1e-1, 1.0}` | Diagnoses conditioning ($\kappa(W)$) vs smoothing trade-off |
| `Waypoints vs C2 Bernstein` | `use_flat_manifold=False` vs `True` | Compares discrete waypoints vs flat Bernstein manifold |
| `Per-dim Normalization` | `norm_mode="per_dim"` vs `"isotropic"` | Quantifies standardization effect separately from $W$ |

---

## 3. Honest Baseline Naming & Observation Fairness

1. **`FlowPilot-Style`**: Unconstrained conditional FM on degree-7 Bernstein free control points using state/obstacle tokens (NOT raw depth images or dual-stream MoT world-action modeling). Never claim full reproduction of `arXiv:2608.00635`.
2. **`SafeFlowMatcher-PC`**: Two-phase Prediction–Correction integrator on waypoint trajectories: unconstrained FM prediction followed by `pc_steps=6` vanishing time-scaled vector-field correction steps with a CBF-QP + vanishing slack variable $r_t$ against dynamic obstacle predictions. Clearly described as an adaptation to the 5-waypoint quadrotor replanning setting (original `SafeFlowMatcher` uses full trajectory rollout in maze/locomotion/manipulation tasks). `EuclideanWaypointCBF` is retained as `mode="legacy_static"` for backward compatibility.
3. **`Barrier-Guided Flow (FM adaptation)`**: Intermediate-ODE Tweedie/rectified clean-endpoint analytical barrier ascent guidance injected into midpoint RK2 integration. Not claimed as a reproduction of diffusion-based `AeroTrajGen` (`arXiv:2604.17527`).
4. **`NMPC (CasADi/IPOPT)` / `NMPC (SciPy/L-BFGS-B)`**: Display names accurately reflect the actual backend solver (`IPOPT` or `L-BFGS-B`). **Never** label either backend as `SQP`.
5. **Observation Parity**: Zero access to `global_obstacles`, `astar_path`, future ground-truth obstacle trajectories, or unmodeled state for any evaluated planner (verified by AST test `test_planner_sources_do_not_reference_global_ground_truth`).

---

## 4. Multi-Modal Diversity & Mode-Collapse Evaluation

Because the current offline expert keeps primarily one winning trajectory per observation, $K=8$ samples do **not** automatically correspond to 8 distinct homotopy classes. We evaluate:
- **Pairwise L2 Trajectory Separation** (raw and post-projection mean pairwise RMS distance across the $K$ candidates).
- **Effective Candidate Count** (greedy clustering count at threshold $\delta = 0.35\text{ m}$ RMS).
- **Distinct Passing-Side Signatures** (coarse detour-class proxy from terminal/mid-horizon ego lateral sign `left/center/right` × vertical sign `climb/level/descend`; explicitly termed *detour classes*, **not** formal topological homotopy invariants).
- **Candidate Valid Ratio** (`n_feasible / n_certified_attempted`).
- **Pre- vs Post-Projection Diversity** (checking whether projection collapses distinct candidates onto one branch).

Terminology rule: use **"multi-modal"** or **"diverse trajectory sampling"** unless strict topological homotopy evidence is explicitly computed.

---

## 5. Part 3B Single-Seed Pilot Execution Plan (`seed=0` ONLY)

- **Training** (`scripts/train_policies.py`):
  - CUDA smoke test + checkpoint save/reload round-trip check.
  - `seed=0` training (`epochs=80, batch_size=256, norm_mode="isotropic"`, RTX 5060 `< 6 GB` VRAM):
    - `bernstein_whitened` (`lambda_snap=1.0`; plus conditioning diagnostic at `lambda_snap=0.01` if `lambda_snap=1.0` degrades physical val RMSE).
    - `bernstein_unwhitened`.
    - `waypoints`.
  - **Model Selection Rule**: Cross-coordinate training losses (`vel_mse` in whitened vs unwhitened vs waypoint coordinates) are **NOT directly comparable**. Always report native loss with its coordinate label AND evaluate physical-space validation action RMSE (meters) and snap energy on `val_dataset.npz`.
- **Paired Closed-Loop Validation** (`scripts/run_pilot_eval.py`):
  - **Validation seeds (15 episodes)**: `T1_StaticClutter: 5000..5004`, `T2_DynamicCrossing: 6000..6004`, `T4_NarrowDynamicSlalom: 7000..7004`.
  - **Required Diagnostics**:
    1. `pilot_conservatism_diag.json`: `cert_horizon=1.6` vs `cert_horizon=0.40, use_accel_tube_in_qp=True` on `MotionPrimitivesSnapHOCBFPlanner`.
    2. `pilot_eval_summary.json`: A/B/C/D + `MotionPrimitives (matched=8)` + `MotionPrimitives (native=30)` + `FlowPilot-Style` + `SafeFlowMatcher-PC` with 2×2 effect decomposition.
    3. `pilot_diversity_diag.json`: 60 representative obstacle-present validation observations (plus 2-episode multi-expert feasibility check if mode collapse is detected).
    4. `pilot_timing_profile.json`: Authentic CPU vs RTX 5060 GPU end-to-end replanning latency (`mean`, `P50`, `P95`, `P99`, `ode_ms`, `cert_ms`, `select_ms`, `%>50 ms`, `NFE=8`, `K=8` gen vs `Top-4` cert).
- **Mandatory Stop Gate**: Do NOT start 5-seed training, full-scale benchmarks, or paper writing until the pilot report is independently audited and approved.
