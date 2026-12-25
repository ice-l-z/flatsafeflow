# FlatSafeFlow `[ARCHIVED RESEARCH DRAFT / 科研废稿归档]`

> [!WARNING]
> **Status: Discontinued Research Prototype / 已止损归档（废稿，不作为有效论文或 SOTA 方案）。**
>
> This repository is archived as a **negative-result research record and reusable simulation/math codebase**. Do **not** treat the proposed planner or benchmark numbers as state-of-the-art or publishable results. Later local experimental iterations containing scenario-specific heuristic patches were intentionally **not** merged here; this repo preserves only the clean pre-patch engineering base.

---

## 1. Reusable Engineering & Math Modules (保留的可复用底座)

The following components are standalone, unit-tested, and safe to reuse in future quadrotor/control projects:

- **6-DoF Quadrotor Physics & Geometric SE(3) Control (`src/flatsafeflow/physics/`)**:
  - `quadrotor_6dof.py`: ENU/FLU 6-DoF rigid-body dynamics, first-order motor lag, aerodynamic drag, Ornstein-Uhlenbeck wind field.
  - `se3_controller.py`: Lee et al. geometric SE(3) controller with thrust-prioritized motor allocation.
- **240 Hz PyBullet Rigid-Body Quadrotor Simulator (`src/flatsafeflow/env/pybullet_quad_env.py`, `assets/agile_quad_x.urdf`)**:
  - Cross-validated against RK4 dynamics (`tests/test_physics_and_math.py`, `tests/test_pybullet_and_expert.py`), native Windows/Linux `p.GUI` & `p.DIRECT` support.
- **Differentially-Flat Bernstein & Continuous-Time Verification Math (`src/flatsafeflow/math/`)**:
  - `bernstein.py`: $C^2$-anchored degree-7 Bernstein manifold, exact Gauss-Legendre snap Hessian, and `SnapWhitener`.
  - `certificate.py`: Exact De Casteljau subdivision and continuous-time Bernstein convex-hull safety verification.
  - `dynamic_hocbf.py`: Sequential metric QP projection (`SnapHOCBFProjector`) and reactive HOCBF controller.
- **Documented Technical Findings (`docs/THEORY_AUDIT.md`, `docs/RELATED_WORK_AUDIT.md`)**:
  - Quantitative verification of the 3-D cubic ($t^3$) nullspace terminal drift in unregularized degree-7 snap metrics ($W = I + \lambda Q_{zz}$).
  - Analysis of the quadratic reachable-tube 2nd-order HOCBF differentiation paradox ($-2\dot{R}^2 - 2R\ddot{R}$ causing spurious hover infeasibility).

---

## 2. Deprecated / Flawed Research Components (废稿部分与已知缺陷 — 勿直接沿用)

This research direction was formally stopped after internal red-team review revealed fundamental flaws:

1. **Literature Overlap (2025–2026)**: Core ideas substantially overlap with published/preprint works (`FlowPilot` RA-L 2026, `SafeFlowMatcher` ICLR 2026, `UniConFlow` T-RO 2026, `FAFM` 2026, and `arXiv:2612.06910`).
2. **Problem-Setting Mismatch**: With pre-extracted low-dimensional obstacle state vectors, classical analytical planners (e.g., MINCO / EGO-Planner / DYNUS) naturally dominate learned flow policies in speed generalization, smoothness, and CPU latency without requiring privileged training data.
3. **Benchmark & Perception Shortcuts (`src/flatsafeflow/env/scenarios.py`, `perception.py`, `expert/multihomotopy_expert.py`) — DO NOT REUSE AS A BENCHMARK**:
   - **Vertical Bypass Shortcut**: All dynamic obstacles in `T2`/`T3`/`T4` are confined to a single horizontal plane (`z = 2.2 m`) under a `6.5 m` ceiling, and the offline expert explicitly climbs above them into empty airspace (`z > 3.5 m`).
   - **Unrealistically Privileged Local Perception**: `LocalNoisyDelayedPerception` exposes full global AABB `shape_offsets` for static boxes and exact per-obstacle ground-truth `max_accel` without FOV or line-of-sight occlusion.
4. **Core Method Degradation**: In subsequent closed-loop tests (not pushed here), multi-modal flow generation suffered from mode collapse or degraded closed-loop SR upon retraining, Dynamic HOCBF had to be disabled in favor of short-horizon (`0.40 s`) geometric-only clearance, and learned policies failed to generalize to higher target speeds (`4 m/s`).

---

## 3. Running Reusable Physics/Math Tests (Windows)

```powershell
.\setup_win.ps1
python scripts\audit_flatsafeflow.py --strict
pytest -q tests\test_physics_and_math.py tests\test_audit_regressions.py
```

> Note: Large datasets (`data/`), model weights (`checkpoints/`), snapshots (`backups/`), and raw experiment logs (`results/`) are excluded from this repository.
