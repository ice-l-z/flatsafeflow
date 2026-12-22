# Research Changelog — Part 3A.5 & Part 3B Pilot (`FlatSafeFlow`)

> **Date**: 2026-12-21  
> **Snapshot for Rollback**: [snapshot_pre_3a5](file:///C:/Users/ice/WorkBuddy/flatsafeflow/backups/snapshot_pre_3a5) ([manifest_sha256.json](file:///C:/Users/ice/WorkBuddy/flatsafeflow/backups/snapshot_pre_3a5/manifest_sha256.json))  
> **Unmodified Datasets**: `data/train_dataset.npz` (`58edfb5b5b43...`), `data/val_dataset.npz` (`a571cfb5246a...`)

每项修改均按 **`原问题 → 原因 → 数学或实验依据 → 修改内容 → 验证结果`** 记录。

---

## 1. `src/flatsafeflow/math/certificate.py` — 滚动安全执行窗口与独立验证器一致性

- **原问题**：在 $T=1.6\text{ s}$ 全时域对动态障碍强制施加二次加速度可达管 $\frac{1}{2}A_{\text{obs}}(t+\tau)^2$，导致验证集 `T2/T4` 可达管半径中位数达 `11.64–13.72 m`（最大 `23.76–25.13 m`），超过 `9.0 m` 感知半径；同时 WorkBuddy 初稿存在三处缺陷（误将 `with_accel_tube` 绑在 `tube_in_qp` 上导致 Witness C 漏检、实体箱/柱通过时误标 `continuous_clearance=False`、远端线性净空广播 `(8,3)` vs `(17,3)` 报错、以及嵌套重复调用全时域验证）。
- **原因**：全时域二次膨胀随 $t^2$ 发散，且原 QP 仅用线性预测半径，造成系统性 QP–验证器失配；初稿实现漏掉了“独立验证器必须始终检验加速度管”的不变量。
- **数学或实验依据**：对于 $A_{\text{obs}}=8\text{ m/s}^2, T=1.6\text{ s}, \tau=0.03\text{ s}$，仅加速度管项即达 `10.63 m`；实测 `native30` 在 `T2/T4` 出现 `95–100%` 回退与 `12,944` 次 `clearance` 失败。利用精确广义 De Casteljau 左细分 $\mathbf{c}^{[0,\alpha]} = M_{\text{sub}}(\alpha)\mathbf{c}$（$\alpha = T_{\text{cert}}/T$），可将认证严格限定在滚动执行窗口 $[0, T_{\text{cert}}]$（如 `0.40 s`），将 `tube_R` 中位数降至 `1.83–1.98 m`（最大 `2.77 m`），且不削弱 $A_{\text{obs}}$ 或障碍几何。
- **修改内容**：新增 `_left_subdivision_matrix` / `subdivide_left` 与 `verify_detailed(..., cert_horizon=None)`；独立 `continuous_check` 在认证窗口内始终使用 `with_accel_tube=True`；实体箱/柱通过时保留 `continuous_clearance=True`（仅 `continuous_hocbf=False`）；仅在 `exec_horizon_certified=True` 时递归核查 `full_horizon_certified`；远端线性检查使用 `t_full = np.arange(8)*T/7` 并单独输出 `full_linear_clearance`；保留原 `verify()` 返回签名完全兼容。
- **验证结果**：`audit_flatsafeflow.py --strict` **0 项违反**（Witness C 严格拦截）；`test_de_casteljau_subdivision_exactness`（误差 `<1e-13`）、`test_receding_horizon_rejects_intruder_and_tube_blowup`、`test_default_certificate_rejects_witness_c` 全部通过；`pilot_conservatism_diag.json` 中 `clearance` 失败从 `12,944` 降至 **`0`**，回退率从 `67.7%` 降至 **`8.7%`**。

## 2. `src/flatsafeflow/math/dynamic_hocbf.py` — QP 加速管匹配、诊断字段与 SLSQP 包装开销消除

- **原问题**：(a) `SnapHOCBFProjector` 缺少与验证器匹配的滚动窗口加速度管选项，导致 QP 与验证器目标不一致；(b) 返回字典缺少 `exec_horizon_certified` / `full_horizon_certified` / `delta_z_l2` / `delta_z_W` / 前后 `snap_energy` / `peak_jerk`；(c) `_project_dual` 使用 SciPy `LinearConstraint` 包装器导致 `test_theorem2` 在纯 Python 侧耗时波动至 `185–329 ms`（超过原 `150 ms` 断言）。
- **原因**：原实现假设线性预测半径足够覆盖 `h_dot/h_ddot`，漏掉了 $\dot{R}=2\sigma_v+A_{\text{obs}}(t+\tau)$ 与 $\ddot{R}=A_{\text{obs}}$ 导数项及 `inter_sample_margin` 中的 `2 R_dot^2 + 2 R R_ddot`；SciPy 1.17 的 `LinearConstraint` 在每次 SLSQP 线搜索上产生显著 Python 包装开销。
- **数学或实验依据**：精确求导 $h=d^\top d - R^2$ 得到 $\dot{h}=2d^\top\Delta v - 2R\dot{R}$、$\ddot{h}=2\|\Delta v\|^2 + 2d^\top a - 2\dot{R}^2 - 2R\ddot{R}$；`cProfile` 显示 `j_ineq`/`f_ineq`/`_update_x` 包装函数占大量 CPU 时间。
- **修改内容**：为 `SnapHOCBFProjector` 新增 `cert_horizon` 与 `use_accel_tube_in_qp` 及 `_effective_radius_and_derivs`；在 `inter_sample_margin` 补齐 `extra_l2 = 2 R_dot^2 + 2 R R_ddot - 2 sigma_v^2`；接入 `verify_detailed` 并移除重复的 `full_det` 调用；新增 `exec_horizon_certified`、`full_horizon_certified`、`cert_horizon`、`full_linear_clearance`、`delta_z_l2`、`delta_z_W`、`raw/proj_snap_energy`、`raw/proj_peak_jerk`；将 `_project_dual` 的 `LinearConstraint` 替换为数学完全等价的原生 SLSQP 字典约束。
- **验证结果**：`audit_flatsafeflow.py --strict` **0 项违反**；`test_physics_and_math.py` 含 `test_theorem2_continuous_time_safety_and_jerk_ablations` 全部通过（未放宽任何测试阈值）。

## 3. `src/flatsafeflow/models/flow_policy.py` — 统一归一化规则（消除混淆变量）

- **原问题**：原实现中 `use_snap_whitening=True` 使用全局标量 RMS `std`（各向同性），而 `use_snap_whitening=False` 使用逐维 `std`（各向异性对角缩放），在 A/B/C/D 对比中引入了额外混淆变量。
- **原因**：当标准化矩阵 $D = \text{diag}(\sigma_1,\dots,\sigma_{15}) \neq \sigma I_{15}$ 时，欧氏速度损失等价于 $W^{1/2}D^{-2}W^{1/2}$ 度量而非 $\sigma^{-2}W$，破坏了 Theorem 2 的等距性。
- **数学或实验依据**：理论推导见 [THEORY_AUDIT.md](file:///C:/Users/ice/WorkBuddy/flatsafeflow/docs/THEORY_AUDIT.md) Section 1.4。
- **修改内容**：新增 `norm_mode: str = "auto"|"isotropic"|"per_dim"` 参数，并保存 `self.norm_mode` 与 `self.lambda_snap`；所有主实验（A/B/C/D 及 `waypoints`）统一强制使用 `norm_mode="isotropic"`。
- **验证结果**：`test_policy_normalization_exact_isometry` 验证 `isotropic` 下两种模式均严格满足等距恒等式（`rel=1e-5`），而 `per_dim` 在各向异性数据上确实破坏等距性。

## 4. `src/flatsafeflow/planners/flow_planners.py` — 诚实基线命名、`SafeFlowMatcher-PC` 与完整诊断

- **原问题**：(a) 原 `SafeFlowMatcherPlanner` 仅为单次静态径向位移投影（`EuclideanWaypointCBF`），不足以代表 ICLR 2026 的预测–修正 + 消失时间缩放 CBF-QP；(b) `FlowPilotPlanner` / `BarrierGuidedFlowPlanner` 缺少明确适配命名；(c) 缺乏 `use_projection=False` 开关、NFE 计数（4 步 RK2 = 8 NFE）、多样性和投影修正量统计；(d) 初稿中存在 3 处审计问题（离散 waypoint 虚标连续时间证书、`extra` 取了 `feasible[0]` 而非 `min(feasible)`、`use_projection=False` 仍按可行性筛选候选）。
- **原因**：对比公平性及论文诚信要求必须如实标注实现边界并报告真实选中轨迹的指标。
- **数学或实验依据**：SafeFlowMatcher (`arXiv:2509.24243`) 核心为无约束 Prediction + 消失时间缩放向量场 CBF-QP Correction（含随时间增大的松弛惩罚）；FlowPilot (`arXiv:2608.00635`) 使用深度输入与双流 MoT。
- **修改内容**：添加 `display_name`（`FlowPilot-Style`、`SafeFlowMatcher-PC`、`Barrier-Guided Flow (FM adaptation)`、`FlatSafeFlow`）；为 `SafeFlowMatcherPlanner` 实现 `mode="pc_cbf_qp"`（保留 `legacy_static`）；为 `FlatSafeFlowConfig` 增加 `use_projection`、`cert_horizon`、`use_accel_tube_in_qp`；新增 `_candidate_diversity_stats`；修复上述 3 处初稿问题并移除 `use_projection=False` 中的重复 `verify_detailed` 调用。
- **验证结果**：`test_pc_cbf_qp_pushes_crossing_waypoints_and_finite_derivatives`、`test_honest_planner_display_names`、`test_flatsafeflow_diagnostics_and_unprojected_candidate`、`test_candidate_diversity_stats_are_finite_and_meaningful` 全部通过。

## 5. `src/flatsafeflow/planners/motion_primitives.py`, `nmpc.py`, `evaluator.py`

- **原问题**：`MotionPrimitivesSnapHOCBFPlanner` 硬编码 `max_outer=30`（与 `FlatSafeFlow` 的 `8` 不一致）且缺少证书/修正量日志；`NMPCPlanner` 未明确标注实际后端求解器（`IPOPT` / `L-BFGS-B`，非 SQP）；`evaluator.py` 缺少 `deadlock`、`progress_ratio`、`over_50ms_ratio`、分项证书比例、多样性、NFE 及失败原因计数。
- **修改内容**：为 `MotionPrimitivesSnapHOCBFPlanner` 开放 `max_outer`、`cert_horizon`、`use_accel_tube_in_qp`、`lambda_snap` 等可配参数并输出完整诊断；为 `NMPCPlanner` 增加 `display_name` 属性；扩展 `evaluator.py` 的 `run_episode` 与 `summarize_results`（完整保留旧字段）。
- **验证结果**：`test_honest_planner_display_names`、`test_evaluator_new_summary_keys_preserve_old_contract` 及全量 90 项 `pytest` 验证通过。

## 6. `scripts/train_policies.py` & `scripts/run_pilot_eval.py` — 单种子预实验与并行配对诊断

- **原问题**：原 `wb_task3b_train.txt` 直接规划 15 个 5 种子模型训练且未统一 `norm_mode`、未报告物理 RMSE、未检查 `lambda_snap=1.0` 条件数风险（$\kappa(W)=1.467\times 10^5$）。
- **修改内容**：实现带严格零泄漏校验（禁用 test 种子及 `T3_OOD_DenseWind`）、RTX 5060 `< 6 GB` 显存检查、跨坐标系损失隔离提示、物理验证 RMSE 评估及 checkpoint 重载校验的 `train_policies.py`（支持 `bernstein_whitened_lam001` 条件数诊断）；实现支持 Windows `spawn` 多进程并行回滚评估、2×2 效应分解、60 状态多样性诊断和独立单进程 CPU vs RTX 5060 端到端计时的 `run_pilot_eval.py`（同步修复初稿中 `_factorial_effects` 布尔键映射、`_timing_profile` 缩进及 30 ms 延迟预热、`_run_method` 缺参问题，并将选中白化模型的 `lambda_snap` 统一传入 A/B/C/D 与 MP 对照）。
- **验证结果**：`--smoke` 显存峰值 `154.35 MB`、重载 `max_abs=0.000e+00`；`seed=0` 四模型训练完成并确认 `lambda_snap=0.01` 物理 RMSE (`0.4025 m / 0.1996 m`) 优于 `lambda_snap=1.0` (`0.4359 m / 0.2564 m`) 与 `unwhitened` (`0.4113 m / 0.2044 m`)；四份预实验 JSON 及 2 回合多专家可行性探针全部产出且零泄漏、无 NaN/Inf。

## 7. 预实验暴露的已知待修问题（本轮按要求保持冻结，尚未修改）

1. **`SnapHOCBFProjector` 缺少水平 `x/y` 边界约束**：仅约束 `z_min/z_max`。在 `pilot_conservatism_diag.json`（`matched`）和 `pilot_eval_summary.json`（A/B/C/D/MP）中，**24/24 全部碰撞均为 `bounds` 越界（`0` 次障碍碰撞）**。进入五种子正式训练/评测前必须在 QP 与验证器中补齐 `arena_min/arena_max` 的水平边界约束。
2. **严重模式坍缩**：单标签专家导致 `K=8` 生成的有效候选仅 `1.03–1.07` 个（`noise=1.0` 下成对 RMS `0.037–0.042 m`）。可行性探针已证实 `MultiHomotopyExpert` 在 `98.3%` 的步长上拥有 `>=2` 个不同可行绕行类别（均值 `7.1–7.4` 类）。
3. **实时性瓶颈**：纯 Python SLSQP 认证耗时 `154–162 ms`（占端到端 `222 ms CPU / 243 ms GPU` 的 `~65–73%`），导致 `100%` 规划步超过 `50 ms` 实时预算。
4. **`T2/T4` 高回退率**：在 `A/B/C/D` 中 `T2/T4` 仍受 `altitude_max`/`psi2_nodes`/`acceleration` 约束冲突影响（回退率 `35.7–57.8%`），明显拖低任务进度。
