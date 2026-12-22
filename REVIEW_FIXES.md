# FlatSafeFlow 修复版交接说明

2026-12-20 · Windows · Python 3.11.18 · PyBullet DIRECT · CPU 单线程验证

本目录是独立的可运行项目。原 WorkBuddy 目录仍由另一任务维护。保留原 PROGRESS.md 作为基线记录，本次变化以本说明为准。

## 本次复核

完整运行得到 **71 passed in 44.66s**。涵盖原物理和数学 24 项、环境和专家 14 项、模型与规划器 27 项、新增回归 6 项。原 Part 1 两份测试文件内容未改。Part 2 测试修正了排列和形状，按手算的实际传感器时龄验证障碍外推及半径。T1、T2、T4 各 2 个专家回合共 6/6 成功、0 碰撞。该结果只代表离线专家。没有执行训练或多种子正式评测。

在项目根目录下用 PowerShell 复核。

```powershell
$d = 'D:\anaconda\envs\flatsafeflow'
$env:PATH = "$d;$d\Library\mingw-w64\bin;$d\Library\usr\bin;$d\Library\bin;$d\Scripts;$env:PATH"
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:PYTHONPATH = "$PWD\src"
& "$d\python.exe" -I -B scripts\audit_flatsafeflow.py --strict
& "$d\python.exe" -B -m pytest -q -p no:cacheprovider tests
```

## 主要修复与边界

| 环节 | 修复与验收 |
|---|---|
| 包线 | 修正速度和加速度约束线性化右侧符号，保留已违反的范数切平面。平移后的匀速轨迹不再被错误拒绝。原来错误接受的 11.45 m/s、34.35 m/s² 样例已被拦截。 |
| 连续净空 | 新增 math/certificate.py，在返回前用 Bernstein 乘积系数与递归细分独立检查最终轨迹，包括首区间、全部给定障碍、完整几何及松弛回退结果。无法判定的区间按未通过处理。已拦截首区间侵入 6 mm、正弦障碍与悬停点重合、下降穿墙三个样例。 |
| 感知 | 同一快照缓存测量噪声，区分静态物体和运动测量噪声，使用真实快照时龄。障碍物只补偿一次延迟。保留箱体和柱体的几何范围。 |
| 参考与控制 | 直接继承前一参考的位置、速度、加速度。终止制动的末三控制点重合。补充姿态角速度的第三分量，电机分配优先保留总推力与倾转力矩。 |
| 场景与指标 | T2、T3 运动范围覆盖中线。离线专家按运动障碍扫掠范围加入高度引导。peak_jerk 改用 240 Hz 速度差分得到的实际 jerk，包含接触冲击。原参考指标单列 peak_reference_jerk。新旧实验数值不可直接混合。 |
| 规划 | 修复机体系候选转世界系时的平移和批量维度、引导方向、白化精度、结构化噪声 QR 符号、NMPC 的锚点交叉项及线性约束维度。 |

### 认证字段

- solver_feasible 与 max_violation 记录求解器状态及线性化残差。最终选轨需看 feasible 与 certificate_failures。
- continuous_clearance 只覆盖提供给投影器的障碍和给定误差界内的参考轨迹。额外加速度半径采用 0.5 × A × (预测时间 + 时龄)²。1.6 秒远端可能很保守。高斯误差没有确定上界，真实跟踪偏差和未感知物体也不在此证明内。
- continuous_hocbf 另查初始一阶条件及整个区间的二阶条件。存在箱体或柱体时采用几何包围检查，不宣称整段 HOCBF 成立。feasible 仍允许整段净空通过且 HOCBF 仅在可调节点满足的解。仅在 continuous_hocbf 为真时报告整段 HOCBF 证书。
- 拒绝不合格候选不会自动生成一条可行路径。制动回退不自动获得证书。专家的启发式筛选单独标记。K=8 表示八个批量候选，是否有不同绕行拓扑需要训练后按场景验证。

## 给 WorkBuddy 的合并说明

压缩包内 patches 目录含 01-core.patch、02-planners.patch、03-tests.patch 和原文件 SHA-256 清单。已在打包时的源文件副本上检查补丁。先保存正在进行的更改，以当前工程为准逐组运行 git apply --check。仅在检查通过后应用相应补丁，冲突处人工合并，保留后续新增的文件和工作。合并后完整重跑上述测试。不要用整目录覆盖正在编辑的项目。
