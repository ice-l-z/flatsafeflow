# FlatSafeFlow

Differentially-flat snap-whitened rectified flow policies with dynamic HOCBF safety certification for agile quadrotor trajectory planning.

## Overview

- **Physics & Math (`src/flatsafeflow/physics/`, `src/flatsafeflow/math/`)**: 6-DoF quadrotor dynamics, SE(3) geometric controller, Bernstein polynomial trajectory parameterization with exact snap whitening, dynamic HOCBF projector, and continuous-clearance Bernstein certificate verification.
- **Benchmark & Expert (`src/flatsafeflow/env/`, `src/flatsafeflow/expert/`)**: 240 Hz PyBullet rigid-body quadrotor simulator (`T1_StaticClutter`, `T2_DynamicCrossing`, `T3_OOD_DenseWind`, `T4_NarrowDynamicSlalom`), causal noisy/delayed local perception, and multi-homotopy offline expert.
- **Models & Planners (`src/flatsafeflow/models/`, `src/flatsafeflow/planners/`)**: `ObstacleSetTransformer` + `RectifiedFlowHead` conditional flow policies alongside baselines (Motion Primitives, NMPC, Reactive HOCBF, FlowPilot, SafeFlowMatcher, Barrier-Guided Flow) and unified `FlatSafeFlowPlanner`.
- **Scripts & Tests (`scripts/`, `tests/`, `docs/`)**: Dataset collection, policy training, pilot evaluation, strict mathematical/safety audits, and regression test suite.

## Quick Start (Windows)

```powershell
.\setup_win.ps1
```

Run the interactive PyBullet GUI demo:

```bat
run_win_gui.bat
```

Run the strict audit and test suite:

```powershell
python scripts\audit_flatsafeflow.py --strict
pytest -q tests
```

> Note: Large datasets (`data/`), model weights (`checkpoints/`), snapshots (`backups/`), and raw experiment logs (`results/`) are excluded from this repository. See `PROGRESS.md` and `docs/` for full experiment protocols and progress logs.
