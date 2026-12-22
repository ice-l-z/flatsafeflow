"""Phase 3-4 FlatSafeFlow v2 controlled validation suite (val seeds 5000..7004 ONLY).

Stages:
  hocbf_tube          -> results/pilot/v2_hocbf_tube_ablation.json
  metric_pareto       -> results/pilot/v2_metric_and_pareto_ablation.json
  ablation_baselines  -> results/pilot/v2_ablation_and_baselines.json
  diversity           -> results/pilot/v2_diversity_diag.json
  timing              -> results/pilot/v2_timing_profile.json
"""
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import json
import math
import multiprocessing
from pathlib import Path
import random
import sys
import time

if os.name == "nt":
    _root = Path(sys.executable).parent
    for _subdir in ("Library/bin", "Lib/site-packages/torch/lib"):
        _dll_dir = _root / _subdir
        if _dll_dir.is_dir():
            os.add_dll_directory(str(_dll_dir))
    try:
        import importlib.util
        _torch_spec = importlib.util.find_spec("torch")
        if _torch_spec is not None and _torch_spec.submodule_search_locations:
            _torch_lib = Path(next(iter(_torch_spec.submodule_search_locations))) / "lib"
            if _torch_lib.is_dir():
                os.add_dll_directory(str(_torch_lib))
    except (ImportError, AttributeError, StopIteration):
        pass

import numpy as np
import torch

from flatsafeflow.env import PyBulletQuadEnv, assert_seed_split, generate_scenario
from flatsafeflow.math.bernstein import BernsteinManifold, SnapWhitener
from flatsafeflow.math.dynamic_hocbf import ObstacleSphere
from flatsafeflow.models.flow_policy import ConditionalFlowPolicy
from flatsafeflow.planners import (
    BarrierGuidedFlowPlanner,
    FlatSafeFlowConfig,
    FlatSafeFlowPlanner,
    FlowPilotPlanner,
    MotionPrimitivesSnapHOCBFPlanner,
    NMPCPlanner,
    ReactiveHOCBFPlanner,
    SafeFlowMatcherPlanner,
    run_episode,
    summarize_results,
)
from flatsafeflow.planners.flow_planners import _candidate_diversity_stats

TIERS = ("T1_StaticClutter", "T2_DynamicCrossing", "T4_NarrowDynamicSlalom")
PILOT_SEEDS = {
    tier: [5000 + 1000 * i + j for j in range(5)]
    for i, tier in enumerate(TIERS)
}
ENV_DEFAULTS = {
    "sense_range": 9.0,
    "latency_ms": 30.0,
    "sigma_p": 0.04,
    "sigma_v": 0.18,
    "add_noise": True,
    "max_duration": 24.0,
}
FACTORIAL_METRICS = (
    "peak_jerk",
    "peak_reference_jerk",
    "replan_jerk_jump_mean",
    "rotor_sat_ratio",
    "mean_tracking_err",
    "p95_tracking_err",
    "mean_proj_delta_l2",
    "mean_proj_delta_W",
    "mean_proj_terminal_drift_m",
    "mean_snap_energy",
    "success_rate",
    "collision_rate",
    "stall_ratio",
    "progress_ratio",
    "spl",
    "mean_speed",
    "fallback_ratio",
    "exec_geom_cert_ratio",
    "exec_hocbf_cert_ratio",
    "mean_e2e_plan_ms",
)
REQUIRED_CHECKPOINT_KEYS = {
    "model_group", "seed", "model_kwargs", "norm_mode", "lambda_snap", "n_params",
    "best_epoch", "best_val_loss", "native_coord_space", "val_action_rmse_m",
    "val_terminal_rmse_m", "peak_vram_mb", "train_time_s", "model_state_dict",
}


def _json_safe(value):
    if value is None:
        return None
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        f = float(value)
        if not math.isfinite(f):
            raise ValueError(f"non-finite JSON value: {f}")
        return f
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    return value


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(_json_safe(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _assert_val_only() -> None:
    for tier, seeds in PILOT_SEEDS.items():
        if tier == "T3_OOD_DenseWind":
            raise AssertionError("T3_OOD_DenseWind is forbidden")
        for s in seeds:
            assert_seed_split(s, "val")
            if 10000 <= s < 20000:
                raise AssertionError(f"test seed leakage: {s}")


def _load_policy(path: Path, expected_group: str, device: torch.device):
    if not path.is_file():
        raise FileNotFoundError(f"missing checkpoint: {path}")
    ckpt = torch.load(path, map_location=device, weights_only=True)
    missing = REQUIRED_CHECKPOINT_KEYS - set(ckpt)
    if missing:
        raise ValueError(f"{path}: missing checkpoint keys {sorted(missing)}")
    if ckpt["model_group"] != expected_group or int(ckpt["seed"]) != 0:
        raise ValueError(f"{path}: group/seed mismatch")
    kwargs = copy.deepcopy(ckpt["model_kwargs"])
    kwargs["norm_mode"] = ckpt["norm_mode"]
    kwargs["lambda_snap"] = ckpt["lambda_snap"]
    pol = ConditionalFlowPolicy(**kwargs).to(device)
    pol.load_state_dict(ckpt["model_state_dict"], strict=True)
    pol.eval()
    return pol, ckpt


def _fit_pca_cov_inv_W(train_data_path: Path, ridge: float = 1e-6) -> tuple[np.ndarray, float]:
    """Fit custom W = inv(Cov(z_expert_flat) + ridge * I) strictly on train split."""
    with np.load(train_data_path, allow_pickle=False) as d:
        seeds = np.asarray(d["seed"])
        tier_id = np.asarray(d["tier_id"])
        if np.any((seeds < 0) | (seeds >= 5000)):
            raise AssertionError("train_dataset contains non-train seed")
        if np.any((tier_id < 0) | (tier_id > 2)):
            raise AssertionError("train_dataset contains forbidden tier")
        z = np.asarray(d["z_expert"], dtype=np.float64).reshape(-1, 15)
    zc = z - z.mean(axis=0, keepdims=True)
    cov = (zc.T @ zc) / max(len(zc) - 1, 1)
    cov = 0.5 * (cov + cov.T) + ridge * np.eye(15, dtype=np.float64)
    W = np.linalg.inv(cov)
    W = 0.5 * (W + W.T)
    eigs = np.linalg.eigvalsh(W)
    return W, float(eigs[-1] / eigs[0])


def _compact_episode_row(row: dict) -> dict:
    # Drop per-step list arrays to keep JSON concise & readable.
    drop_keys = {"n_nfe_per_plan", "n_generated_per_plan", "n_certified_per_plan"}
    return {k: v for k, v in row.items() if k not in drop_keys}


def _compact_summary(summary: dict) -> dict:
    drop_keys = {"n_nfe_per_plan", "n_generated_per_plan", "n_certified_per_plan"}
    out = {k: v for k, v in summary.items() if k not in drop_keys}
    if "n_nfe_per_plan" in summary and summary["n_nfe_per_plan"]:
        arr = np.asarray(summary["n_nfe_per_plan"], dtype=np.float64)
        out["mean_n_nfe"] = float(np.mean(arr))
        out["max_n_nfe"] = float(np.max(arr))
    return out


_WORKER_POLICIES: dict[str, ConditionalFlowPolicy] = {}


def _get_worker_policy(path_str: str, expected_group: str) -> ConditionalFlowPolicy:
    if path_str not in _WORKER_POLICIES:
        pol, _ = _load_policy(Path(path_str), expected_group, torch.device("cpu"))
        _WORKER_POLICIES[path_str] = pol
    return _WORKER_POLICIES[path_str]


def _eval_one(job: dict) -> dict:
    torch.set_num_threads(1)
    method = job["method"]
    tier = job["tier"]
    seed = int(job["seed"])
    max_steps = int(job["max_steps"])
    record_trace = bool(job.get("record_trace", False))
    spec = job["spec"]
    assert_seed_split(seed, "val")
    if tier == "T3_OOD_DenseWind":
        raise AssertionError("T3_OOD_DenseWind is forbidden")
    kind = spec["kind"]
    if kind == "flatsafeflow":
        pol = _get_worker_policy(spec["ckpt_path"], spec["ckpt_group"])
        custom_W = np.asarray(spec["custom_W"], dtype=np.float64) if spec.get("custom_W") is not None else None
        cfg = FlatSafeFlowConfig(
            horizon=1.6,
            num_samples=int(spec.get("num_samples", 8)),
            num_ode_steps=int(spec.get("num_ode_steps", 4)),
            n_certify=int(spec.get("n_certify", 4)),
            noise_scale=float(spec.get("noise_scale", 1.0)),
            structured_noise=bool(spec.get("structured_noise", True)),
            use_snap_metric=bool(spec.get("use_snap_metric", True)),
            lambda_snap=float(spec.get("lambda_snap", 0.01)),
            max_outer=int(spec.get("max_outer", 8)),
            cert_horizon=spec.get("cert_horizon", 0.40),
            use_accel_tube_in_qp=bool(spec.get("use_accel_tube_in_qp", True)),
            use_projection=bool(spec.get("use_projection", True)),
            lambda_terminal=float(spec.get("lambda_terminal", 0.0)),
            lambda_pos=float(spec.get("lambda_pos", 0.0)),
            custom_W=custom_W,
            tracking_error_bound=float(spec.get("tracking_error_bound", 0.0)),
            hocbf_tube_mode=str(spec.get("hocbf_tube_mode", "linear_hocbf_plus_tube_clearance")),
            terminal_drift_bound=spec.get("terminal_drift_bound", None),
            seed=0,
        )
        planner = FlatSafeFlowPlanner(pol, cfg, device="cpu")
    elif kind == "motion_primitives":
        planner = MotionPrimitivesSnapHOCBFPlanner(
            max_outer=int(spec["max_outer"]),
            cert_horizon=spec.get("cert_horizon", 0.40),
            use_accel_tube_in_qp=bool(spec.get("use_accel_tube_in_qp", True)),
            lambda_snap=float(spec.get("lambda_snap", 0.01)),
            hocbf_tube_mode=str(spec.get("hocbf_tube_mode", "linear_hocbf_plus_tube_clearance")),
        )
    elif kind == "flow_pilot":
        pol = _get_worker_policy(spec["ckpt_path"], spec["ckpt_group"])
        planner = FlowPilotPlanner(pol, noise_scale=0.0, num_ode_steps=4, device="cpu", seed=0)
    elif kind == "safe_flow_matcher":
        pol = _get_worker_policy(spec["ckpt_path"], spec["ckpt_group"])
        planner = SafeFlowMatcherPlanner(pol, mode="pc_cbf_qp", noise_scale=0.0, num_ode_steps=4, device="cpu", seed=0)
    elif kind == "barrier_guided":
        pol = _get_worker_policy(spec["ckpt_path"], spec["ckpt_group"])
        planner = BarrierGuidedFlowPlanner(pol, noise_scale=0.0, num_ode_steps=8, device="cpu", seed=0)
    elif kind == "nmpc":
        planner = NMPCPlanner(backend=str(spec.get("backend", "casadi")), horizon=1.6)
    elif kind == "reactive_hocbf":
        planner = ReactiveHOCBFPlanner()
    else:
        raise ValueError(f"unknown planner kind {kind!r}")

    scenario = generate_scenario(tier, seed)
    if scenario.tier == "T3_OOD_DenseWind":
        raise AssertionError("generated forbidden OOD scenario")
    env = PyBulletQuadEnv(scenario, gui=False, **ENV_DEFAULTS)
    try:
        row = run_episode(env, planner, seed=seed, max_steps=max_steps, record_trace=record_trace)
    finally:
        env.close()
    row["method"] = method
    row["max_steps"] = max_steps
    row["split"] = "val"
    if record_trace and "trace" in row:
        # Keep only compact scalar trace summary for T2/T4 diagnostic seeds.
        tr = row.pop("trace")
        row["trace_compact"] = [
            {
                "t": round(float(pt["t"]), 3),
                "speed_mps": float(np.linalg.norm(pt["vel"])),
                "min_clearance_now": (float(pt["min_clearance_now"])
                                      if math.isfinite(float(pt["min_clearance_now"])) else None),
                "e2e_plan_ms": float(pt["e2e_plan_ms"]),
            }
            for pt in tr
        ]
    return row


def _run_jobs(specs: dict[str, dict], tiers, max_steps: int, workers: int,
              trace_targets: set[tuple[str, int]] | None = None) -> dict[str, list[dict]]:
    jobs = []
    for method, spec in specs.items():
        for tier in tiers:
            for seed in PILOT_SEEDS[tier]:
                jobs.append({
                    "method": method,
                    "tier": tier,
                    "seed": seed,
                    "max_steps": max_steps,
                    "spec": spec,
                    "record_trace": bool(trace_targets and (tier, seed) in trace_targets),
                })
    episodes: dict[str, list[dict]] = {m: [] for m in specs}
    t0 = time.perf_counter()
    if workers <= 1:
        for idx, job in enumerate(jobs, 1):
            row = _eval_one(job)
            episodes[row["method"]].append(row)
            print(f"[{idx}/{len(jobs)} {row['method']}] {row['tier'][:2]} {row['seed']} "
                  f"out={row['outcome']} steps={row['n_steps']} prog={row['progress_ratio']:.2f} "
                  f"spd={row['mean_speed']:.2f} fb={row['fallback_ratio']:.2f} "
                  f"pj={row['peak_jerk']:.1f} e2e={row['mean_e2e_plan_ms']:.1f}ms", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers,
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            futs = [pool.submit(_eval_one, j) for j in jobs]
            done = 0
            for fut in as_completed(futs):
                row = fut.result()
                done += 1
                episodes[row["method"]].append(row)
                print(f"[{done}/{len(jobs)} {row['method']}] {row['tier'][:2]} {row['seed']} "
                      f"out={row['outcome']} steps={row['n_steps']} prog={row['progress_ratio']:.2f} "
                      f"spd={row['mean_speed']:.2f} fb={row['fallback_ratio']:.2f} "
                      f"pj={row['peak_jerk']:.1f} e2e={row['mean_e2e_plan_ms']:.1f}ms", flush=True)
    tier_order = {t: i for i, t in enumerate(tiers)}
    for m in episodes:
        episodes[m].sort(key=lambda r: (tier_order[r["tier"]], int(r["seed"])))
    print(f"Finished {len(jobs)} episodes across {len(specs)} methods in {time.perf_counter()-t0:.1f}s", flush=True)
    return episodes


def _factorial_2x2(episodes: dict[str, list[dict]], keys: tuple[str, str, str, str]) -> dict:
    a_k, b_k, c_k, d_k = keys
    def keyed(m):
        return {(r["tier"], r["seed"]): r for r in episodes[m]}
    cells = {k: keyed(k) for k in keys}
    shared = sorted(cells[a_k])
    for k in keys:
        if sorted(cells[k]) != shared or len(shared) != 15:
            raise AssertionError(f"factorial cells not paired across 15 val seeds: {keys}")

    def val(row, metric):
        if metric == "success_rate":
            return float(bool(row["success"]))
        if metric == "collision_rate":
            return float(bool(row["collided"]))
        v = row.get(metric, None)
        return float(v) if (v is not None and math.isfinite(float(v))) else None

    effects = {}
    for metric in FACTORIAL_METRICS:
        quads = []
        for ep in shared:
            vals = [val(cells[k][ep], metric) for k in keys]
            if all(v is not None for v in vals):
                quads.append(vals)
        if not quads:
            effects[metric] = {"train_main_effect": None, "proj_main_effect": None,
                               "interaction_effect": None, "n_paired": 0}
            continue
        arr = np.asarray(quads, dtype=np.float64)
        a, b, c, d = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
        effects[metric] = {
            "train_main_effect": float(np.mean((c + d - a - b) / 2.0)),
            "proj_main_effect": float(np.mean((b + d - a - c) / 2.0)),
            "interaction_effect": float(np.mean(d - b - c + a)),
            "n_paired": int(len(arr)),
        }
    return {
        "cell_order": list(keys),
        "definitions": {
            "train_main_effect": "mean((C+D)/2 - (A+B)/2)",
            "proj_main_effect": "mean((B+D)/2 - (A+C)/2)",
            "interaction_effect": "mean(D - B - C + A)",
        },
        "paired_per_episode": True,
        "effects": effects,
    }


def _common_meta() -> dict:
    return {
        "split": "val",
        "tiers": list(TIERS),
        "seeds": PILOT_SEEDS,
        "n_seeds": 15,
        "test_seed_count": 0,
        "t3_ood_sample_count": 0,
        "environment": ENV_DEFAULTS,
        "qp_solver": "lawson_hanson_nnls_ldp_with_slsqp_fallback",
    }


def stage_hocbf_tube(args) -> dict:
    ckpt = str(args.checkpoint_dir / "bernstein_whitened_lam001" / "seed_0.pt")
    specs = {
        mode: {
            "kind": "flatsafeflow", "ckpt_path": ckpt, "ckpt_group": "bernstein_whitened_lam001",
            "use_snap_metric": True, "lambda_snap": 0.01, "max_outer": 8,
            "cert_horizon": 0.40, "use_accel_tube_in_qp": True,
            "num_samples": 8, "n_certify": 4, "hocbf_tube_mode": mode,
        }
        for mode in ("tube_hocbf", "linear_hocbf_plus_tube_clearance", "geometry_only")
    }
    trace_targets = {("T2_DynamicCrossing", 6000), ("T4_NarrowDynamicSlalom", 7000)}
    episodes = _run_jobs(specs, TIERS, args.max_steps, args.workers, trace_targets=trace_targets)
    summaries = {m: _compact_summary(summarize_results(rows)) for m, rows in episodes.items()}
    key_pairs = {}
    for mode, rows in episodes.items():
        key_pairs[mode] = {
            f"{r['tier']}_seed{r['seed']}": _compact_episode_row(r)
            for r in rows if (r["tier"], r["seed"]) in trace_targets
        }
    return {
        "stage": "hocbf_tube",
        "max_steps": args.max_steps,
        "summaries": summaries,
        "detailed_T2_6000_T4_7000": key_pairs,
        "per_episode": {m: [_compact_episode_row({k: v for k, v in r.items() if k != "trace_compact"}) for r in rows]
                        for m, rows in episodes.items()},
        **_common_meta(),
    }


def stage_metric_pareto(args) -> dict:
    ckpt = str(args.checkpoint_dir / "bernstein_whitened_lam001" / "seed_0.pt")
    bm = BernsteinManifold(horizon=1.6)
    pca_W, pca_cond = _fit_pca_cov_inv_W(args.train_data, ridge=1e-6)
    pca_W_list = pca_W.tolist()
    cond_map = {
        "Euclidean_I": 1.0,
        "Snap_lam1": SnapWhitener(bm, 1.0).condition_number,
        "Snap_lam001": SnapWhitener(bm, 0.01).condition_number,
        "W_DB_lam001_lamT10": SnapWhitener(bm, 0.01, lambda_terminal=10.0).condition_number,
        "W_DB_lam001_lamT100": SnapWhitener(bm, 0.01, lambda_terminal=100.0).condition_number,
        "SnapPos_lam001_lamPos50": SnapWhitener(bm, 0.01, lambda_pos=50.0).condition_number,
        "PCA_Cov_Inv": pca_cond,
        "HardBox_Snap_lam1_dT015": SnapWhitener(bm, 1.0).condition_number,
        "HardBox_Snap_lam001_dT015": SnapWhitener(bm, 0.01).condition_number,
        "HardBox_Snap_lam001_dT030": SnapWhitener(bm, 0.01).condition_number,
    }
    base = {
        "kind": "flatsafeflow", "ckpt_path": ckpt, "ckpt_group": "bernstein_whitened_lam001",
        "max_outer": 8, "cert_horizon": 0.40, "use_accel_tube_in_qp": True,
        "num_samples": 8, "n_certify": 4, "hocbf_tube_mode": "linear_hocbf_plus_tube_clearance",
    }
    specs = {
        "Euclidean_I": {**base, "use_snap_metric": False, "lambda_snap": 0.01},
        "Snap_lam1": {**base, "use_snap_metric": True, "lambda_snap": 1.0},
        "Snap_lam001": {**base, "use_snap_metric": True, "lambda_snap": 0.01},
        "W_DB_lam001_lamT10": {**base, "use_snap_metric": True, "lambda_snap": 0.01, "lambda_terminal": 10.0},
        "W_DB_lam001_lamT100": {**base, "use_snap_metric": True, "lambda_snap": 0.01, "lambda_terminal": 100.0},
        "SnapPos_lam001_lamPos50": {**base, "use_snap_metric": True, "lambda_snap": 0.01, "lambda_pos": 50.0},
        "PCA_Cov_Inv": {**base, "use_snap_metric": True, "lambda_snap": 0.01, "custom_W": pca_W_list},
        "HardBox_Snap_lam1_dT015": {**base, "use_snap_metric": True, "lambda_snap": 1.0, "terminal_drift_bound": 0.15},
        "HardBox_Snap_lam001_dT015": {**base, "use_snap_metric": True, "lambda_snap": 0.01, "terminal_drift_bound": 0.15},
        "HardBox_Snap_lam001_dT030": {**base, "use_snap_metric": True, "lambda_snap": 0.01, "terminal_drift_bound": 0.30},
    }
    episodes = _run_jobs(specs, TIERS, args.max_steps, args.workers)
    summaries = {}
    for m, rows in episodes.items():
        s = _compact_summary(summarize_results(rows))
        s["cond_W"] = cond_map[m]
        summaries[m] = s
    return {
        "stage": "metric_pareto",
        "max_steps": args.max_steps,
        "pca_ridge": 1e-6,
        "pca_fit_split": "train",
        "condition_numbers": cond_map,
        "summaries": summaries,
        "per_episode": {m: [_compact_episode_row(r) for r in rows] for m, rows in episodes.items()},
        **_common_meta(),
    }


def stage_ablation_baselines(args) -> dict:
    unwhite = str(args.checkpoint_dir / "bernstein_unwhitened" / "seed_0.pt")
    w_lam001 = str(args.checkpoint_dir / "bernstein_whitened_lam001" / "seed_0.pt")
    w_lam1 = str(args.checkpoint_dir / "bernstein_whitened" / "seed_0.pt")
    wp = str(args.checkpoint_dir / "waypoints" / "seed_0.pt")
    fb = {
        "kind": "flatsafeflow", "max_outer": 8, "cert_horizon": 0.40,
        "use_accel_tube_in_qp": True, "num_samples": 8, "n_certify": 4,
        "hocbf_tube_mode": "linear_hocbf_plus_tube_clearance",
    }
    specs = {
        # 2x2 at lambda=0.01
        "A_lam001": {**fb, "ckpt_path": unwhite, "ckpt_group": "bernstein_unwhitened", "use_snap_metric": False, "lambda_snap": 0.01},
        "B_lam001": {**fb, "ckpt_path": unwhite, "ckpt_group": "bernstein_unwhitened", "use_snap_metric": True, "lambda_snap": 0.01},
        "C_lam001": {**fb, "ckpt_path": w_lam001, "ckpt_group": "bernstein_whitened_lam001", "use_snap_metric": False, "lambda_snap": 0.01},
        "D_lam001": {**fb, "ckpt_path": w_lam001, "ckpt_group": "bernstein_whitened_lam001", "use_snap_metric": True, "lambda_snap": 0.01},
        # 2x2 at lambda=1.0
        "A_lam1": {**fb, "ckpt_path": unwhite, "ckpt_group": "bernstein_unwhitened", "use_snap_metric": False, "lambda_snap": 1.0},
        "B_lam1": {**fb, "ckpt_path": unwhite, "ckpt_group": "bernstein_unwhitened", "use_snap_metric": True, "lambda_snap": 1.0},
        "C_lam1": {**fb, "ckpt_path": w_lam1, "ckpt_group": "bernstein_whitened", "use_snap_metric": False, "lambda_snap": 1.0},
        "D_lam1": {**fb, "ckpt_path": w_lam1, "ckpt_group": "bernstein_whitened", "use_snap_metric": True, "lambda_snap": 1.0},
        # Baselines
        "MP_matched8": {"kind": "motion_primitives", "max_outer": 8, "cert_horizon": 0.40, "use_accel_tube_in_qp": True, "lambda_snap": 0.01, "hocbf_tube_mode": "linear_hocbf_plus_tube_clearance"},
        "MP_native30": {"kind": "motion_primitives", "max_outer": 30, "cert_horizon": 0.40, "use_accel_tube_in_qp": True, "lambda_snap": 0.01, "hocbf_tube_mode": "linear_hocbf_plus_tube_clearance"},
        "FlowPilot_Style": {"kind": "flow_pilot", "ckpt_path": unwhite, "ckpt_group": "bernstein_unwhitened"},
        "SafeFlowMatcher_PC": {"kind": "safe_flow_matcher", "ckpt_path": wp, "ckpt_group": "waypoints"},
        "Barrier_Guided_Flow": {"kind": "barrier_guided", "ckpt_path": unwhite, "ckpt_group": "bernstein_unwhitened"},
        "NMPC_CasADi": {"kind": "nmpc", "backend": "casadi"},
        "Reactive_HOCBF": {"kind": "reactive_hocbf"},
    }
    episodes = _run_jobs(specs, TIERS, args.max_steps, args.workers)
    summaries = {m: _compact_summary(summarize_results(rows)) for m, rows in episodes.items()}
    return {
        "stage": "ablation_baselines",
        "max_steps": args.max_steps,
        "summaries": summaries,
        "factorial_2x2_lam001": _factorial_2x2(episodes, ("A_lam001", "B_lam001", "C_lam001", "D_lam001")),
        "factorial_2x2_lam1": _factorial_2x2(episodes, ("A_lam1", "B_lam1", "C_lam1", "D_lam1")),
        "per_episode": {m: [_compact_episode_row(r) for r in rows] for m, rows in episodes.items()},
        **_common_meta(),
    }


def _select_60_val_states(val_data: Path, val_anchors: Path) -> list[dict]:
    with np.load(val_data, allow_pickle=False) as d, np.load(val_anchors, allow_pickle=False) as a:
        ego = np.asarray(d["ego_state"], dtype=np.float32)
        tok = np.asarray(d["obs_tokens"], dtype=np.float32)
        seeds = np.asarray(d["seed"], dtype=np.int32)
        tier_id = np.asarray(d["tier_id"], dtype=np.int32)
        C_anc = np.asarray(a["C_anchor"], dtype=np.float64)
        p0_rec = np.asarray(a["p0_rec"], dtype=np.float64)
        v0_rec = np.asarray(a["v0_rec"], dtype=np.float64)
        a0_rec = np.asarray(a["a0_rec"], dtype=np.float64)
    if len(C_anc) != len(seeds):
        raise ValueError("val_anchors_recovered.npz length mismatch with val_dataset.npz")
    for s in np.unique(seeds):
        assert_seed_split(int(s), "val")
    if np.any((tier_id < 0) | (tier_id > 2)):
        raise AssertionError("val_dataset contains forbidden tier")
    # Sanity-check exact C_anchor -> (p0, v0, a0) match (T=1.6).
    T = 1.6
    p0_chk = C_anc[:, 0, :]
    v0_chk = (7.0 / T) * (C_anc[:, 1, :] - C_anc[:, 0, :])
    a0_chk = (42.0 / (T * T)) * (C_anc[:, 2, :] - 2.0 * C_anc[:, 1, :] + C_anc[:, 0, :])
    assert float(np.max(np.abs(p0_chk - p0_rec))) < 1e-10
    assert float(np.max(np.abs(v0_chk - v0_rec))) < 1e-10
    assert float(np.max(np.abs(a0_chk - a0_rec))) < 1e-10

    rng = np.random.default_rng(20261221)
    selected = []
    for tid, tier in enumerate(TIERS):
        cands = np.flatnonzero((tier_id == tid) & np.any(tok[..., 8] > 0.5, axis=1))
        chosen = np.sort(rng.choice(cands, size=20, replace=False))
        for idx in chosen:
            selected.append({
                "dataset_index": int(idx),
                "tier": tier,
                "seed": int(seeds[idx]),
                "ego_state": ego[idx],
                "obs_tokens": tok[idx],
                "p0": p0_rec[idx],
                "v0": v0_rec[idx],
                "a0": a0_rec[idx],
            })
    return selected


def _tokens_to_obstacles(tokens: np.ndarray) -> list[ObstacleSphere]:
    obs = []
    for row in tokens:
        if row[8] <= 0.5:
            continue
        vel = np.asarray(row[3:6], dtype=np.float64)
        is_dyn = float(np.linalg.norm(vel)) > 0.05
        obs.append(ObstacleSphere(
            np.asarray(row[:3], dtype=np.float64),
            vel,
            float(row[6]),
            max_accel=2.0 if is_dyn else 0.0,
            uncertainty_p=0.08,
            uncertainty_v=0.36,
            latency=0.03,
            is_dynamic=is_dyn,
        ))
    return obs


def stage_diversity(args) -> dict:
    states = _select_60_val_states(args.val_data, args.val_anchors)
    manifold = BernsteinManifold(horizon=1.6, n_eval=41)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    policies = {
        "bernstein_unwhitened": _load_policy(args.checkpoint_dir / "bernstein_unwhitened" / "seed_0.pt", "bernstein_unwhitened", device)[0],
        "bernstein_whitened_lam001": _load_policy(args.checkpoint_dir / "bernstein_whitened_lam001" / "seed_0.pt", "bernstein_whitened_lam001", device)[0],
    }
    deltas = (0.10, 0.20, 0.35, 0.50)
    offline_report = {}
    for pname, pol in policies.items():
        planner = FlatSafeFlowPlanner(
            pol,
            FlatSafeFlowConfig(
                horizon=1.6, use_snap_metric=True, lambda_snap=float(pol.lambda_snap),
                max_outer=8, cert_horizon=0.40, use_accel_tube_in_qp=True,
                hocbf_tube_mode="linear_hocbf_plus_tube_clearance",
            ),
            device=device,
        )
        grid_results = {}
        for K in (1, 4, 8):
            for structured in (True, False):
                for nscale in (0.0, 1.0, 1.5):
                    if K == 1 and (not structured or nscale == 1.5):
                        continue
                    if nscale == 0.0 and not structured:
                        continue
                    key = f"K{K}_{'orth' if structured else 'iid'}_s{nscale}"
                    rows_delta = {str(d): [] for d in deltas}
                    div_raw_m = []
                    multi_side_raw = 0
                    pre_post_eff_035 = []
                    pre_post_detour = []
                    feas_ratios = []
                    multi_side_post = 0
                    n_proj_checked = 0
                    for idx, st in enumerate(states):
                        ego_t = torch.as_tensor(st["ego_state"], dtype=torch.float32, device=device)[None]
                        tok_t = torch.as_tensor(st["obs_tokens"], dtype=torch.float32, device=device)[None]
                        gen = torch.Generator(device=device).manual_seed(710000 + 1000 * K + idx)
                        with torch.no_grad():
                            cands = pol.sample_actions(
                                ego_t, tok_t, num_samples=K, num_steps=4,
                                noise_scale=nscale, generator=gen, structured_noise=structured,
                            )[0].cpu().numpy().astype(np.float64)
                        p0, v0, a0 = st["p0"], st["v0"], st["a0"]
                        s0 = _candidate_diversity_stats(manifold, p0, v0, a0, cands, delta_m=0.35)
                        div_raw_m.append(s0["pairwise_div_m"])
                        if s0["distinct_detour_classes"] > 1:
                            multi_side_raw += 1
                        for d_m in deltas:
                            sd = _candidate_diversity_stats(manifold, p0, v0, a0, cands, delta_m=d_m)
                            rows_delta[str(d_m)].append(sd["eff_candidates"])
                        # Post-certification check on representative subset (15 states: 5/tier) for K in {4, 8} & s in {1.0, 1.5}
                        if K >= 4 and nscale > 0.0 and (idx % 4 == 0):
                            n_proj_checked += 1
                            obs_list = _tokens_to_obstacles(st["obs_tokens"])
                            proj_feas = []
                            for zc in cands:
                                zp, pinfo = planner.projector.project(
                                    p0, v0, a0, zc, obs_list,
                                    use_snap_metric=True, use_dynamic_hocbf=True,
                                    use_inter_sample_margin=True, max_outer=8,
                                    check_full_horizon=False,
                                )
                                if pinfo["feasible"]:
                                    proj_feas.append(zp)
                            feas_ratios.append(len(proj_feas) / float(K))
                            sp = _candidate_diversity_stats(manifold, p0, v0, a0, proj_feas, delta_m=0.35) if proj_feas else {"eff_candidates": 0, "distinct_detour_classes": 0}
                            pre_post_eff_035.append((s0["eff_candidates"], sp["eff_candidates"]))
                            pre_post_detour.append((s0["distinct_detour_classes"], sp["distinct_detour_classes"]))
                            if sp["distinct_detour_classes"] > 1:
                                multi_side_post += 1
                    entry = {
                        "K": K,
                        "structured_noise": structured,
                        "noise_scale": nscale,
                        "n_states": len(states),
                        "mean_pairwise_l2_rms_m": float(np.mean(div_raw_m)),
                        "multi_side_raw_ratio": float(multi_side_raw / len(states)),
                        "eff_candidates_by_delta": {d_k: float(np.mean(v)) for d_k, v in rows_delta.items()},
                    }
                    if n_proj_checked > 0:
                        entry["post_cert_subset"] = {
                            "n_states": n_proj_checked,
                            "feasible_candidate_ratio": float(np.mean(feas_ratios)),
                            "pre_eff_035_mean": float(np.mean([x[0] for x in pre_post_eff_035])),
                            "post_eff_035_mean": float(np.mean([x[1] for x in pre_post_eff_035])),
                            "pre_detour_mean": float(np.mean([x[0] for x in pre_post_detour])),
                            "post_detour_mean": float(np.mean([x[1] for x in pre_post_detour])),
                            "multi_side_post_ratio": float(multi_side_post / n_proj_checked),
                        }
                    grid_results[key] = entry
                    print(f"[diversity] {pname} {key}: div={entry['mean_pairwise_l2_rms_m']:.4f}m "
                          f"eff@0.35={entry['eff_candidates_by_delta']['0.35']:.3f} "
                          f"multi_raw={entry['multi_side_raw_ratio']:.3f}", flush=True)
        offline_report[pname] = grid_results

    # Closed-loop K sweep on bernstein_whitened_lam001 across all 15 val seeds.
    ckpt_w = str(args.checkpoint_dir / "bernstein_whitened_lam001" / "seed_0.pt")
    k_specs = {
        f"K{K}_C{nc}": {
            "kind": "flatsafeflow", "ckpt_path": ckpt_w, "ckpt_group": "bernstein_whitened_lam001",
            "use_snap_metric": True, "lambda_snap": 0.01, "max_outer": 8,
            "cert_horizon": 0.40, "use_accel_tube_in_qp": True,
            "num_samples": K, "n_certify": nc, "hocbf_tube_mode": "linear_hocbf_plus_tube_clearance",
        }
        for K, nc in ((1, 1), (4, 4), (8, 4), (8, 1))
    }
    k_eps = _run_jobs(k_specs, TIERS, args.max_steps, args.workers)
    k_summaries = {m: _compact_summary(summarize_results(rows)) for m, rows in k_eps.items()}
    return {
        "stage": "diversity",
        "anchors_source": str(args.val_anchors),
        "uses_zero_anchors": False,
        "obstacle_uncertainty_assumption": {
            "uncertainty_p_m": 0.08,
            "uncertainty_v_mps": 0.36,
            "latency_s": 0.03,
            "max_accel_if_dynamic_mps2": 2.0,
            "note": "Matches 2-sigma perception config in ENV_DEFAULTS; NPZ tokens do not store exact per-frame dynamic max_accel.",
        },
        "n_states": 60,
        "deltas_m": list(deltas),
        "offline_diversity": offline_report,
        "closed_loop_K_sweep": k_summaries,
        "closed_loop_K_per_episode": {m: [_compact_episode_row(r) for r in rows] for m, rows in k_eps.items()},
        **_common_meta(),
    }


@torch.no_grad()
def stage_timing(args) -> dict:
    seed = PILOT_SEEDS["T2_DynamicCrossing"][0]
    assert_seed_split(seed, "val")
    scenario = generate_scenario("T2_DynamicCrossing", seed)
    env = PyBulletQuadEnv(scenario, gui=False, **ENV_DEFAULTS)
    ckpt_path = args.checkpoint_dir / "bernstein_whitened_lam001" / "seed_0.pt"
    pol_cpu, _ = _load_policy(ckpt_path, "bernstein_whitened_lam001", torch.device("cpu"))
    has_cuda = torch.cuda.is_available()
    configs = [(8, 4), (1, 1)]
    results = {}
    try:
        obs, _ = env.reset(seed=seed)
        p_init = env.get_state().p.copy()
        for _ in range(3):
            obs, _, _, _, _ = env.step_trajectory(
                lambda t, p0=p_init: (p0, np.zeros(3), np.zeros(3), np.zeros(3), 0.0, 0.0),
                duration=env.control_dt,
            )
        state = env.get_state()
        local_obs = env.get_local_obstacles(state)
        for K, nc in configs:
            cfg_key = f"K{K}_C{nc}"
            results[cfg_key] = {}
            targets = [("cpu", torch.device("cpu"))]
            if has_cuda:
                targets.append(("cuda_rtx_5060", torch.device("cuda:0")))
            for label, dev in targets:
                pol = copy.deepcopy(pol_cpu).to(dev)
                if dev.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(dev)
                planner = FlatSafeFlowPlanner(
                    pol,
                    FlatSafeFlowConfig(
                        horizon=1.6, num_samples=K, num_ode_steps=4, n_certify=nc,
                        noise_scale=1.0, structured_noise=True, use_snap_metric=True,
                        lambda_snap=0.01, max_outer=8, cert_horizon=0.40,
                        use_accel_tube_in_qp=True,
                        hocbf_tube_mode="linear_hocbf_plus_tube_clearance", seed=0,
                    ),
                    device=dev,
                )
                planner.reset()
                def call_once():
                    if dev.type == "cuda":
                        torch.cuda.synchronize(dev)
                    t0 = time.perf_counter()
                    r = planner.plan(obs, state, local_obs, scenario.goal_pos, env.time,
                                     arena_bounds=(scenario.arena_min, scenario.arena_max))
                    if dev.type == "cuda":
                        torch.cuda.synchronize(dev)
                    e2e = (time.perf_counter() - t0) * 1000.0
                    return r, e2e
                call_once()  # warmup
                e2es, odes, certs, sels = [], [], [], []
                for _ in range(30):
                    r, e2e = call_once()
                    e2es.append(e2e)
                    odes.append(float(r.extra.get("ode_time_ms", 0.0)))
                    certs.append(float(r.extra.get("cert_time_ms", 0.0)))
                    sels.append(float(r.extra.get("select_time_ms", 0.0)))
                arr = np.asarray(e2es, dtype=np.float64)
                entry = {
                    "n_timed_steps": 30,
                    "mean_ms": float(np.mean(arr)),
                    "p50_ms": float(np.percentile(arr, 50)),
                    "p95_ms": float(np.percentile(arr, 95)),
                    "p99_ms": float(np.percentile(arr, 99)),
                    "over_50ms_ratio": float(np.mean(arr > 50.0)),
                    "ode_time_ms": float(np.mean(odes)),
                    "cert_time_ms": float(np.mean(certs)),
                    "select_time_ms": float(np.mean(sels)),
                    "peak_vram_mb": float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 2) if dev.type == "cuda" else 0.0,
                    "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None,
                }
                results[cfg_key][label] = entry
                print(f"[timing] {cfg_key} {label}: mean={entry['mean_ms']:.2f}ms p50={entry['p50_ms']:.2f} "
                      f"p95={entry['p95_ms']:.2f} p99={entry['p99_ms']:.2f} ode={entry['ode_time_ms']:.2f} "
                      f"cert={entry['cert_time_ms']:.2f} >50ms={entry['over_50ms_ratio']:.2f}", flush=True)
    finally:
        env.close()
    return {
        "stage": "timing",
        "tier": "T2_DynamicCrossing",
        "seed": seed,
        "warmup_steps": 1,
        "timed_steps": 30,
        "profiles": results,
        **_common_meta(),
    }


def _parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("hocbf_tube", "metric_pareto", "ablation_baselines", "diversity", "timing", "all"),
                   required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=400)
    p.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/pilot"))
    p.add_argument("--train-data", type=Path, default=Path("data/train_dataset.npz"))
    p.add_argument("--val-data", type=Path, default=Path("data/val_dataset.npz"))
    p.add_argument("--val-anchors", type=Path, default=Path("data/val_anchors_recovered.npz"))
    p.add_argument("--output-dir", type=Path, default=Path("results/pilot"))
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    torch.set_num_threads(1)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    _assert_val_only()
    stage_map = {
        "hocbf_tube": ("v2_hocbf_tube_ablation.json", stage_hocbf_tube),
        "metric_pareto": ("v2_metric_and_pareto_ablation.json", stage_metric_pareto),
        "ablation_baselines": ("v2_ablation_and_baselines.json", stage_ablation_baselines),
        "diversity": ("v2_diversity_diag.json", stage_diversity),
        "timing": ("v2_timing_profile.json", stage_timing),
    }
    to_run = list(stage_map.keys()) if args.stage == "all" else [args.stage]
    for st_name in to_run:
        fname, fn = stage_map[st_name]
        print(f"=== STAGE {st_name} ===", flush=True)
        payload = fn(args)
        out_path = args.output_dir / fname
        _write_json(out_path, payload)
        print(f"WROTE {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
