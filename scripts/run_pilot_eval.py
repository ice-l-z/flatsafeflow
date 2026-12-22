"""Part 3B paired closed-loop pilot evaluation and diagnostics (15 val seeds only)."""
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

# Register both required DLL directories before importing torch / pybullet.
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
import torch  # Always before pybullet.

from flatsafeflow.env import PyBulletQuadEnv, assert_seed_split, generate_scenario
from flatsafeflow.math.bernstein import BernsteinManifold
from flatsafeflow.math.dynamic_hocbf import ObstacleSphere
from flatsafeflow.models.flow_policy import ConditionalFlowPolicy
from flatsafeflow.planners import (
    FlatSafeFlowConfig, FlatSafeFlowPlanner, FlowPilotPlanner,
    MotionPrimitivesSnapHOCBFPlanner, SafeFlowMatcherPlanner, run_episode,
    summarize_results,
)
from flatsafeflow.planners.flow_planners import _candidate_diversity_stats

TIERS = ("T1_StaticClutter", "T2_DynamicCrossing", "T4_NarrowDynamicSlalom")
PILOT_SEEDS = {tier: [5000 + 1000 * i + j for j in range(5)]
               for i, tier in enumerate(TIERS)}
ENV_DEFAULTS = {"sense_range": 9.0, "latency_ms": 30.0, "sigma_p": 0.04,
                "sigma_v": 0.18, "add_noise": True, "max_duration": 24.0}
FACTORIAL_METRICS = (
    "peak_jerk", "peak_reference_jerk", "rotor_sat_ratio", "mean_tracking_err",
    "mean_proj_delta_l2", "mean_proj_delta_W", "mean_snap_energy", "success_rate",
    "collision_rate", "spl", "mean_plan_ms",
)
REQUIRED_CHECKPOINT_KEYS = {
    "model_group", "seed", "model_kwargs", "norm_mode", "lambda_snap", "n_params",
    "best_epoch", "best_val_loss", "native_coord_space", "val_action_rmse_m",
    "val_terminal_rmse_m", "peak_vram_mb", "train_time_s", "model_state_dict",
}


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"non-finite JSON metric: {value}")
        return value
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(_json_safe(payload), indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _device(prefer_cuda: bool) -> torch.device:
    if prefer_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for flow inference but it is unavailable")
    return torch.device("cuda:0" if prefer_cuda else "cpu")


def _load_policy(path: Path, expected_group: str, device: torch.device):
    if not path.is_file():
        raise FileNotFoundError(f"missing checkpoint {path}; run train_policies.py first")
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    missing = REQUIRED_CHECKPOINT_KEYS - set(checkpoint)
    if missing:
        raise ValueError(f"{path}: incomplete checkpoint, missing {sorted(missing)}")
    group = checkpoint["model_group"]
    expected_native = "waypoints" if expected_group == "waypoints" else (
        "euclidean_bernstein" if expected_group == "bernstein_unwhitened"
        else "whitened_bernstein")
    if group != expected_group or checkpoint["native_coord_space"] != expected_native:
        raise ValueError(f"{path}: model_group/native_coord_space mismatch")
    if int(checkpoint["seed"]) != 0:
        raise ValueError(f"{path}: this pilot requires seed=0 checkpoints")
    if checkpoint["normalizer_fit_split"] != "train":
        raise ValueError(f"{path}: normalizer was not fitted on train targets only")
    kwargs = copy.deepcopy(checkpoint["model_kwargs"])
    kwargs["norm_mode"] = checkpoint["norm_mode"]
    kwargs["lambda_snap"] = checkpoint["lambda_snap"]
    policy = ConditionalFlowPolicy(**kwargs).to(device)
    policy.load_state_dict(checkpoint["model_state_dict"], strict=True)
    policy.eval()
    return policy, checkpoint


def _select_whitened(checkpoint_dir: Path, device: torch.device):
    candidates = []
    metadata = {}
    for group, label in (("bernstein_whitened", "lambda_snap=1.0"),
                         ("bernstein_whitened_lam001", "lambda_snap=0.01")):
        path = checkpoint_dir / group / "seed_0.pt"
        if path.is_file():
            policy, checkpoint = _load_policy(path, group, device)
            candidates.append((float(checkpoint["val_action_rmse_m"]), group, policy))
            metadata[group] = {
                "checkpoint_path": str(path), "label": label,
                "lambda_snap": float(checkpoint["lambda_snap"]),
                "val_action_rmse_m": float(checkpoint["val_action_rmse_m"]),
                "best_val_loss": float(checkpoint["best_val_loss"]),
            }
    if not candidates:
        raise FileNotFoundError("no bernstein_whitened seed_0 checkpoint found")
    # Smaller physical validation RMSE is the best-conditioned trained checkpoint.
    _, selected_group, policy = min(candidates, key=lambda item: (item[0], item[1]))
    return policy, {"selection_rule": "lowest physical val_action_rmse_m",
                    "selected_group": selected_group,
                    "selected_checkpoint": metadata[selected_group],
                    "available_candidates": metadata}


def _load_policies(args, device):
    unwhite, _ = _load_policy(args.checkpoint_dir / "bernstein_unwhitened" / "seed_0.pt",
                              "bernstein_unwhitened", device)
    white, selection = _select_whitened(args.checkpoint_dir, device)
    waypoints, _ = _load_policy(args.checkpoint_dir / "waypoints" / "seed_0.pt",
                                "waypoints", device)
    return {"unwhite": unwhite, "white": white, "waypoints": waypoints}, selection


def _config(use_snap_metric: bool, *, lambda_snap: float = 1.0, max_outer=8,
            num_samples=8) -> FlatSafeFlowConfig:
    return FlatSafeFlowConfig(
        horizon=1.6, num_samples=num_samples, num_ode_steps=4, n_certify=4,
        noise_scale=1.0, structured_noise=True, use_snap_metric=use_snap_metric,
        lambda_snap=float(lambda_snap), max_outer=max_outer, cert_horizon=0.40,
        use_accel_tube_in_qp=True, use_projection=True, seed=0)


def _method_factories(args, policies, device):
    selected_lambda = float(policies["white"].lambda_snap)
    return {
        "A_euclid_fm_euclid_proj": lambda: FlatSafeFlowPlanner(
            policies["unwhite"], _config(False, lambda_snap=selected_lambda), device=device),
        "B_euclid_fm_snap_proj": lambda: FlatSafeFlowPlanner(
            policies["unwhite"], _config(True, lambda_snap=selected_lambda), device=device),
        "C_snap_fm_euclid_proj": lambda: FlatSafeFlowPlanner(
            policies["white"], _config(False, lambda_snap=selected_lambda), device=device),
        "D_snap_fm_snap_proj": lambda: FlatSafeFlowPlanner(
            policies["white"], _config(True, lambda_snap=selected_lambda), device=device),
        "MP_matched8": lambda: MotionPrimitivesSnapHOCBFPlanner(
            max_outer=8, cert_horizon=0.40, use_accel_tube_in_qp=True,
            lambda_snap=selected_lambda),
        "MP_native30": lambda: MotionPrimitivesSnapHOCBFPlanner(
            max_outer=30, cert_horizon=0.40, use_accel_tube_in_qp=True,
            lambda_snap=selected_lambda),
        "FlowPilot_Style": lambda: FlowPilotPlanner(
            policies["unwhite"], noise_scale=0.0, num_ode_steps=4, device=device, seed=0),
        "SafeFlowMatcher_PC": lambda: SafeFlowMatcherPlanner(
            policies["waypoints"], mode="pc_cbf_qp", noise_scale=0.0,
            num_ode_steps=4, device=device, seed=0),
    }


def _run_method(factories, methods, tiers, max_steps, device):
    episodes = {}
    for method in methods:
        rows = []
        for tier in tiers:
            for seed in PILOT_SEEDS[tier]:
                assert_seed_split(seed, "val")
                if tier == "T3_OOD_DenseWind":
                    raise AssertionError("T3_OOD_DenseWind is forbidden")
                scenario = generate_scenario(tier, seed)
                if scenario.tier == "T3_OOD_DenseWind":
                    raise AssertionError("generated forbidden OOD scenario")
                env = PyBulletQuadEnv(scenario, gui=False, **ENV_DEFAULTS)
                try:
                    row = run_episode(env, factories[method](), seed=seed,
                                      max_steps=max_steps, record_trace=False)
                    row["method"] = method
                    row["max_steps"] = max_steps
                    row["split"] = "val"
                    rows.append(row)
                finally:
                    env.close()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    peak_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
                    if not peak_mb < 6144.0:
                        raise RuntimeError(f"evaluation peak VRAM {peak_mb:.2f} MB "
                                           "is not strictly below 6144 MB")
                print(f"[{method}] {tier} seed={seed} success={row['success']} "
                      f"collision={row['collided']} steps={row['n_steps']}", flush=True)
        episodes[method] = rows
    return episodes


_WORKER_POLICIES: dict[str, ConditionalFlowPolicy] = {}


def _get_worker_policy(path_str: str, expected_group: str):
    if path_str not in _WORKER_POLICIES:
        policy, _ = _load_policy(Path(path_str), expected_group, torch.device("cpu"))
        _WORKER_POLICIES[path_str] = policy
    return _WORKER_POLICIES[path_str]


def _eval_one_episode(job: dict) -> dict:
    """Top-level spawn-safe episode worker (1 CPU thread per worker)."""
    torch.set_num_threads(1)
    method = job["method"]
    tier = job["tier"]
    seed = int(job["seed"])
    max_steps = int(job["max_steps"])
    cfg = job["spec"]
    assert_seed_split(seed, "val")
    if tier == "T3_OOD_DenseWind":
        raise AssertionError("T3_OOD_DenseWind is forbidden")
    kind = cfg["kind"]
    if kind == "flatsafeflow":
        policy = _get_worker_policy(cfg["ckpt_path"], cfg["ckpt_group"])
        planner = FlatSafeFlowPlanner(
            policy,
            _config(cfg["use_snap_metric"], lambda_snap=cfg["lambda_snap"],
                    max_outer=cfg["max_outer"]),
            device="cpu")
    elif kind == "motion_primitives":
        planner = MotionPrimitivesSnapHOCBFPlanner(
            max_outer=cfg["max_outer"],
            cert_horizon=cfg["cert_horizon"],
            use_accel_tube_in_qp=cfg["use_accel_tube_in_qp"],
            lambda_snap=cfg["lambda_snap"])
    elif kind == "flow_pilot":
        policy = _get_worker_policy(cfg["ckpt_path"], cfg["ckpt_group"])
        planner = FlowPilotPlanner(policy, noise_scale=0.0, num_ode_steps=4,
                                   device="cpu", seed=0)
    elif kind == "safe_flow_matcher":
        policy = _get_worker_policy(cfg["ckpt_path"], cfg["ckpt_group"])
        planner = SafeFlowMatcherPlanner(policy, mode="pc_cbf_qp", noise_scale=0.0,
                                         num_ode_steps=4, device="cpu", seed=0)
    else:
        raise ValueError(f"unknown planner kind {kind!r}")
    scenario = generate_scenario(tier, seed)
    if scenario.tier == "T3_OOD_DenseWind":
        raise AssertionError("generated forbidden OOD scenario")
    env = PyBulletQuadEnv(scenario, gui=False, **ENV_DEFAULTS)
    try:
        row = run_episode(env, planner, seed=seed, max_steps=max_steps, record_trace=False)
        row["method"] = method
        row["max_steps"] = max_steps
        row["split"] = "val"
        row["inference_device"] = "cpu"
        return row
    finally:
        env.close()


def _run_jobs(specs: dict[str, dict], tiers, max_steps: int, workers: int) -> dict[str, list[dict]]:
    jobs = []
    for method, spec in specs.items():
        for tier in tiers:
            for seed in PILOT_SEEDS[tier]:
                jobs.append({"method": method, "tier": tier, "seed": seed,
                             "max_steps": max_steps, "spec": spec})
    episodes: dict[str, list[dict]] = {method: [] for method in specs}
    started = time.perf_counter()
    if workers <= 1:
        for idx, job in enumerate(jobs, 1):
            row = _eval_one_episode(job)
            episodes[row["method"]].append(row)
            print(f"[{idx}/{len(jobs)} {row['method']}] {row['tier']} seed={row['seed']} "
                  f"succ={row['success']} coll={row['collided']} steps={row['n_steps']} "
                  f"prog={row['progress_ratio']:.2f} fb={row['fallback_ratio']:.2f}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers,
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(_eval_one_episode, job) for job in jobs]
            done = 0
            for fut in as_completed(futures):
                row = fut.result()
                done += 1
                episodes[row["method"]].append(row)
                print(f"[{done}/{len(jobs)} {row['method']}] {row['tier']} seed={row['seed']} "
                      f"succ={row['success']} coll={row['collided']} steps={row['n_steps']} "
                      f"prog={row['progress_ratio']:.2f} fb={row['fallback_ratio']:.2f}", flush=True)
    # Deterministic order regardless of worker completion order.
    tier_order = {t: i for i, t in enumerate(tiers)}
    for method in episodes:
        episodes[method].sort(key=lambda r: (tier_order[r["tier"]], int(r["seed"])))
    print(f"Finished {len(jobs)} episodes across {len(specs)} methods in "
          f"{time.perf_counter() - started:.1f}s (workers={workers})", flush=True)
    return episodes


def _conservatism(args, selected_lambda: float) -> dict:
    configs = {
        "native30": {"kind": "motion_primitives", "max_outer": 30, "cert_horizon": 1.6,
                     "use_accel_tube_in_qp": False, "lambda_snap": 1.0},
        "matched": {"kind": "motion_primitives", "max_outer": 30, "cert_horizon": 0.40,
                    "use_accel_tube_in_qp": True, "lambda_snap": float(selected_lambda)},
    }
    episodes = _run_jobs(configs, TIERS, args.conservatism_max_steps, args.workers)
    metrics = {}
    for method, rows in episodes.items():
        summary = summarize_results(rows)
        metrics[method] = {
            "config": {k: v for k, v in configs[method].items() if k != "kind"},
            "max_steps": args.conservatism_max_steps,
            "n_episodes": len(rows), "success_rate": summary["success_rate"],
            "collision_rate": summary["collision_rate"],
            "deadlock_rate": summary["deadlock_rate"],
            "progress_ratio": summary["progress_ratio"]["mean"],
            "fallback_ratio": summary["fallback_ratio"]["mean"],
            "solver_feasible_ratio": summary["solver_feasible_ratio"]["mean"],
            "continuous_clearance_ratio": summary["continuous_clearance_ratio"]["mean"],
            "exec_cert_ratio": summary["exec_cert_ratio"]["mean"],
            "full_cert_ratio": summary["full_cert_ratio"]["mean"],
            "cert_failure_counts": summary["cert_failure_counts"],
            "mean_plan_ms": summary["mean_plan_ms"]["mean"],
        }
    return {
        "split": "val", "tiers": list(TIERS), "seeds": PILOT_SEEDS,
        "environment": ENV_DEFAULTS,
        "paired": True, "max_steps": args.conservatism_max_steps,
        "same_max_steps_for_both": True, "methods": metrics,
        "per_episode": episodes,
        "note": "native30 retains the original 1.6 s certificate (lambda_snap=1.0); "
                f"matched uses 0.40 s receding horizon with matched QP accel tube "
                f"(lambda_snap={selected_lambda}). Both use max_outer=30 and identical steps.",
    }


def _factorial_effects(episodes_by_method: dict) -> dict:
    keys = ("A_euclid_fm_euclid_proj", "B_euclid_fm_snap_proj",
            "C_snap_fm_euclid_proj", "D_snap_fm_snap_proj")
    for key in keys:
        if len(episodes_by_method[key]) != 15:
            raise ValueError("factorial analysis requires exactly 15 episodes per cell")
    def keyed(method):
        return {(row["tier"], row["seed"]): row for row in episodes_by_method[method]}
    cells = {key: keyed(key) for key in keys}
    if len({tuple(sorted(cell)) for cell in cells.values()}) != 1:
        raise AssertionError("factorial episodes are not paired")
    paired = {key: [cells[key][episode] for episode in sorted(cells[key])] for key in keys}
    effects = {}
    def _episode_metric(row, metric):
        if metric == "success_rate":
            return float(bool(row["success"]))
        if metric == "collision_rate":
            return float(bool(row["collided"]))
        return float(row[metric])
    for metric in FACTORIAL_METRICS:
        values = {key: np.asarray([_episode_metric(row, metric) for row in paired[key]])
                  for key in keys}
        a, b, c, d = (values[key] for key in keys)
        effects[metric] = {
            "train_main_effect": float(np.mean((c + d - a - b) / 2.0)),
            "proj_main_effect": float(np.mean((b + d - a - c) / 2.0)),
            "interaction_effect": float(np.mean(d - b - c + a)),
        }
    return {
        "cell_order": list(keys),
        "factors": {"train": ["euclid_fm", "snap_fm"],
                    "proj": ["euclid_proj", "snap_proj"]},
        "definitions": {
            "train_main_effect": "mean((C+D)/2 - (A+B)/2)",
            "proj_main_effect": "mean((B+D)/2 - (A+C)/2)",
            "interaction_effect": "mean(D - B - C + A)",
        },
        "paired_per_episode": True, "n_per_cell": 15, "effects": effects,
    }


def _failure_cases(episodes_by_method: dict) -> list[dict]:
    failures = []
    for method, rows in episodes_by_method.items():
        for row in rows:
            reasons = []
            if row["collided"]:
                reasons.append("collision")
            if row.get("timed_out", False):
                reasons.append("timeout")
            if float(row.get("fallback_ratio", 0.0)) >= 0.25:
                reasons.append("fallback_heavy")
            if reasons:
                failures.append({"method": method, "tier": row["tier"],
                                 "seed": row["seed"], "reasons": reasons,
                                 "collision_kind": row.get("collision_kind"),
                                 "fallback_ratio": row["fallback_ratio"],
                                 "progress_ratio": row["progress_ratio"],
                                 "n_steps": row["n_steps"]})
    return failures


def _evaluation_summary(args, policies, whitened_selection, device) -> dict:
    selected_lambda = float(policies["white"].lambda_snap)
    unwhite_path = str(args.checkpoint_dir / "bernstein_unwhitened" / "seed_0.pt")
    white_group = whitened_selection["selected_group"]
    white_path = str(args.checkpoint_dir / white_group / "seed_0.pt")
    wp_path = str(args.checkpoint_dir / "waypoints" / "seed_0.pt")
    specs = {
        "A_euclid_fm_euclid_proj": {"kind": "flatsafeflow", "ckpt_path": unwhite_path,
                                    "ckpt_group": "bernstein_unwhitened",
                                    "use_snap_metric": False, "lambda_snap": selected_lambda,
                                    "max_outer": 8},
        "B_euclid_fm_snap_proj": {"kind": "flatsafeflow", "ckpt_path": unwhite_path,
                                  "ckpt_group": "bernstein_unwhitened",
                                  "use_snap_metric": True, "lambda_snap": selected_lambda,
                                  "max_outer": 8},
        "C_snap_fm_euclid_proj": {"kind": "flatsafeflow", "ckpt_path": white_path,
                                  "ckpt_group": white_group,
                                  "use_snap_metric": False, "lambda_snap": selected_lambda,
                                  "max_outer": 8},
        "D_snap_fm_snap_proj": {"kind": "flatsafeflow", "ckpt_path": white_path,
                                "ckpt_group": white_group,
                                "use_snap_metric": True, "lambda_snap": selected_lambda,
                                "max_outer": 8},
        "MP_matched8": {"kind": "motion_primitives", "max_outer": 8,
                        "cert_horizon": 0.40, "use_accel_tube_in_qp": True,
                        "lambda_snap": selected_lambda},
        "MP_native30": {"kind": "motion_primitives", "max_outer": 30,
                        "cert_horizon": 0.40, "use_accel_tube_in_qp": True,
                        "lambda_snap": selected_lambda},
        "FlowPilot_Style": {"kind": "flow_pilot", "ckpt_path": unwhite_path,
                            "ckpt_group": "bernstein_unwhitened"},
        "SafeFlowMatcher_PC": {"kind": "safe_flow_matcher", "ckpt_path": wp_path,
                               "ckpt_group": "waypoints"},
    }
    episodes = _run_jobs(specs, TIERS, args.eval_max_steps, args.workers)
    summaries = {method: summarize_results(rows) for method, rows in episodes.items()}
    return {
        "task": "Part 3B paired closed-loop pilot validation",
        "split": "val", "tiers": list(TIERS), "seeds": PILOT_SEEDS,
        "n_seeds": 15, "environment": ENV_DEFAULTS, "max_steps": args.eval_max_steps,
        "flow_inference_device": "cpu (parallel rollout workers; RTX 5060 CUDA measured separately in pilot_timing_profile.json)",
        "workers": args.workers,
        "flow_config": {"K": 8, "num_ode_steps": 4, "n_nfe": 8, "n_certify": 4,
                        "lambda_snap": selected_lambda,
                        "cert_horizon": 0.40, "use_accel_tube_in_qp": True,
                        "max_outer": 8, "noise_scale": 1.0, "structured_noise": True},
        "method_configs": {
            "A_euclid_fm_euclid_proj": "bernstein_unwhitened, use_snap_metric=False",
            "B_euclid_fm_snap_proj": "bernstein_unwhitened, use_snap_metric=True",
            "C_snap_fm_euclid_proj": "best-conditioned bernstein_whitened, use_snap_metric=False",
            "D_snap_fm_snap_proj": "best-conditioned bernstein_whitened, use_snap_metric=True",
            "MP_matched8": "MotionPrimitivesSnapHOCBFPlanner(max_outer=8, cert_horizon=0.40, use_accel_tube_in_qp=True)",
            "MP_native30": "MotionPrimitivesSnapHOCBFPlanner(max_outer=30, cert_horizon=0.40, use_accel_tube_in_qp=True)",
            "FlowPilot_Style": "FlowPilotPlanner(bernstein_unwhitened), raw unprojected, K=1, noise=0",
            "SafeFlowMatcher_PC": "SafeFlowMatcherPlanner(waypoints, mode='pc_cbf_qp'), K=1, noise=0",
        },
        "whitened_checkpoint_selection": whitened_selection,
        "coordinate_space_warning": "Do not compare native training losses across coordinate spaces.",
        "summaries": summaries, "factorial_2x2": _factorial_effects(episodes),
        "failure_cases": _failure_cases(episodes),
        "failure_case_definition": "Every collision or timeout, plus fallback_ratio >= 0.25.",
        "per_episode": episodes,
    }


def _load_validation_states(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as archive:
        needed = {"ego_state", "obs_tokens", "tier_id", "seed"}
        if not needed <= set(archive.files):
            raise ValueError(f"{path}: missing diversity-state arrays")
        arrays = {key: np.array(archive[key], copy=True) for key in needed}
    if arrays["ego_state"].shape[1:] != (16,) or arrays["obs_tokens"].shape[1:] != (10, 9):
        raise ValueError("invalid ego_state/obs_tokens shapes")
    for seed in np.unique(arrays["seed"]):
        assert_seed_split(int(seed), "val")
    if not np.all((arrays["seed"] >= 5000) & (arrays["seed"] < 9000)):
        raise AssertionError("diversity states contain a non-validation seed")
    if np.any((arrays["tier_id"] < 0) | (arrays["tier_id"] > 2)):
        raise AssertionError("diversity states contain T3_OOD_DenseWind")
    if not all(np.all(np.isfinite(arrays[key])) for key in needed):
        raise ValueError("non-finite diversity-state values")
    return arrays


def _select_states(arrays: dict[str, np.ndarray]) -> list[dict]:
    rng = np.random.default_rng(20261221)
    selected = []
    for tier_id, tier in enumerate(TIERS):
        candidates = np.flatnonzero((arrays["tier_id"] == tier_id)
                                    & np.any(arrays["obs_tokens"][..., 8] > 0.5, axis=1))
        if len(candidates) < 20:
            raise ValueError(f"{tier}: fewer than 20 obstacle-present validation states")
        chosen = np.sort(rng.choice(candidates, size=20, replace=False))
        for index in chosen:
            selected.append({"dataset_index": int(index), "tier": tier,
                             "tier_id": tier_id, "seed": int(arrays["seed"][index]),
                             "ego_state": arrays["ego_state"][index],
                             "obs_tokens": arrays["obs_tokens"][index]})
    assert len(selected) == 60 and len({(r["tier"], r["seed"], r["dataset_index"])
                                        for r in selected}) == 60
    return selected


@torch.no_grad()
def _sample_candidates(policy, ego, tokens, noise_scale, seed, device):
    generator = torch.Generator(device=device).manual_seed(seed)
    return policy.sample_actions(
        ego[None], tokens[None], num_samples=8, num_steps=4,
        noise_scale=noise_scale, generator=generator, structured_noise=True)[0]


def _diversity_stats(manifold, candidates) -> dict:
    values = _candidate_diversity_stats(manifold, np.zeros(3), np.zeros(3), np.zeros(3),
                                        candidates, delta_m=0.35)
    return {"mean_pairwise_l2_rms_separation_m": values["pairwise_div_m"],
            "effective_candidate_count_delta_0p35m": values["eff_candidates"],
            "distinct_detour_class_count": values["distinct_detour_classes"]}


def _projection_diversity(planner, candidates, tokens):
    """Project local-frame candidates against token-only obstacles; no ground truth.

    This is a coordinate-free diversity diagnostic with zero world anchors, not
    a closed-loop certificate claim. Obstacle uncertainty is unavailable in NPZ
    tokens, so the diagnostic uses zero uncertainty and states that explicitly.
    """
    projected = []
    for candidate in candidates:
        points = np.asarray(candidate, dtype=np.float64).reshape(5, 3)
        obstacles = []
        for token in tokens:
            if token[8] <= 0.5:
                continue
            obstacles.append(ObstacleSphere(np.asarray(token[:3], dtype=np.float64),
                                            np.asarray(token[3:6], dtype=np.float64),
                                            float(token[6]), 0.0,
                                            uncertainty_p=0.0, uncertainty_v=0.0,
                                            latency=0.0))
        point, _ = planner.projector.project(
            np.zeros(3), np.zeros(3), np.zeros(3), points, obstacles,
            use_snap_metric=True, use_dynamic_hocbf=True,
            use_inter_sample_margin=True, max_outer=8)
        projected.append(np.asarray(point))
    return projected


def _diversity(args, policies, device) -> dict:
    arrays = _load_validation_states(args.val_data)
    states = _select_states(arrays)
    manifold = BernsteinManifold(horizon=1.6, n_eval=41)
    policy_names = {"bernstein_unwhitened": policies["unwhite"],
                    "bernstein_whitened": policies["white"]}
    report = {
        "split": "val", "seed_selection_seed": 20261221,
        "selection": "20 deterministic obstacle-present validation samples per tier; "
                     "at least one valid obstacle token required",
        "n_states": 60, "per_tier_counts": {tier: 20 for tier in TIERS},
        "tiers": list(TIERS), "seeds": PILOT_SEEDS,
        "K": 8, "num_ode_steps": 4, "n_nfe": 8, "structured_noise": True,
        "delta_m": 0.35, "device": str(device), "methods": {},
        "projection_note": "Pre/post projection uses only NPZ obstacle tokens, zero "
                           "anchors and zero obstacle uncertainty; it is not a "
                           "closed-loop safety or certification metric.",
    }
    for name, policy in policy_names.items():
        method = {"noise_scale_1.0": {}, "noise_scale_0.0": {},
                  "pre_post_projection_subset": {}}
        for state_index, state in enumerate(states):
            ego = torch.as_tensor(state["ego_state"], dtype=torch.float32, device=device)
            tokens = torch.as_tensor(state["obs_tokens"], dtype=torch.float32, device=device)
            noisy = _sample_candidates(policy, ego, tokens, 1.0,
                                       610000 + state_index, device).cpu().numpy()
            deterministic = _sample_candidates(policy, ego, tokens, 0.0,
                                               620000 + state_index, device).cpu().numpy()
            method["noise_scale_1.0"][str(state_index)] = _diversity_stats(manifold, noisy)
            method["noise_scale_0.0"][str(state_index)] = _diversity_stats(manifold, deterministic)
            # Five states per tier = 15 obstacle-present states.
            if state_index % 4 == 0:
                planner = FlatSafeFlowPlanner(
                    policy, _config(True, lambda_snap=float(policy.lambda_snap)), device=device)
                projected = _projection_diversity(planner, noisy, state["obs_tokens"])
                method["pre_post_projection_subset"][str(state_index)] = {
                    "seed": state["seed"], "tier": state["tier"],
                    "pre": _diversity_stats(manifold, noisy),
                    "post": _diversity_stats(manifold, projected),
                    "paired_absolute_change": {
                        key: (_diversity_stats(manifold, projected)[key]
                              - _diversity_stats(manifold, noisy)[key])
                        for key in ("mean_pairwise_l2_rms_separation_m",
                                    "effective_candidate_count_delta_0p35m",
                                    "distinct_detour_class_count")
                    },
                }
        method["noise_comparison"] = {
            "noise_1_minus_noise_0_mean": {
                key: float(np.mean([method["noise_scale_1.0"][str(i)][key]
                                    - method["noise_scale_0.0"][str(i)][key]
                                    for i in range(60)]))
                for key in ("mean_pairwise_l2_rms_separation_m",
                            "effective_candidate_count_delta_0p35m",
                            "distinct_detour_class_count")
            }
        }
        method["noise_scale_1.0_mean"] = {
            key: float(np.mean([row[key] for row in method["noise_scale_1.0"].values()]))
            for key in ("mean_pairwise_l2_rms_separation_m",
                        "effective_candidate_count_delta_0p35m",
                        "distinct_detour_class_count")}
        method["noise_scale_0.0_mean"] = {
            key: float(np.mean([row[key] for row in method["noise_scale_0.0"].values()]))
            for key in ("mean_pairwise_l2_rms_separation_m",
                        "effective_candidate_count_delta_0p35m",
                        "distinct_detour_class_count")}
        subset = method["pre_post_projection_subset"]
        if len(subset) != 15 or any(sum(row["tier"] == tier for row in subset.values()) != 5
                                    for tier in TIERS):
            raise AssertionError("projection subset must contain five states per tier")
        method["pre_post_projection_summary"] = {
            "n_states": len(subset), "five_per_tier": True,
            "pre_mean": {key: float(np.mean([row["pre"][key] for row in subset.values()]))
                         for key in ("mean_pairwise_l2_rms_separation_m",
                                     "effective_candidate_count_delta_0p35m",
                                     "distinct_detour_class_count")},
            "post_mean": {key: float(np.mean([row["post"][key] for row in subset.values()]))
                          for key in ("mean_pairwise_l2_rms_separation_m",
                                      "effective_candidate_count_delta_0p35m",
                                      "distinct_detour_class_count")},
        }
        report["methods"][name] = method
        print(f"[diversity] {name}: {json.dumps(method['noise_scale_1.0_mean'])}", flush=True)
    report["selected_states"] = [{key: value for key, value in state.items()
                                  if key not in ("ego_state", "obs_tokens")}
                                 for state in states]
    return report


def _timing_stats(samples: list[dict]) -> dict:
    times = np.asarray([row["plan_time_ms"] for row in samples], dtype=np.float64)
    def stat(key):
        return float(np.mean([row[key] for row in samples]))
    return {
        "n_timed_steps": len(samples), "mean": float(np.mean(times)),
        "p50": float(np.percentile(times, 50)), "p95": float(np.percentile(times, 95)),
        "p99": float(np.percentile(times, 99)), "ode_time_ms": stat("ode_time_ms"),
        "cert_time_ms": stat("cert_time_ms"), "select_time_ms": stat("select_time_ms"),
        "over_50ms_ratio": float(np.mean(times > 50.0)),
        "n_nfe": 8, "n_generated": 8, "n_certified_attempted": 4,
        "per_step_ms": times.tolist(),
    }


@torch.no_grad()
def _timing_profile(args, policies, device) -> dict:
    seed = PILOT_SEEDS["T2_DynamicCrossing"][0]
    assert_seed_split(seed, "val")
    scenario = generate_scenario("T2_DynamicCrossing", seed)
    env = PyBulletQuadEnv(scenario, gui=False, **ENV_DEFAULTS)
    report = {
        "split": "val", "tier": "T2_DynamicCrossing", "seed": seed,
        "environment": ENV_DEFAULTS, "warmup_steps": 1, "timed_steps": 20,
        "timing_scope": "end-to-end FlatSafeFlowPlanner.plan(), including CPU numpy "
                        "projection/certification and CUDA transfers",
        "config": {"K": 8, "num_ode_steps": 4, "n_nfe": 8, "n_certify": 4,
                   "cert_horizon": 0.40, "use_accel_tube_in_qp": True, "max_outer": 8},
        "devices": {},
    }
    try:
        obs, _ = env.reset(seed=seed)
        # Advance briefly past the 30 ms causal perception latency so T2 obstacles are visible.
        p_init = env.get_state().p.copy()
        for _ in range(3):
            obs, _, _, _, _ = env.step_trajectory(
                lambda t, p0=p_init: (p0, np.zeros(3), np.zeros(3), np.zeros(3), 0.0, 0.0),
                duration=env.control_dt)
        state = env.get_state()
        local_obstacles = env.get_local_obstacles(state)
        if not local_obstacles:
            raise AssertionError("representative T2 state has no obstacle")
        cuda_device = device if device.type == "cuda" else torch.device("cuda:0")
        if not torch.cuda.is_available():
            raise RuntimeError("timing profile requires CUDA for the RTX 5060 comparison")
        if "5060" not in torch.cuda.get_device_name(cuda_device).lower().replace(" ", ""):
            raise RuntimeError("timing profile requires an RTX 5060")
        for label, target in (("cpu", torch.device("cpu")),
                              ("cuda_rtx_5060", cuda_device)):
            if target.type == "cuda":
                name = torch.cuda.get_device_name(target)
                if "5060" not in name.lower().replace(" ", ""):
                    raise RuntimeError(f"CUDA timing requires RTX 5060, found {name}")
            # Move the policy rather than sharing mutable planner state between devices.
            policy = copy.deepcopy(policies["white"]).to(target)
            planner = FlatSafeFlowPlanner(
                policy, _config(True, lambda_snap=float(policy.lambda_snap)), device=target)
            planner.reset()
            def invoke():
                if target.type == "cuda":
                    torch.cuda.synchronize(target)
                result = planner.plan(obs, state, local_obstacles, scenario.goal_pos,
                                      env.time, arena_bounds=(scenario.arena_min,
                                                              scenario.arena_max))
                if target.type == "cuda":
                    torch.cuda.synchronize(target)
                return result
            invoke()  # One warmup; excluded from statistics.
            samples = []
            for _ in range(20):
                result = invoke()
                extra = result.extra
                if int(extra.get("n_nfe", 0)) != 8 or int(extra.get("n_generated", 0)) != 8 \
                        or int(extra.get("n_certified_attempted", 0)) != 4:
                    raise AssertionError("timing plan did not execute K=8, NFE=8, n_certify=4")
                samples.append({"plan_time_ms": float(result.plan_time_ms),
                                "ode_time_ms": float(extra.get("ode_time_ms", 0.0)),
                                "cert_time_ms": float(extra.get("cert_time_ms", 0.0)),
                                "select_time_ms": float(extra.get("select_time_ms", 0.0))})
            stats = _timing_stats(samples)
            stats["device"] = str(target)
            stats["gpu_name"] = torch.cuda.get_device_name(target) if target.type == "cuda" else None
            if target.type == "cuda":
                stats["peak_vram_mb"] = float(torch.cuda.max_memory_allocated(target)) / (1024.0 ** 2)
                if not stats["peak_vram_mb"] < 6144.0:
                    raise RuntimeError("timing exceeded the strict 6144 MB VRAM limit")
            report["devices"][label] = stats
            print(f"[timing] {label}: mean={stats['mean']:.3f} ms "
                  f"p95={stats['p95']:.3f} ms", flush=True)
    finally:
        env.close()
    report["cuda_over_cpu_speedup"] = (report["devices"]["cpu"]["mean"]
                                       / report["devices"]["cuda_rtx_5060"]["mean"])
    return report


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/pilot"))
    parser.add_argument("--val-data", type=Path, default=Path("data/val_dataset.npz"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/pilot"))
    parser.add_argument("--device", type=str, default="cuda",
                        help="flow inference device: cuda or cpu")
    parser.add_argument("--eval-max-steps", type=int, default=400)
    parser.add_argument("--conservatism-max-steps", type=int, default=240)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--skip-conservatism", action="store_true")
    parser.add_argument("--skip-diversity", action="store_true")
    parser.add_argument("--skip-timing", action="store_true")
    args = parser.parse_args(argv)
    if args.eval_max_steps < 1 or args.conservatism_max_steps < 1:
        parser.error("max-step options must be positive")
    try:
        args.device = torch.device(args.device)
    except (RuntimeError, ValueError) as exc:
        parser.error(f"invalid --device: {exc}")
    if args.device.type not in ("cpu", "cuda"):
        parser.error("--device must be cpu or cuda")
    if args.device.type == "cuda" and args.device.index is None:
        args.device = torch.device("cuda:0")
    return args


def main(argv=None) -> int:
    args = _parse_args(argv)
    torch.set_num_threads(1)
    _seed_everything(0)
    device = _device(args.device.type == "cuda")
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(device)
        if "rtx" not in gpu_name.lower() or "5060" not in gpu_name.lower().replace(" ", ""):
            raise RuntimeError(f"pilot evaluation requires an RTX 5060, found {gpu_name!r}")
        total_mb = torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 2)
        if not 7000.0 <= total_mb <= 9500.0:
            raise RuntimeError(f"expected an approximately 8 GB RTX 5060, found {total_mb:.1f} MB")
    # Fail before creating any report if a forbidden seed or checkpoint is found.
    for tier, seeds in PILOT_SEEDS.items():
        if tier == "T3_OOD_DenseWind":
            raise AssertionError("T3_OOD_DenseWind is forbidden")
        for seed in seeds:
            assert_seed_split(seed, "val")
            scenario = generate_scenario(tier, seed)
            if scenario.tier == "T3_OOD_DenseWind":
                raise AssertionError("T3_OOD_DenseWind generated")
    policies, selection = _load_policies(args, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    common = {"split": "val", "tiers": list(TIERS), "seeds": PILOT_SEEDS,
              "test_seed_count": 0, "t3_ood_sample_count": 0,
              "environment": ENV_DEFAULTS}
    if not args.skip_conservatism:
        path = args.output_dir / "pilot_conservatism_diag.json"
        _write_json(path, _conservatism(args, float(policies["white"].lambda_snap)) | common)
        print(f"Wrote {path}", flush=True)
    path = args.output_dir / "pilot_eval_summary.json"
    _write_json(path, _evaluation_summary(args, policies, selection, device) | common)
    print(f"Wrote {path}", flush=True)
    if not args.skip_diversity:
        path = args.output_dir / "pilot_diversity_diag.json"
        _write_json(path, _diversity(args, policies, device) | common)
        print(f"Wrote {path}", flush=True)
    if not args.skip_timing:
        path = args.output_dir / "pilot_timing_profile.json"
        _write_json(path, _timing_profile(args, policies, device) | common)
        print(f"Wrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
