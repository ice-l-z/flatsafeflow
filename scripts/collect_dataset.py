"""Collect paired expert demonstrations from the three non-OOD benchmark tiers.

Run from the project root with the flatsafeflow conda environment on PATH:
    python -B scripts/collect_dataset.py --smoke
"""
from __future__ import annotations

import os

# These must be set before importing numpy, scipy, pybullet, or torch.
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import multiprocessing
from pathlib import Path
import sys
import time

# Native conda DLL search path (Windows), before any compiled dependency import.
if os.name == "nt":
    _library_bin = Path(sys.executable).parent / "Library" / "bin"
    if _library_bin.is_dir():
        os.add_dll_directory(str(_library_bin))

import numpy as np

from flatsafeflow.env.pybullet_quad_env import PyBulletQuadEnv
from flatsafeflow.env.scenarios import assert_seed_split, generate_scenario
from flatsafeflow.expert.multihomotopy_expert import MultiHomotopyExpert


TIERS = ("T1_StaticClutter", "T2_DynamicCrossing", "T4_NarrowDynamicSlalom")
TIER_IDS = {tier: i for i, tier in enumerate(TIERS)}
PERCEPTION_CONFIG = {
    "sense_range": 9.0,
    "latency_ms": 30.0,
    "sigma_p": 0.04,
    "sigma_v": 0.18,
    "add_noise": True,
}
ARRAY_DTYPES = {
    "ego_state": np.float32,
    "obs_tokens": np.float32,
    "z_expert": np.float32,
    "waypoints_expert": np.float32,
    "tier_id": np.int32,
    "seed": np.int32,
    "t": np.float32,
    "clearance": np.float32,
}
ARRAY_SHAPES = {
    "ego_state": (16,),
    "obs_tokens": (10, 9),
    "z_expert": (5, 3),
    "waypoints_expert": (5, 3),
    "tier_id": (),
    "seed": (),
    "t": (),
    "clearance": (),
}


def _collect_one_episode(args):
    """Collect one episode; return samples only when it completes safely."""
    tier, tier_id, seed, split, max_steps = args
    assert_seed_split(seed, split)
    env = None
    samples = []
    steps = 0
    try:
        scenario = generate_scenario(tier, seed)
        env = PyBulletQuadEnv(scenario, gui=False, **PERCEPTION_CONFIG)
        expert = MultiHomotopyExpert()
        obs, _ = env.reset(seed=seed)
        telemetry = dict(env.telemetry)
        while not env.done and steps < max_steps:
            ego_state, obs_tokens = obs
            plan = expert.plan(obs, env, env.time)
            arrays = (ego_state, obs_tokens, plan.z_expert, plan.waypoints_expert)
            if (plan.feasible and not plan.info.get("fallback", False)
                    and all(np.all(np.isfinite(a)) for a in arrays)):
                clearance = float(plan.info.get("clearance", telemetry["min_clearance"]))
                if math.isfinite(clearance):
                    samples.append({
                        "ego_state": np.asarray(ego_state, dtype=np.float32),
                        "obs_tokens": np.asarray(obs_tokens, dtype=np.float32),
                        "z_expert": np.asarray(plan.z_expert, dtype=np.float32),
                        "waypoints_expert": np.asarray(plan.waypoints_expert, dtype=np.float32),
                        "tier_id": np.int32(tier_id),
                        "seed": np.int32(seed),
                        "t": np.float32(env.time),
                        "clearance": np.float32(clearance),
                    })
            obs, _, _, _, telemetry = env.step_trajectory(
                plan.traj_fn, duration=env.control_dt)
            steps += 1
    finally:
        if env is not None:
            env.close()

    success = bool(telemetry["success"])
    collided = bool(telemetry["collided"])
    summary = {
        "tier": tier,
        "tier_id": int(tier_id),
        "seed": int(seed),
        "split": split,
        "success": success,
        "collided": collided,
        "timed_out": bool(telemetry.get("timed_out", False)),
        "min_clearance": float(telemetry["min_clearance"]),
        "peak_jerk": float(telemetry["peak_jerk"]),
        "peak_reference_jerk": float(telemetry["peak_reference_jerk"]),
        "mean_speed": float(telemetry["mean_speed"]),
        "steps": steps,
        "samples_kept": len(samples) if success and not collided else 0,
    }
    return (samples if success and not collided else []), summary


def _build_jobs(split, per_tier, max_steps):
    base = {"train": 0, "val": 5000}[split]
    jobs = []
    ranges = {}
    for i, tier in enumerate(TIERS):
        start = base + i * 1000
        end = start + per_tier
        if per_tier < 1 or end > base + 3000:
            raise ValueError(f"{split} per-tier count must be in [1, 1000]")
        ranges[tier] = {"start": start, "stop": end, "count": per_tier}
        for seed in range(start, end):
            assert_seed_split(seed, split)
            jobs.append((tier, TIER_IDS[tier], seed, split, max_steps))
    return jobs, ranges


def _mean(values):
    values = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.mean(values)) if values else None


def _episode_stats(episodes):
    n = len(episodes)
    succeeded = sum(e["success"] for e in episodes)
    collided = sum(e["collided"] for e in episodes)
    timed_out = sum(e["timed_out"] for e in episodes)
    return {
        "attempted": n,
        "succeeded": succeeded,
        "collided": collided,
        "timed_out": timed_out,
        "success_rate": succeeded / n if n else None,
        "collision_rate": collided / n if n else None,
        "mean_min_clearance": _mean(e["min_clearance"] for e in episodes),
        "mean_peak_jerk": _mean(e["peak_jerk"] for e in episodes),
        "mean_peak_reference_jerk": _mean(e["peak_reference_jerk"] for e in episodes),
        "mean_speed": _mean(e["mean_speed"] for e in episodes),
        "samples_kept": sum(e["samples_kept"] for e in episodes),
    }


def _distribution_stats(array):
    array = np.asarray(array)
    if array.size == 0:
        return {"count": 0, "mean": None, "std": None, "min": None, "max": None}
    return {
        "count": int(array.size),
        "mean": float(np.mean(array)),
        "std": float(np.std(array)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
    }


def _sample_stats(arrays):
    terminal = arrays["waypoints_expert"][:, -1, :]
    sensed = np.any(arrays["obs_tokens"][..., 8] > 0.5, axis=1)
    n = len(terminal)
    return {
        "total_samples": n,
        "action_distribution": {
            "z_expert": _distribution_stats(arrays["z_expert"]),
            "waypoints_expert": _distribution_stats(arrays["waypoints_expert"]),
        },
        "fraction_with_sensed_obstacle": float(np.mean(sensed)) if n else None,
        "maneuver_diversity": {
            "left": float(np.mean(terminal[:, 1] > 0.35)) if n else None,
            "right": float(np.mean(terminal[:, 1] < -0.35)) if n else None,
            "climb": float(np.mean(terminal[:, 2] > 0.25)) if n else None,
            "descend": float(np.mean(terminal[:, 2] < -0.25)) if n else None,
        },
    }


def _stack_samples(samples):
    arrays = {}
    for name, dtype in ARRAY_DTYPES.items():
        if samples:
            arrays[name] = np.stack([s[name] for s in samples]).astype(dtype, copy=False)
        else:
            arrays[name] = np.empty((0, *ARRAY_SHAPES[name]), dtype=dtype)
    for name in ARRAY_DTYPES:
        expected = (len(samples), *ARRAY_SHAPES[name])
        if arrays[name].shape != expected or arrays[name].dtype != ARRAY_DTYPES[name]:
            raise RuntimeError(f"invalid saved array {name}: {arrays[name].shape} {arrays[name].dtype}")
        if not np.all(np.isfinite(arrays[name])):
            raise RuntimeError(f"non-finite values in {name}")
    return arrays


def _collect_split(split, per_tier, workers, max_steps, output_path):
    jobs, ranges = _build_jobs(split, per_tier, max_steps)
    samples = []
    episodes = []
    started = time.perf_counter()
    if workers == 1:
        results = map(_collect_one_episode, jobs)
        for episode_samples, summary in results:
            samples.extend(episode_samples)
            episodes.append(summary)
            print(f"[{split}] {len(episodes)}/{len(jobs)} episodes", flush=True)
    else:
        # spawn is required for native Windows/PyBullet worker processes.
        with ProcessPoolExecutor(max_workers=workers,
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(_collect_one_episode, job) for job in jobs]
            for future in as_completed(futures):
                episode_samples, summary = future.result()
                samples.extend(episode_samples)
                episodes.append(summary)
                print(f"[{split}] {len(episodes)}/{len(jobs)} episodes", flush=True)
    elapsed = time.perf_counter() - started
    # Stable episode/sample order independent of worker completion order.
    order = {job[2]: i for i, job in enumerate(jobs)}
    episodes.sort(key=lambda e: order[e["seed"]])
    samples.sort(key=lambda s: (int(s["seed"]), float(s["t"])))
    arrays = _stack_samples(samples)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, **arrays)
    per_tier_stats = {
        tier: _episode_stats([e for e in episodes if e["tier"] == tier]) for tier in TIERS
    }
    return {
        "seed_ranges": ranges,
        "wall_clock_seconds": elapsed,
        "episodes": _episode_stats(episodes),
        "per_tier": per_tier_stats,
        **_sample_stats(arrays),
    }, episodes


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-per-tier", type=int, default=None)
    parser.add_argument("--val-per-tier", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--stats-path", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.smoke:
        args.train_per_tier = args.train_per_tier if args.train_per_tier is not None else 2
        args.val_per_tier = args.val_per_tier if args.val_per_tier is not None else 1
        args.workers = args.workers if args.workers is not None else 2
        args.output_dir = args.output_dir or Path("data")
        args.stats_path = args.stats_path or Path("results/smoke_dataset_stats.json")
    else:
        args.train_per_tier = args.train_per_tier if args.train_per_tier is not None else 80
        args.val_per_tier = args.val_per_tier if args.val_per_tier is not None else 15
        args.workers = args.workers if args.workers is not None else 10
        args.output_dir = args.output_dir or Path("data")
        args.stats_path = args.stats_path or Path("results/dataset_stats.json")
    if args.workers < 1 or args.max_steps < 1:
        parser.error("--workers and --max-steps must be positive")
    _build_jobs("train", args.train_per_tier, args.max_steps)
    _build_jobs("val", args.val_per_tier, args.max_steps)
    if args.smoke:
        args.train_path = args.output_dir / "smoke_train.npz"
        args.val_path = args.output_dir / "smoke_val.npz"
    else:
        args.train_path = args.output_dir / "train_dataset.npz"
        args.val_path = args.output_dir / "val_dataset.npz"
    return args


def main(argv=None):
    args = _parse_args(argv)
    config = {
        "train_per_tier": args.train_per_tier,
        "val_per_tier": args.val_per_tier,
        "workers": args.workers,
        "max_steps": args.max_steps,
        "output_dir": str(args.output_dir),
        "stats_path": str(args.stats_path),
        "smoke": args.smoke,
        "tiers": list(TIERS),
        "tier_ids": TIER_IDS,
        "perception": PERCEPTION_CONFIG,
        "control_hz": 20,
        "train_path": str(args.train_path),
        "val_path": str(args.val_path),
    }
    stats = {"config": config, "splits": {}}
    total_started = time.perf_counter()
    for split, per_tier, path in (("train", args.train_per_tier, args.train_path),
                                  ("val", args.val_per_tier, args.val_path)):
        split_stats, _ = _collect_split(split, per_tier, args.workers, args.max_steps, path)
        stats["splits"][split] = split_stats
        print(f"[{split}] kept {split_stats['total_samples']} samples -> {path}", flush=True)
    stats["wall_clock_collection_seconds"] = time.perf_counter() - total_started
    args.stats_path.parent.mkdir(parents=True, exist_ok=True)
    args.stats_path.write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.stats_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
