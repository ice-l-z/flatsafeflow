"""Recover exact expert Bernstein anchors into derived NPZ files (read-only on originals)
and diagnose the T4_NarrowDynamicSlalom seed=2041 sampling gap (t=2.65..2.90 s).
"""
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import json
from pathlib import Path
import sys

if os.name == "nt":
    _lib = Path(sys.executable).parent / "Library" / "bin"
    if _lib.is_dir():
        os.add_dll_directory(str(_lib))

import numpy as np

from flatsafeflow.env.pybullet_quad_env import PyBulletQuadEnv
from flatsafeflow.env.scenarios import generate_scenario
from flatsafeflow.expert.multihomotopy_expert import MultiHomotopyExpert
from flatsafeflow.math.bernstein import BernsteinManifold, _basis_derivative


HORIZON = 1.6
WP_TIMES = np.array([0.32, 0.64, 0.96, 1.28, 1.60], dtype=np.float64)
PERCEPTION_CONFIG = {
    "sense_range": 9.0,
    "latency_ms": 30.0,
    "sigma_p": 0.04,
    "sigma_v": 0.18,
    "add_noise": True,
}


def recover_split(src_path: Path, dst_path: Path, manifold: BernsteinManifold) -> dict:
    with np.load(src_path, allow_pickle=False) as d:
        ego = np.array(d["ego_state"], dtype=np.float64)
        z_exp = np.array(d["z_expert"], dtype=np.float64)
        wp_exp = np.array(d["waypoints_expert"], dtype=np.float64)
        seeds = np.array(d["seed"], dtype=np.int32)
        times = np.array(d["t"], dtype=np.float64)
        tier_id = np.array(d["tier_id"], dtype=np.int32)

    B_wp = np.stack([_basis_derivative(7, float(t) / HORIZON, 0) for t in WP_TIMES])  # (5, 8)
    B_anc = B_wp[:, :3]  # (5, 3)
    B_free = B_wp[:, 3:]  # (5, 5)
    pinv_anc = np.linalg.pinv(B_anc)  # (3, 5)

    rhs = wp_exp - np.einsum("ti,nic->ntc", B_free, z_exp)
    C_anc = np.einsum("at,ntc->nac", pinv_anc, rhs)  # (N, 3, 3)

    wp_rec = np.einsum("ta,nac->ntc", B_anc, C_anc) + np.einsum("ti,nic->ntc", B_free, z_exp)
    wp_residual = np.max(np.abs(wp_rec - wp_exp), axis=(1, 2))

    # Extract anchored initial derivatives in ego-yaw frame
    p0_rec = C_anc[:, 0, :]
    v0_rec = (7.0 / HORIZON) * (C_anc[:, 1, :] - C_anc[:, 0, :])
    a0_rec = (42.0 / (HORIZON * HORIZON)) * (C_anc[:, 2, :] - 2.0 * C_anc[:, 1, :] + C_anc[:, 0, :])

    # Full physical snap energy using exact Gauss-Legendre quadrature
    C_full = np.concatenate([C_anc, z_exp], axis=1)  # (N, 8, 3)
    snap_nodes = np.einsum("qi,nic->nqc", manifold._quad_B, C_full)
    quad_w = 0.5 * HORIZON * manifold._quad_weights
    full_snap = np.einsum("q,nqc->n", quad_w, snap_nodes * snap_nodes)

    # Free-only proxy for comparison
    free_flat = z_exp.reshape(len(z_exp), 15)
    free_snap_proxy = np.einsum("ni,ij,nj->n", free_flat, manifold._Q_zz_exact, free_flat)

    # ego_state layout: [rel_goal(3), goal_dir(3), dist(1), v_ego(3), a_ego(3), g_body(3)]
    v_obs = ego[:, 7:10]
    a_obs = ego[:, 10:13]
    p0_norm = np.linalg.norm(p0_rec, axis=1)
    dv_norm = np.linalg.norm(v0_rec - v_obs, axis=1)
    da_norm = np.linalg.norm(a0_rec - a_obs, axis=1)

    # Check direct reconstruction using observed state (0, v_obs, a_obs)
    C_obs = np.stack([
        np.zeros_like(v_obs),
        (HORIZON / 7.0) * v_obs,
        (2.0 * HORIZON / 7.0) * v_obs + (HORIZON * HORIZON / 42.0) * a_obs,
    ], axis=1)
    wp_obs_rec = np.einsum("ta,nac->ntc", B_anc, C_obs) + np.einsum("ti,nic->ntc", B_free, z_exp)
    err_032_obs = np.linalg.norm(wp_obs_rec[:, 0, :] - wp_exp[:, 0, :], axis=1)

    # Adjacent-frame time gaps across episodes
    gap_records = []
    for s in np.unique(seeds):
        mask = seeds == s
        ts = times[mask]
        dt = np.diff(ts)
        for idx in np.where(dt > 0.06)[0]:
            gap_records.append({
                "seed": int(s),
                "tier_id": int(tier_id[mask][0]),
                "t_before": float(ts[idx]),
                "t_after": float(ts[idx + 1]),
                "dt_gap": float(dt[idx]),
                "skipped_frames_est": int(round(dt[idx] / 0.05)) - 1,
            })

    # Save derived NPZ (never modifies original!)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        dst_path,
        C_anchor=C_anc.astype(np.float64),
        p0_rec=p0_rec.astype(np.float64),
        v0_rec=v0_rec.astype(np.float64),
        a0_rec=a0_rec.astype(np.float64),
        wp_max_residual=wp_residual.astype(np.float64),
        full_snap_energy=full_snap.astype(np.float64),
        free_snap_proxy=free_snap_proxy.astype(np.float64),
        seed=seeds,
        t=times.astype(np.float32),
        tier_id=tier_id,
    )

    def stats(x):
        return {
            "mean": float(np.mean(x)),
            "median": float(np.median(x)),
            "p95": float(np.percentile(x, 95)),
            "max": float(np.max(x)),
        }

    return {
        "source": str(src_path),
        "derived_output": str(dst_path),
        "n_samples": int(len(seeds)),
        "n_episodes": int(len(np.unique(seeds))),
        "wp_reconstruction_max_residual_m": stats(wp_residual),
        "obs_anchor_032s_err_m": stats(err_032_obs),
        "recovered_vs_obs_offsets": {
            "p0_norm_m": stats(p0_norm),
            "dv_norm_mps": stats(dv_norm),
            "da_norm_mps2": stats(da_norm),
        },
        "full_snap_energy": stats(full_snap),
        "free_snap_proxy_NOT_physical": stats(free_snap_proxy),
        "time_gaps_gt_0p06s": gap_records,
    }


def replay_seed_2041() -> dict:
    tier = "T4_NarrowDynamicSlalom"
    seed = 2041
    scenario = generate_scenario(tier, seed)
    env = PyBulletQuadEnv(scenario, gui=False, **PERCEPTION_CONFIG)
    expert = MultiHomotopyExpert()
    records = []
    skipped = []
    try:
        obs, _ = env.reset(seed=seed)
        step = 0
        while not env.done and step < 600:
            t_now = float(env.time)
            ego_state, obs_tokens = obs
            plan = expert.plan(obs, env, t_now)
            arrays_ok = all(np.all(np.isfinite(a)) for a in (
                ego_state, obs_tokens, plan.z_expert, plan.waypoints_expert))
            kept = bool(plan.feasible and not plan.info.get("fallback", False) and arrays_ok)
            if 2.45 <= t_now <= 3.10 or not kept:
                rec = {
                    "step": int(step),
                    "t": round(t_now, 4),
                    "kept": kept,
                    "feasible": bool(plan.feasible),
                    "fallback": bool(plan.info.get("fallback", False)),
                    "arrays_finite": bool(arrays_ok),
                    "info_keys": sorted(str(k) for k in plan.info.keys()),
                    "clearance": float(plan.info.get("clearance", float("nan")))
                    if np.isfinite(plan.info.get("clearance", float("nan"))) else None,
                    "n_candidates": int(plan.info.get("n_candidates", -1))
                    if "n_candidates" in plan.info else None,
                    "n_feasible": int(plan.info.get("n_feasible", -1))
                    if "n_feasible" in plan.info else None,
                    "fallback_reason": str(plan.info.get("fallback_reason", plan.info.get("reason", ""))),
                    "speed_mps": float(np.linalg.norm(env.get_state().v)),
                    "min_clearance_env": float(env.telemetry.get("min_clearance", float("nan"))),
                }
                if not kept:
                    skipped.append(rec)
                if 2.45 <= t_now <= 3.10:
                    records.append(rec)
            obs, _, _, _, telemetry = env.step_trajectory(plan.traj_fn, duration=env.control_dt)
            step += 1
        return {
            "tier": tier,
            "seed": seed,
            "success": bool(telemetry["success"]),
            "collided": bool(telemetry["collided"]),
            "total_steps": int(step),
            "total_skipped": int(len(skipped)),
            "skipped_steps": skipped,
            "window_2p45_to_3p10": records,
        }
    finally:
        env.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--report-path", type=Path, required=True)
    args = parser.parse_args()

    manifold = BernsteinManifold(horizon=HORIZON, n_eval=41)
    report = {
        "train": recover_split(
            args.data_dir / "train_dataset.npz",
            args.out_dir / "train_anchors_recovered.npz",
            manifold,
        ),
        "val": recover_split(
            args.data_dir / "val_dataset.npz",
            args.out_dir / "val_anchors_recovered.npz",
            manifold,
        ),
        "seed_2041_replay": replay_seed_2041(),
    }
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.report_path}")
    print(f"  train max wp residual: {report['train']['wp_reconstruction_max_residual_m']['max']:.3e} m")
    print(f"  val   max wp residual: {report['val']['wp_reconstruction_max_residual_m']['max']:.3e} m")
    print(f"  train gaps > 0.06s: {len(report['train']['time_gaps_gt_0p06s'])}")
    print(f"  val   gaps > 0.06s: {len(report['val']['time_gaps_gt_0p06s'])}")
    print(f"  seed=2041 replay total_skipped={report['seed_2041_replay']['total_skipped']}")
    for r in report["seed_2041_replay"]["skipped_steps"]:
        print(f"    t={r['t']:.2f}s feasible={r['feasible']} fallback={r['fallback']} "
              f"reason={r['fallback_reason']!r} n_cand={r['n_candidates']} n_feas={r['n_feasible']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
