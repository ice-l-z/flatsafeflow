"""Episode evaluation, aggregate metrics, and paired significance testing."""
from __future__ import annotations

from collections.abc import Sequence
import math
import time

import numpy as np
from scipy.stats import ttest_rel, wilcoxon

from flatsafeflow.env import PyBulletQuadEnv, generate_scenario

from .base import BasePlanner


def _finite_or_none(value):
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _mean_or_none(values):
    clean = [v for v in (_finite_or_none(x) for x in values) if v is not None]
    return float(np.mean(clean)) if clean else None


def _max_or_none(values):
    clean = [v for v in (_finite_or_none(x) for x in values) if v is not None]
    return float(np.max(clean)) if clean else None


def run_episode(env: PyBulletQuadEnv, planner: BasePlanner, *, seed: int | None = None,
                record_trace: bool = False, draw_debug: bool = False,
                max_steps: int | None = None) -> dict:
    obs, _ = env.reset(seed=seed)
    planner.reset()
    telemetry = dict(env.telemetry)
    plan_times_ms: list[float] = []
    e2e_times_ms: list[float] = []
    feasible_flags: list[bool] = []
    trace = []
    bool_metric_keys = (
        "solver_feasible_ratio", "continuous_envelope_ratio",
        "continuous_clearance_ratio", "continuous_hocbf_ratio",
        "exec_geom_cert_ratio", "exec_hocbf_cert_ratio",
        "full_geom_cert_ratio", "full_hocbf_cert_ratio",
        "exec_cert_ratio", "full_cert_ratio", "fallback_ratio",
        "certified_reuse_ratio", "certified_braking_ratio",
        "uncertified_braking_ratio", "braking_ratio",
    )
    opt_metric_keys = (
        "ode_time_ms", "cert_time_ms", "select_time_ms",
        "proj_delta_l2", "proj_delta_W", "proj_terminal_drift_m",
        "proj_snap_energy", "raw_snap_energy",
        "braking_snap_energy", "pairwise_div_raw_m", "eff_candidates_raw",
        "distinct_detour_classes_raw",
    )
    metric_values: dict[str, list] = {k: [] for k in (*bool_metric_keys, *opt_metric_keys)}
    cert_failure_counts: dict[str, int] = {}
    used_backend_counts: dict[str, int] = {}
    obs_dropped_vals: list[float] = []
    tracking_err_steps: list[float] = []
    nfe_values: list[float] = []
    generated_values: list[float] = []
    attempted_values: list[float] = []
    cand_valid_attempted: list[float | None] = []
    cand_cert_coverage: list[float | None] = []
    cand_valid_total: list[float | None] = []
    replan_jerk_jumps: list[float] = []
    stall_steps = 0
    fb_streak = 0
    fb_max_streak = 0
    prev_traj_fn = None

    initial_distance = float(np.linalg.norm(env.get_state().p - env.scenario.goal_pos))
    step = 0
    while not env.done and (max_steps is None or step < max_steps):
        state = env.get_state()
        t_now = float(env.time)
        if float(np.linalg.norm(state.v)) < 0.15 and float(np.linalg.norm(state.p - env.scenario.goal_pos)) > 1.5:
            stall_steps += 1
        # Unified external wall-clock timer covering perception fetch + planning + fallback.
        e2e_start = time.perf_counter()
        local_obs = env.get_local_obstacles(state)
        res = planner.plan(
            obs, state, local_obs, env.scenario.goal_pos, t_now,
            arena_bounds=(env.scenario.arena_min, env.scenario.arena_max))
        e2e_ms = (time.perf_counter() - e2e_start) * 1000.0
        e2e_times_ms.append(float(e2e_ms))
        plan_times_ms.append(float(res.plan_time_ms))
        feasible_flags.append(bool(res.feasible))

        if prev_traj_fn is not None:
            try:
                prev_eval = prev_traj_fn(t_now)
                terr = float(np.linalg.norm(state.p - np.asarray(prev_eval[0], dtype=np.float64)))
                if math.isfinite(terr):
                    tracking_err_steps.append(terr)
                j_old = np.asarray(prev_eval[3], dtype=np.float64)
                j_new = np.asarray(res.traj_fn(t_now)[3], dtype=np.float64)
                jj = float(np.linalg.norm(j_new - j_old))
                if math.isfinite(jj):
                    replan_jerk_jumps.append(jj)
            except Exception:
                pass
        prev_traj_fn = res.traj_fn

        extra = res.extra or {}
        if extra.get("used_backend") is not None:
            bk_name = str(extra["used_backend"])
            used_backend_counts[bk_name] = used_backend_counts.get(bk_name, 0) + 1
        nd = _finite_or_none(extra.get("n_obstacles_dropped", None))
        if nd is not None:
            obs_dropped_vals.append(nd)
        cert = extra.get("certificate", {})
        fb = bool(extra.get("fallback", False))
        fb_kind = str(extra.get("fallback_kind", "none" if not fb else "unknown"))
        if fb:
            fb_streak += 1
            fb_max_streak = max(fb_max_streak, fb_streak)
        else:
            fb_streak = 0

        flags = {
            "solver_feasible_ratio": extra.get("solver_feasible", cert.get("solver_feasible", res.feasible)),
            "continuous_envelope_ratio": extra.get("continuous_envelope", cert.get("continuous_envelope", False)),
            "continuous_clearance_ratio": extra.get("continuous_clearance", cert.get("continuous_clearance", False)),
            "continuous_hocbf_ratio": extra.get("continuous_hocbf", cert.get("continuous_hocbf", False)),
            "exec_geom_cert_ratio": extra.get("exec_geom_certified", cert.get("exec_geom_certified", False)),
            "exec_hocbf_cert_ratio": extra.get("exec_hocbf_certified", cert.get("exec_hocbf_certified", False)),
            "full_geom_cert_ratio": extra.get("full_geom_certified", cert.get("full_geom_certified", False)),
            "full_hocbf_cert_ratio": extra.get("full_hocbf_certified", cert.get("full_hocbf_certified", False)),
            "exec_cert_ratio": extra.get("exec_horizon_certified", cert.get("exec_horizon_certified", False)),
            "full_cert_ratio": extra.get("full_horizon_certified", cert.get("full_horizon_certified", False)),
            "fallback_ratio": fb,
            "certified_reuse_ratio": fb_kind == "certified_reuse",
            "certified_braking_ratio": fb_kind == "certified_braking",
            "uncertified_braking_ratio": fb_kind == "uncertified_emergency_braking",
            "braking_ratio": fb_kind in ("certified_braking", "uncertified_emergency_braking", "braking"),
        }
        for key, value in flags.items():
            if value is None:
                metric_values[key].append(None)
            else:
                metric_values[key].append(float(bool(value)))

        for key in opt_metric_keys:
            raw_val = extra[key] if key in extra else cert.get(key, None)
            metric_values[key].append(_finite_or_none(raw_val))

        failures = extra.get("certificate_failures", cert.get("certificate_failures", []))
        if isinstance(failures, str):
            failures = [failures]
        for failure in failures:
            prefix = str(failure).split("[")[0]
            cert_failure_counts[prefix] = cert_failure_counts.get(prefix, 0) + 1

        n_gen = _finite_or_none(extra.get("n_generated", extra.get("n_candidates", None)))
        n_att = _finite_or_none(extra.get("n_certified_attempted", None))
        n_feas = _finite_or_none(extra.get("n_feasible", None))
        nfe_values.append(float(extra.get("n_nfe", 0)))
        generated_values.append(float(n_gen) if n_gen is not None else 0.0)
        attempted_values.append(float(n_att) if n_att is not None else 0.0)
        cand_valid_attempted.append(
            (n_feas / n_att) if (n_feas is not None and n_att is not None and n_att > 0.0) else None)
        cand_cert_coverage.append(
            (n_att / n_gen) if (n_att is not None and n_gen is not None and n_gen > 0.0) else None)
        cand_valid_total.append(
            (n_feas / n_gen) if (n_feas is not None and n_gen is not None and n_gen > 0.0) else None)

        if draw_debug:
            env.draw_debug_trajectories(res.candidates_world, res.selected_world)
        if record_trace:
            local_clearance = min((float(np.linalg.norm(state.p - o.position(0.0))
                                         - o.inflated_radius(0.0, env.drone_radius, 0.0))
                                   for o in local_obs), default=float("inf"))
            trace.append({
                "t": t_now, "pos": np.asarray(state.p).copy(),
                "vel": np.asarray(state.v).copy(), "f_rot": np.asarray(env.f_rot).copy(),
                "min_clearance_now": local_clearance,
                "plan_time_ms": float(res.plan_time_ms),
                "e2e_plan_ms": float(e2e_ms),
                "selected_world": np.asarray(res.selected_world).copy(),
                "candidates_world": [np.asarray(p).copy() for p in res.candidates_world],
            })
        obs, _, terminated, truncated_env, telemetry = env.step_trajectory(
            res.traj_fn, duration=env.control_dt)
        step += 1

    times = np.asarray(plan_times_ms, dtype=np.float64)
    e2e = np.asarray(e2e_times_ms, dtype=np.float64)
    pct = np.percentile(times, [50, 95, 99]) if len(times) else np.zeros(3)
    pct_e2e = np.percentile(e2e, [50, 95, 99]) if len(e2e) else np.zeros(3)
    result = dict(telemetry)
    final_distance = float(np.linalg.norm(env.get_state().p - env.scenario.goal_pos))
    success = bool(telemetry.get("success", False))
    collided = bool(telemetry.get("collided", False))
    timed_out = bool(telemetry.get("timed_out", False))
    truncated = bool((not env.done) and (max_steps is not None and step >= max_steps))

    # Mutually exclusive, exhaustive outcome classification.
    if success:
        outcome = "success"
    elif collided:
        outcome = "collision"
    elif timed_out:
        outcome = "timeout"
    elif truncated:
        outcome = "truncated"
    else:
        outcome = "unknown"

    paired_snap = [
        p for p in metric_values["proj_snap_energy"] if p is not None
    ]
    if not paired_snap:
        paired_snap = [r for r in metric_values["raw_snap_energy"] if r is not None]

    clean_tdrift = [v for v in (_finite_or_none(x) for x in metric_values["proj_terminal_drift_m"]) if v is not None]
    result.update({
        "tier": env.scenario.tier,
        "seed": int(env.scenario.seed if seed is None else seed),
        "planner": planner.name,
        "n_steps": step,
        "outcome": outcome,
        "truncated": truncated,
        "deadlock": bool((timed_out or truncated) and not success and not collided and (stall_steps / max(step, 1) >= 0.3)),
        "stall_ratio": float(stall_steps / max(step, 1)) if step else 0.0,
        "fallback_max_streak": int(fb_max_streak),
        "mean_plan_ms": float(np.mean(times)) if len(times) else 0.0,
        "p50_plan_ms": float(pct[0]),
        "p95_plan_ms": float(pct[1]),
        "p99_plan_ms": float(pct[2]),
        "over_50ms_ratio": float(np.mean(times > 50.0)) if len(times) else 0.0,
        "mean_e2e_plan_ms": float(np.mean(e2e)) if len(e2e) else 0.0,
        "p50_e2e_plan_ms": float(pct_e2e[0]),
        "p95_e2e_plan_ms": float(pct_e2e[1]),
        "p99_e2e_plan_ms": float(pct_e2e[2]),
        "over_50ms_e2e_ratio": float(np.mean(e2e > 50.0)) if len(e2e) else 0.0,
        "feasible_ratio": float(np.mean(feasible_flags)) if feasible_flags else 0.0,
        "progress_ratio": float(np.clip((initial_distance - final_distance)
                                        / max(initial_distance, 1e-6), -1.0, 1.0)),
        **{key: _mean_or_none(values) for key, values in metric_values.items()},
        "mean_ode_ms": _mean_or_none(metric_values["ode_time_ms"]),
        "mean_cert_ms": _mean_or_none(metric_values["cert_time_ms"]),
        "mean_select_ms": _mean_or_none(metric_values["select_time_ms"]),
        "mean_proj_delta_l2": _mean_or_none(metric_values["proj_delta_l2"]),
        "mean_proj_delta_W": _mean_or_none(metric_values["proj_delta_W"]),
        "mean_proj_terminal_drift_m": float(np.mean(clean_tdrift)) if clean_tdrift else None,
        "p95_proj_terminal_drift_m": float(np.percentile(clean_tdrift, 95)) if clean_tdrift else None,
        "max_proj_terminal_drift_m": float(np.max(clean_tdrift)) if clean_tdrift else None,
        "p95_tracking_err": float(np.percentile(tracking_err_steps, 95)) if tracking_err_steps else None,
        "p99_tracking_err": float(np.percentile(tracking_err_steps, 99)) if tracking_err_steps else None,
        "used_backend_counts": used_backend_counts,
        "mean_n_obstacles_dropped": float(np.mean(obs_dropped_vals)) if obs_dropped_vals else None,
        "max_n_obstacles_dropped": float(np.max(obs_dropped_vals)) if obs_dropped_vals else None,
        "mean_snap_energy": _mean_or_none(paired_snap),
        "candidate_valid_ratio_attempted": _mean_or_none(cand_valid_attempted),
        "candidate_cert_coverage": _mean_or_none(cand_cert_coverage),
        "candidate_valid_ratio_total": _mean_or_none(cand_valid_total),
        "candidate_valid_ratio": _mean_or_none(cand_valid_attempted),
        "replan_jerk_jump_mean": _mean_or_none(replan_jerk_jumps),
        "replan_jerk_jump_max": _max_or_none(replan_jerk_jumps),
        "mean_pairwise_div_raw_m": _mean_or_none(metric_values["pairwise_div_raw_m"]),
        "mean_eff_candidates_raw": _mean_or_none(metric_values["eff_candidates_raw"]),
        "mean_detour_classes_raw": _mean_or_none(metric_values["distinct_detour_classes_raw"]),
        "cert_failure_counts": cert_failure_counts,
        "n_nfe_per_plan": nfe_values,
        "n_generated_per_plan": generated_values,
        "n_certified_per_plan": attempted_values,
    })
    if record_trace:
        result["trace"] = trace
    return result


def evaluate_suite(planner_factory, tiers, seeds, env_kwargs=None, record_trace=False,
                   max_steps=None) -> list[dict]:
    env_kwargs = dict(env_kwargs or {})
    episodes = []
    for tier in tiers:
        for seed in seeds:
            scenario = generate_scenario(tier, seed)
            env = PyBulletQuadEnv(scenario, **env_kwargs)
            try:
                planner = planner_factory()
                episodes.append(run_episode(env, planner, seed=seed,
                                            record_trace=record_trace,
                                            max_steps=max_steps))
            finally:
                env.close()
    return episodes


def _mean_std(values):
    clean = [v for v in (_finite_or_none(x) for x in values) if v is not None]
    if not clean:
        return {"mean": None, "std": None, "n_valid": 0}
    arr = np.asarray(clean, dtype=np.float64)
    return {"mean": float(np.mean(arr)), "std": float(np.std(arr)), "n_valid": int(len(arr))}


def summarize_results(episodes: Sequence[dict]) -> dict:
    episodes = list(episodes)
    n_episodes = len(episodes)
    metrics = (
        "spl", "min_clearance", "path_length", "mean_speed", "peak_jerk",
        "peak_reference_jerk", "replan_jerk_jump_mean", "replan_jerk_jump_max",
        "rotor_sat_ratio", "mean_tracking_err", "p95_tracking_err", "p99_tracking_err",
        "elapsed_time",
        "mean_plan_ms", "p50_plan_ms", "p95_plan_ms", "p99_plan_ms", "over_50ms_ratio",
        "mean_e2e_plan_ms", "p50_e2e_plan_ms", "p95_e2e_plan_ms", "p99_e2e_plan_ms",
        "over_50ms_e2e_ratio", "feasible_ratio", "progress_ratio", "stall_ratio",
        "solver_feasible_ratio", "continuous_envelope_ratio",
        "continuous_clearance_ratio", "continuous_hocbf_ratio",
        "exec_geom_cert_ratio", "exec_hocbf_cert_ratio",
        "full_geom_cert_ratio", "full_hocbf_cert_ratio",
        "exec_cert_ratio", "full_cert_ratio", "fallback_ratio",
        "certified_reuse_ratio", "certified_braking_ratio",
        "uncertified_braking_ratio", "braking_ratio", "fallback_max_streak",
        "mean_ode_ms", "mean_cert_ms", "mean_select_ms",
        "mean_proj_delta_l2", "mean_proj_delta_W",
        "mean_proj_terminal_drift_m", "p95_proj_terminal_drift_m", "max_proj_terminal_drift_m",
        "mean_n_obstacles_dropped", "max_n_obstacles_dropped",
        "mean_snap_energy",
        "raw_snap_energy", "proj_snap_energy", "braking_snap_energy",
        "candidate_valid_ratio", "candidate_valid_ratio_attempted",
        "candidate_cert_coverage", "candidate_valid_ratio_total",
        "mean_pairwise_div_raw_m", "mean_eff_candidates_raw", "mean_detour_classes_raw",
    )
    failure_counts: dict[str, int] = {}
    backend_counts: dict[str, int] = {}
    for episode in episodes:
        # Use distinct variable name ``fail_cnt`` so ``n_episodes`` is NEVER overwritten!
        for prefix, fail_cnt in episode.get("cert_failure_counts", {}).items():
            failure_counts[prefix] = failure_counts.get(prefix, 0) + int(fail_cnt)
        for bk_name, bk_cnt in episode.get("used_backend_counts", {}).items():
            backend_counts[bk_name] = backend_counts.get(bk_name, 0) + int(bk_cnt)
    return {
        "n_episodes": n_episodes,
        "success_rate": float(np.mean([bool(e["success"]) for e in episodes])) if n_episodes else 0.0,
        "collision_rate": float(np.mean([bool(e["collided"]) for e in episodes])) if n_episodes else 0.0,
        "timeout_rate": float(np.mean([bool(e.get("timed_out", False)) for e in episodes])) if n_episodes else 0.0,
        "truncated_rate": float(np.mean([bool(e.get("truncated", False)) for e in episodes])) if n_episodes else 0.0,
        "deadlock_rate": float(np.mean([bool(e.get("deadlock", False)) for e in episodes])) if n_episodes else 0.0,
        **{metric: _mean_std([e.get(metric, None) for e in episodes]) for metric in metrics},
        "cert_failure_counts": failure_counts,
        "used_backend_counts": backend_counts,
        "n_nfe_per_plan": [value for e in episodes for value in e.get("n_nfe_per_plan", [])],
        "n_generated_per_plan": [value for e in episodes for value in e.get("n_generated_per_plan", [])],
        "n_certified_per_plan": [value for e in episodes for value in e.get("n_certified_per_plan", [])],
    }


def paired_significance_test(ours_values, baseline_values) -> dict:
    ours = np.asarray(ours_values, dtype=np.float64)
    baseline = np.asarray(baseline_values, dtype=np.float64)
    if ours.shape != baseline.shape or ours.ndim != 1:
        raise ValueError("values must be one-dimensional arrays of equal shape")
    if len(ours) < 2 or np.allclose(ours - baseline, 0.0, rtol=0.0, atol=1e-15):
        return {"p_value": 1.0, "wilcoxon_p": 1.0, "ttest_p": 1.0,
                "mean_diff": float(np.mean(ours - baseline)) if len(ours) else 0.0,
                "n": len(ours), "statistic": 0.0}
    wilcoxon_result = wilcoxon(ours, baseline)
    ttest_result = ttest_rel(ours, baseline)
    wilcoxon_p = float(wilcoxon_result.pvalue)
    ttest_p = float(ttest_result.pvalue)
    if not np.isfinite(wilcoxon_p):
        wilcoxon_p = 1.0
    if not np.isfinite(ttest_p):
        ttest_p = 1.0
    return {"p_value": wilcoxon_p, "wilcoxon_p": wilcoxon_p,
            "ttest_p": ttest_p, "mean_diff": float(np.mean(ours - baseline)),
            "statistic": float(wilcoxon_result.statistic),
            "n": len(ours)}
