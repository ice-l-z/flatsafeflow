"""Local-only planner interface and shared trajectory utilities."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from flatsafeflow.math.bernstein import BernsteinManifold
from flatsafeflow.math.dynamic_hocbf import ObstacleSphere
from flatsafeflow.physics.quadrotor_6dof import ego_yaw_to_world, world_to_ego_yaw


@dataclass
class PlanResult:
    traj_fn: Any
    candidates_world: list[np.ndarray]
    selected_world: np.ndarray
    plan_time_ms: float
    feasible: bool
    extra: dict = field(default_factory=dict)


class BasePlanner(ABC):
    name: str = "base"

    def reset(self):
        self.last_plan: PlanResult | None = None

    @abstractmethod
    def plan(self, obs, state, local_obstacles, goal_pos, t_now,
             arena_bounds=None) -> PlanResult:
        raise NotImplementedError


def stitched_anchor(state, prev_traj_fn, t_now, max_err=0.8, max_acc=6.0):
    """Keep the reference strictly C2. Pass None for an explicit reset."""
    if prev_traj_fn is not None:
        return tuple(np.asarray(x, dtype=np.float64).copy()
                     for x in prev_traj_fn(float(t_now))[:3])
    return (np.asarray(state.p, dtype=np.float64).copy(),
            np.asarray(state.v, dtype=np.float64).copy(), np.zeros(3, dtype=np.float64))


def make_bernstein_traj_fn(manifold, p0, v0, a0, z_world, t_start, yaw_target=0.0):
    p0, v0, a0 = (np.asarray(x, dtype=np.float64).copy() for x in (p0, v0, a0))
    z_world = np.asarray(z_world, dtype=np.float64).copy()

    def traj_fn(t_world):
        local_t = float(np.clip(float(t_world) - float(t_start), 0.0, manifold.horizon))
        p, v, a, j, _ = manifold.evaluate(p0, v0, a0, z_world, local_t)
        return (np.asarray(p, dtype=np.float64), np.asarray(v, dtype=np.float64),
                np.asarray(a, dtype=np.float64), np.asarray(j, dtype=np.float64),
                float(yaw_target), 0.0)

    return traj_fn


def _arena_bounds(arena_bounds, p0, default_margin=0.5):
    if arena_bounds is None:
        center = np.asarray(p0, dtype=np.float64)
        return center - default_margin, center + default_margin
    low, high = arena_bounds
    return np.asarray(low, dtype=np.float64), np.asarray(high, dtype=np.float64)


def make_braking_bernstein(manifold, p0, v0, a0, arena_min, arena_max):
    """Construct a bounded, minimum-snap stopping reference for emergencies."""
    p0, v0, a0 = (np.asarray(x, dtype=np.float64) for x in (p0, v0, a0))
    arena_min, arena_max = np.asarray(arena_min), np.asarray(arena_max)
    stop = p0 + 0.5 * v0 + 0.125 * v0 * manifold.horizon
    # Cancel any outward velocity component at the horizon while remaining inside.
    endpoint = p0 + v0 * manifold.horizon
    endpoint = np.clip(endpoint, arena_min + 0.25, arena_max - 0.25)
    stop = 0.5 * stop + 0.5 * endpoint
    stop = np.clip(stop, arena_min + 0.25, arena_max - 0.25)
    times = np.linspace(0.0, manifold.horizon, 5)
    u = times / manifold.horizon
    blend = u * u * (3.0 - 2.0 * u)
    waypoints = p0[None, :] + blend[:, None] * (stop - p0)[None, :]
    z = manifold.fit_free_control_points(p0, v0, a0, waypoints, times, snap_reg=1e-4)
    # Repeated terminal control points impose exact terminal rest (v(T)=a(T)=0).
    z[-3:] = stop
    return z


def certified_fallback_plan(manifold, projector, p0, v0, a0, obstacles,
                            arena_bounds, t_now, *,
                            prev_bernstein_state=None,
                            include_envelope: bool = True,
                            use_dynamic_hocbf: bool = True,
                            use_inter_sample_margin: bool = True) -> tuple[np.ndarray, bool, str, dict]:
    """P0-4 verified fallback hierarchy:
    1) ``certified_reuse``: re-verify remaining segment of last certified trajectory
       against the latest obstacle set and arena bounds.
    2) ``certified_braking``: verify stopping Bernstein curve against latest obstacles.
    3) ``uncertified_emergency_braking``: return stopping curve with ``feasible=False``.
    """
    from flatsafeflow.math.certificate import verify_detailed

    low, high = _arena_bounds(arena_bounds, p0)
    T = manifold.horizon

    # Step 1: Attempt reuse of previous certified trajectory.
    if prev_bernstein_state is not None:
        t_prev, p_prev, v_prev, a_prev, z_prev = prev_bernstein_state
        t_rem = (float(t_prev) + T) - float(t_now)
        dt_elapsed = float(t_now) - float(t_prev)
        if 0.0 <= dt_elapsed and t_rem >= 0.15:
            # Sample remaining segment and hold terminal stop to form horizon-T curve.
            sample_ts = np.linspace(float(t_now), float(t_prev) + T, 7)
            pts_rem = np.array([
                manifold.evaluate(p_prev, v_prev, a_prev, z_prev,
                                  float(np.clip(ts - float(t_prev), 0.0, T)))[0]
                for ts in sample_ts
            ])
            fit_ts = sample_ts - float(t_now)
            # Keep exact anchor (p0, v0, a0) from stitched_anchor.
            z_reuse = manifold.fit_free_control_points(
                p0, v0, a0, pts_rem[1:], fit_ts[1:], snap_reg=1e-5)
            reuse_cert_T = min(projector.cert_horizon or T, t_rem)
            det_reuse = verify_detailed(
                projector, p0, v0, a0, z_reuse, obstacles,
                include_envelope, use_dynamic_hocbf, use_inter_sample_margin,
                cert_horizon=reuse_cert_T, arena_bounds=(low, high))
            if det_reuse["exec_geom_certified"] and det_reuse["exec_horizon_certified"]:
                return z_reuse, True, "certified_reuse", det_reuse

    # Step 2: Independent verification of braking trajectory.
    z_brake = make_braking_bernstein(manifold, p0, v0, a0, low, high)
    det_brake = verify_detailed(
        projector, p0, v0, a0, z_brake, obstacles,
        include_envelope, use_dynamic_hocbf, use_inter_sample_margin,
        cert_horizon=projector.cert_horizon, arena_bounds=(low, high))
    if det_brake["exec_geom_certified"] and det_brake["exec_horizon_certified"]:
        return z_brake, True, "certified_braking", det_brake

    # Step 3: Uncertified emergency braking — NEVER counted as certified/safe!
    return z_brake, False, "uncertified_emergency_braking", det_brake


def ego_points_to_world(pts_ego, state_p, yaw):
    return np.asarray(state_p)[None, :] + ego_yaw_to_world(np.asarray(pts_ego, dtype=np.float64), yaw)


def world_points_to_ego(pts_world, state_p, yaw):
    return world_to_ego_yaw(np.asarray(pts_world, dtype=np.float64)
                            - np.asarray(state_p)[None, :], yaw)


def obstacles_at_horizon(local_obstacles, t_now=0.0):
    """Measured states already use relative time with built-in sensor age."""
    return list(local_obstacles)


def evaluate_trajectory_cost(manifold, p0, v0, a0, z_world, goal_pos, obstacles,
                             z_ref=None, arena_min=None, arena_max=None,
                             drone_radius=0.20, buffer=0.06, weights=None):
    """Unified local-only smooth cost with finite clearance/limit penalties."""
    w = {"goal": 1.0, "snap": 0.002, "clearance": 8.0, "velocity": 0.05,
         "acceleration": 0.02, "altitude": 10.0, "progress": 0.15,
         "bounds": 20.0, "reference": 0.01}
    if weights:
        w.update(weights)
        if "dev" in weights and "reference" not in weights:
            w["reference"] = weights["dev"]
    times = np.linspace(0.0, manifold.horizon, 33)
    p, v, a, j, _ = manifold.evaluate(p0, v0, a0, z_world, times)
    goal_pos = np.asarray(goal_pos)
    goal_dist = float(np.linalg.norm(p[-1] - goal_pos))
    initial_dist = float(np.linalg.norm(np.asarray(p0) - goal_pos))
    progress = initial_dist - float(np.linalg.norm(p[-1] - goal_pos))
    qz, qzz, q0 = manifold.snap_energy_components(p0, v0, a0, np.asarray(z_world).reshape(15))
    snap = float(np.asarray(z_world).reshape(15) @ qzz @ np.asarray(z_world).reshape(15)
                 + 2.0 * np.asarray(qz).reshape(15) @ np.asarray(z_world).reshape(15) + q0)
    cost = w["goal"] * goal_dist - w["progress"] * progress + w["snap"] * max(snap, 0.0)
    speed2, accel2 = np.sum(v * v, axis=1), np.sum(a * a, axis=1)
    cost += w["velocity"] * float(np.mean(np.maximum(speed2 - 64.0, 0.0)))
    cost += w["acceleration"] * float(np.mean(np.maximum(accel2 - 256.0, 0.0)))
    if arena_min is not None and arena_max is not None:
        low_violation = np.maximum(np.asarray(arena_min) + 0.45 - p, 0.0)
        high_violation = np.maximum(p - (np.asarray(arena_max) - 0.45), 0.0)
        cost += w["bounds"] * float(np.sum(low_violation ** 2 + high_violation ** 2))
        cost += w["altitude"] * float(np.mean(np.maximum(0.55 - p[:, 2], 0.0) ** 2
                                               + np.maximum(p[:, 2] - 5.9, 0.0) ** 2))
    for obstacle in obstacles:
        clearance = np.linalg.norm(p - obstacle.position(times), axis=1)
        radius = obstacle.inflated_radius(times, drone_radius, buffer)
        violation = np.maximum(radius + 0.02 - clearance, 0.0)
        cost += w["clearance"] * float(np.sum(violation ** 2))
    if z_ref is not None:
        diff = np.asarray(z_world, dtype=np.float64).reshape(15) - np.asarray(z_ref, dtype=np.float64).reshape(15)
        cost += w["reference"] * float(np.sum(diff ** 2))
    return float(cost)
