"""Privileged offline multi-homotopy Bernstein trajectory teacher.

All candidate generation, Snap-HOCBF projection, and clearance checks run
consistently in ENU WORLD frame. Only the returned demonstration labels
(`z_expert`, `waypoints_expert`) are shifted relative to `state.p` and rotated
into the drone's ego-yaw frame.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from flatsafeflow.env.pybullet_quad_env import PyBulletQuadEnv
from flatsafeflow.env.scenarios import ScenarioSpec
from flatsafeflow.math.bernstein import BernsteinManifold
from flatsafeflow.math.dynamic_hocbf import ObstacleSphere, SnapHOCBFProjector
from flatsafeflow.physics.quadrotor_6dof import world_to_ego_yaw, yaw_from_quat


@dataclass
class ExpertPlan:
    traj_fn: Any
    candidates_world: list[np.ndarray]
    selected_world: np.ndarray
    feasible: bool
    z_expert: np.ndarray
    waypoints_expert: np.ndarray
    z_world: np.ndarray
    info: dict


class MultiHomotopyExpert:
    """Global-guidance teacher with 15 lateral/vertical Bernstein candidates."""

    def __init__(self, lookahead: float = 6.5, cruise_speed: float = 2.8, **projector_kwargs):
        self.manifold = BernsteinManifold(horizon=1.6, n_eval=17)
        kwargs = dict(
            lambda_snap=1.0, v_max=8.0, a_max=16.0, z_min=0.55, z_max=5.9,
            drone_radius=0.20, buffer=0.06, margin=0.0, gamma1=0.8, gamma2=1.0,
            eps_psi=0.005, active_distance=3.0, n_colloc=17,
        )
        kwargs.update(projector_kwargs)
        self.projector = SnapHOCBFProjector(self.manifold, **kwargs)
        self.lookahead = 5.0 if lookahead == 6.5 else float(lookahead)
        self.cruise_speed = float(cruise_speed)
        self.lateral_offsets = (0.0, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0)
        self.vertical_offsets = (0.0, 0.9, -0.7)
        self.waypoint_times = np.array([0.32, 0.64, 0.96, 1.28, 1.60], dtype=np.float64)
        self.check_times = np.linspace(0.02, self.manifold.horizon, 41)
        self.last_plan: ExpertPlan | None = None

    @staticmethod
    def _at_arc(path: np.ndarray, distance: float) -> np.ndarray:
        if len(path) == 1:
            return path[0].copy()
        lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
        cumulative = np.concatenate([[0.0], np.cumsum(lengths)])
        distance = float(np.clip(distance, 0.0, cumulative[-1]))
        i = min(len(path) - 2, max(0, int(np.searchsorted(cumulative, distance, side="right") - 1)))
        fraction = (distance - cumulative[i]) / max(float(lengths[i]), 1e-12)
        return path[i] * (1.0 - fraction) + path[i + 1] * fraction

    def _guidance_point(self, path: np.ndarray, pos: np.ndarray, goal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dist_goal = float(np.linalg.norm(goal - pos))
        if dist_goal <= self.lookahead:
            direction = (goal - pos) / max(dist_goal, 1e-12)
            return goal.copy(), direction
        # Exact continuous projection onto the nearest A* polyline segment
        # (handles compressed paths with long straight segments!).
        best_dist2 = math.inf
        best_s = 0.0
        cum = 0.0
        for a, b in zip(path[:-1], path[1:]):
            ab = b - a
            seg_len = float(np.linalg.norm(ab))
            if seg_len < 1e-9:
                continue
            t_seg = float(np.clip(np.dot(pos - a, ab) / (seg_len * seg_len), 0.0, 1.0))
            proj = a + t_seg * ab
            d2 = float(np.sum((pos - proj) ** 2))
            if d2 < best_dist2:
                best_dist2 = d2
                best_s = cum + t_seg * seg_len
            cum += seg_len
        target = self._at_arc(path, best_s + self.lookahead)
        step_vec = target - pos
        norm = float(np.linalg.norm(step_vec))
        if norm > self.lookahead:
            target = pos + step_vec * (self.lookahead / norm)
        tangent = target - pos
        t_norm = float(np.linalg.norm(tangent))
        tangent = np.array([1.0, 0.0, 0.0]) if t_norm < 1e-6 else tangent / t_norm
        return target, tangent

    def _candidate_waypoints(self, pos: np.ndarray, vel: np.ndarray, a0: np.ndarray,
                             target: np.ndarray, tangent: np.ndarray,
                             arena_min: np.ndarray, arena_max: np.ndarray,
                             lateral: float, vertical: float) -> np.ndarray:
        side = np.array([-tangent[1], tangent[0], 0.0], dtype=np.float64)
        s_norm = float(np.linalg.norm(side))
        side = np.array([0.0, 1.0, 0.0], dtype=np.float64) if s_norm < 1e-6 else side / s_norm
        delta = target - pos
        max_step = self.cruise_speed * self.manifold.horizon
        dist = float(np.linalg.norm(delta))
        horizon_goal = pos + delta * (max_step / dist) if dist > max_step else target.copy()
        horizon_goal[2] = float(np.clip(horizon_goal[2], 1.0, 5.2))

        # Blend smooth acceleration ramp with steady cruise using minimum-jerk profile.
        u = self.waypoint_times / self.manifold.horizon
        spd = float(np.linalg.norm(vel))
        # When starting near rest, use smoother S-curve to avoid high-jerk snap spikes.
        blend = float(np.clip(spd / max(self.cruise_speed, 1e-6), 0.0, 1.0))
        s = (1.0 - blend) * (u * u * (3.0 - 2.0 * u)) + blend * u
        arch = np.sin(np.pi * u)
        wps = pos[None, :] + s[:, None] * (horizon_goal - pos)[None, :]
        wps += (arch * lateral)[:, None] * side[None, :]
        wps[:, 2] += arch * vertical
        wps[:, 1] = np.clip(wps[:, 1], arena_min[1] + 0.9, arena_max[1] - 0.9)
        wps[:, 2] = np.clip(wps[:, 2], 0.9, 5.4)
        return wps

    @staticmethod
    def _exact_clearance(points: np.ndarray, scenario: ScenarioSpec, t_now: float,
                         times: np.ndarray, drone_radius: float = 0.20) -> float:
        """Exact signed clearance against static pillars, boxes, dynamic spheres, and bounds."""
        min_clr = math.inf
        b_low = float(np.min(points - scenario.arena_min[None, :])) - drone_radius
        b_high = float(np.min(scenario.arena_max[None, :] - points)) - drone_radius
        min_clr = min(min_clr, b_low, b_high)
        for pillar in scenario.static_pillars:
            xy_dist = np.hypot(points[:, 0] - pillar.x, points[:, 1] - pillar.y)
            z_gap = np.maximum(np.maximum(pillar.z_min - points[:, 2], points[:, 2] - pillar.z_max), 0.0)
            clr = np.where(z_gap > 0.0, np.hypot(np.maximum(xy_dist - pillar.radius, 0.0), z_gap),
                           xy_dist - pillar.radius) - drone_radius
            min_clr = min(min_clr, float(np.min(clr)))
        for box in scenario.static_boxes:
            closest = np.clip(points, box.min_corner[None, :], box.max_corner[None, :])
            outside_dist = np.linalg.norm(points - closest, axis=1)
            inside = np.all((points >= box.min_corner[None, :]) & (points <= box.max_corner[None, :]), axis=1)
            clr = np.where(inside, -drone_radius - 0.1, outside_dist - drone_radius)
            min_clr = min(min_clr, float(np.min(clr)))
        t_world = t_now + times
        for obs in scenario.dynamic_obstacles:
            obs_p = obs.pos(t_world)
            clr = np.linalg.norm(points - obs_p, axis=1) - obs.radius - drone_radius
            min_clr = min(min_clr, float(np.min(clr)))
        return float(min_clr)

    @staticmethod
    def _near_obstacles(global_obs: list[ObstacleSphere], pos: np.ndarray,
                        target: np.ndarray, horizon: float,
                        max_dist: float = 7.0, max_count: int = 5) -> list[ObstacleSphere]:
        mid = 0.5 * (pos + target)
        scored = []
        for obs in global_obs:
            d0 = float(np.linalg.norm(obs.pos - pos)) - obs.radius
            dm = float(np.linalg.norm(obs.position(0.5 * horizon) - mid)) - obs.radius
            d1 = float(np.linalg.norm(obs.position(horizon) - target)) - obs.radius
            d_min = min(d0, dm, d1)
            if d_min <= max_dist:
                scored.append((d_min, obs))
        scored.sort(key=lambda item: item[0])
        return [item[1] for item in scored[:max_count]]

    def plan(self, obs, env: PyBulletQuadEnv, t_now: float) -> ExpertPlan:
        state = env.get_state()
        scenario: ScenarioSpec = env.scenario
        yaw = yaw_from_quat(state.q)
        pos = state.p.copy()
        vel = state.v.copy()
        # C2-smooth replanning: stitch anchor acceleration from the previous reference
        # (NOT noisy finite-differenced velocity, which causes feedback oscillation!).
        prev_plan = getattr(env, "_expert_last_plan", None)
        if prev_plan is not None:
            pos, vel, a0 = (np.asarray(x, dtype=float).copy()
                            for x in prev_plan.traj_fn(t_now)[:3])
        else:
            a0 = np.zeros(3, dtype=np.float64)

        target, tangent = self._guidance_point(scenario.astar_path, pos, scenario.goal_pos)
        # Offline teacher only. If the moving obstacle's swept footprint
        # intersects the upcoming corridor, include its vertical extent in
        # the nominal guidance rather than repeatedly braking in its path.
        forward = tangent[:2] / max(np.linalg.norm(tangent[:2]), 1e-9)
        for moving in scenario.dynamic_obstacles:
            offset = moving.base_pos[:2] - pos[:2]
            along = float(offset @ forward)
            span = float(np.linalg.norm(moving.amp[:2])) + moving.radius + env.drone_radius
            lateral = np.linalg.norm(offset - along * forward)
            if (-moving.radius-env.drone_radius <= along <= self.lookahead+span
                    and lateral <= span + .2):
                top = moving.base_pos[2] + abs(moving.amp[2]) + moving.radius
                if top + env.drone_radius + .65 <= min(scenario.arena_max[2]-.5, 5.2):
                    target[2] = max(target[2], top + env.drone_radius + .65)
        global_obs = env.global_obstacles(radius_inflation=0.0)
        near_obs = self._near_obstacles(global_obs, pos, target, self.manifold.horizon)

        candidates_world: list[np.ndarray] = []
        accepted: list[tuple[float, np.ndarray, np.ndarray, dict]] = []
        repair_pool: list[tuple[float, np.ndarray, float, float]] = []

        # Also evaluate the exact straight-ahead / minimal-snap continuation first.
        for lateral in self.lateral_offsets:
            for vertical in self.vertical_offsets:
                wps = self._candidate_waypoints(pos, vel, a0, target, tangent,
                                                scenario.arena_min, scenario.arena_max,
                                                lateral, vertical)
                z_cand = self.manifold.fit_free_control_points(
                    pos, vel, a0, wps, self.waypoint_times, snap_reg=1e-4)
                p, v, a, j, _ = self.manifold.evaluate(pos, vel, a0, z_cand, self.check_times)
                candidates_world.append(p)
                margin = self._exact_clearance(p, scenario, t_now, self.check_times, env.drone_radius)
                max_spd = float(np.max(np.linalg.norm(v, axis=1)))
                max_acc = float(np.max(np.linalg.norm(a, axis=1)))
                max_jrk = float(np.max(np.linalg.norm(j, axis=1)))
                goal_dist = float(np.linalg.norm(p[-1] - scenario.goal_pos))
                z_ok = bool(np.all((p[:, 2] >= 0.55) & (p[:, 2] <= 5.9)))
                if margin >= 0.14 and max_spd <= 8.0 and max_acc <= 20.0 and max_jrk <= 120.0 and z_ok:
                    cost = (1.0 * goal_dist
                            + 0.003 * max_jrk
                            + 0.08 * abs(vertical)
                            + 0.03 * abs(lateral)
                            - 0.15 * min(margin, 1.5))
                    accepted.append((cost, z_cand, p, {"feasible": True, "screened": True, "certified": False,
                                                       "clearance": margin, "max_jerk": max_jrk}))
                else:
                    score = goal_dist + 4.0 * max(0.0, 0.20 - margin) + 0.05 * (lateral ** 2 + vertical ** 2)
                    repair_pool.append((score, z_cand, lateral, vertical))

        if not accepted and repair_pool:
            repair_pool.sort(key=lambda item: item[0])
            for _, z_init, lateral, vertical in repair_pool[:2]:
                z_proj, info = self.projector.project(pos, vel, a0, z_init, near_obs, max_outer=4)
                p, v, a, j, _ = self.manifold.evaluate(pos, vel, a0, z_proj, self.check_times)
                margin = self._exact_clearance(p, scenario, t_now, self.check_times, env.drone_radius)
                max_spd = float(np.max(np.linalg.norm(v, axis=1)))
                max_acc = float(np.max(np.linalg.norm(a, axis=1)))
                max_jrk = float(np.max(np.linalg.norm(j, axis=1)))
                goal_dist = float(np.linalg.norm(p[-1] - scenario.goal_pos))
                if info["feasible"] and margin >= 0.05 and max_spd <= 8.0 and max_acc <= 16.0:
                    cost = (1.0 * goal_dist
                            + 0.003 * max_jrk
                            + 0.08 * abs(vertical)
                            + 0.03 * abs(lateral)
                            - 0.15 * min(margin, 1.5))
                    info["clearance"] = margin
                    info["max_jerk"] = max_jrk
                    accepted.append((cost, z_proj, p, info))

        if not accepted:
            # Tight-slalom recovery: try a cautious half-speed step straight along the A* corridor.
            half_target = pos + 0.5 * (target - pos)
            for lat_rec in (0.0, 0.9, -0.9, 1.8, -1.8):
                wps_rec = self._candidate_waypoints(pos, vel, a0, half_target, tangent,
                                                    scenario.arena_min, scenario.arena_max,
                                                    lat_rec, 0.0)
                z_rec = self.manifold.fit_free_control_points(
                    pos, vel, a0, wps_rec, self.waypoint_times, snap_reg=1e-4)
                p, v, a, j, _ = self.manifold.evaluate(pos, vel, a0, z_rec, self.check_times)
                margin = self._exact_clearance(p, scenario, t_now, self.check_times, env.drone_radius)
                max_spd = float(np.max(np.linalg.norm(v, axis=1)))
                max_acc = float(np.max(np.linalg.norm(a, axis=1)))
                if margin >= 0.12 and max_spd <= 7.0 and max_acc <= 18.0:
                    goal_dist = float(np.linalg.norm(p[-1] - scenario.goal_pos))
                    cost = 1.0 * goal_dist + 0.05 * abs(lat_rec) - 0.15 * min(margin, 1.5)
                    accepted.append((cost, z_rec, p, {"feasible": True, "short_step": True,
                                                      "clearance": margin}))

        if accepted:
            _, z_world, samples, info = min(accepted, key=lambda item: item[0])
            feasible = True
        else:
            # Gentle braking hover: damp velocity smoothly inside altitude bounds.
            stop_pos = pos + 0.5 * vel
            stop_pos[1] = float(np.clip(stop_pos[1], scenario.arena_min[1] + 0.9, scenario.arena_max[1] - 0.9))
            stop_pos[2] = float(np.clip(stop_pos[2], 1.0, 5.2))
            u = self.waypoint_times / self.manifold.horizon
            wps = pos[None, :] + (u * u * (3.0 - 2.0 * u))[:, None] * (stop_pos - pos)[None, :]
            z_world = self.manifold.fit_free_control_points(
                pos, vel, a0, wps, self.waypoint_times, snap_reg=1e-4)
            samples = self.manifold.evaluate(pos, vel, a0, z_world, self.check_times)[0]
            margin = self._exact_clearance(samples, scenario, t_now, self.check_times, env.drone_radius)
            feasible = margin >= 0.0
            info = {"feasible": feasible, "fallback": True, "clearance": margin}

        z_expert = world_to_ego_yaw(z_world - state.p[None, :], yaw)
        sel_wps_world = self.manifold.evaluate(pos, vel, a0, z_world, self.waypoint_times)[0]
        waypoints_expert = world_to_ego_yaw(sel_wps_world - state.p[None, :], yaw)

        plan_start = float(t_now)
        p_anc, v_anc, a_anc = pos.copy(), vel.copy(), a0.copy()

        def traj_fn(t_local: float):
            t = float(np.clip(t_local - plan_start, 0.0, self.manifold.horizon))
            values = self.manifold.evaluate(p_anc, v_anc, a_anc, z_world, t)
            return (*values[:4], 0.0, 0.0)

        plan = ExpertPlan(
            traj_fn=traj_fn,
            candidates_world=candidates_world,
            selected_world=samples,
            feasible=feasible,
            z_expert=z_expert,
            waypoints_expert=waypoints_expert,
            z_world=z_world,
            info=info,
        )
        env._expert_last_plan = plan
        self.last_plan = plan
        return plan
