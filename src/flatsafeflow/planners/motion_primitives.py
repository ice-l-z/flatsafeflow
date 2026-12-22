"""Motion-primitives baseline certified by the Part 1 Snap-HOCBF projector."""
from __future__ import annotations

import time

import numpy as np

from flatsafeflow.math.bernstein import BernsteinManifold
from flatsafeflow.math.dynamic_hocbf import SnapHOCBFProjector

from .base import (BasePlanner, PlanResult, certified_fallback_plan,
                   evaluate_trajectory_cost, make_bernstein_traj_fn,
                   obstacles_at_horizon, stitched_anchor)


class MotionPrimitivesSnapHOCBFPlanner(BasePlanner):
    name = "motion_primitives_snap_hocbf"

    def __init__(self, horizon=1.6, cruise_speed=2.8, n_certify=4,
                 lateral_offsets=(0.0, 1.2, -1.2, 2.4, -2.4, 3.6, -3.6),
                 vertical_offsets=(0.0, 0.9, -0.7), max_outer=30,
                 cert_horizon=None, use_accel_tube_in_qp=False, use_snap_metric=True,
                 use_dynamic_hocbf=True, use_inter_sample_margin=True, lambda_snap=1.0,
                 lambda_terminal=0.0, lambda_pos=0.0, custom_W=None,
                 tracking_error_bound=0.0,
                 hocbf_tube_mode="linear_hocbf_plus_tube_clearance"):
        self.max_outer = int(max_outer)
        self.use_snap_metric = bool(use_snap_metric)
        self.use_dynamic_hocbf = bool(use_dynamic_hocbf)
        self.use_inter_sample_margin = bool(use_inter_sample_margin)
        self.manifold = BernsteinManifold(horizon=horizon, n_eval=17)
        self.projector = SnapHOCBFProjector(
            self.manifold, lambda_snap=lambda_snap, v_max=8.0, a_max=16.0,
            z_min=0.55, z_max=5.9, drone_radius=0.20, buffer=0.06,
            gamma1=0.8, gamma2=1.0, eps_psi=0.005, active_distance=3.0,
            n_colloc=17, cert_horizon=cert_horizon,
            use_accel_tube_in_qp=use_accel_tube_in_qp,
            lambda_terminal=lambda_terminal, lambda_pos=lambda_pos,
            custom_W=custom_W, tracking_error_bound=tracking_error_bound,
            hocbf_tube_mode=hocbf_tube_mode)
        self.cruise_speed = float(cruise_speed)
        self.n_certify = int(n_certify)
        self.lateral_offsets = tuple(lateral_offsets)
        self.vertical_offsets = tuple(vertical_offsets)
        self.waypoint_times = np.array([0.32, 0.64, 0.96, 1.28, 1.60])
        self.check_times = np.linspace(0.0, self.manifold.horizon, 41)
        self.reset()

    def reset(self):
        super().reset()
        self.last_z_world = None
        self._last_certified_bernstein = None

    def _target(self, p, goal):
        delta = goal - p
        distance = float(np.linalg.norm(delta))
        direction = delta / max(distance, 1e-12)
        target = goal.copy() if distance <= 4.5 else p + direction * 4.5
        side = np.array([-direction[1], direction[0], 0.0])
        if np.linalg.norm(side) < 1e-8:
            side = np.array([0.0, 1.0, 0.0])
        return target, direction, side

    def _primitive(self, p, v, a0, target, side, lateral, vertical,
                   arena_min, arena_max, speed_scale):
        horizon_goal = p + (target - p) * speed_scale
        distance = float(np.linalg.norm(horizon_goal - p))
        max_step = self.cruise_speed * self.manifold.horizon
        if distance > max_step:
            horizon_goal = p + (horizon_goal - p) * (max_step / distance)
        blend = float(np.clip(np.linalg.norm(v) / max(self.cruise_speed, 1e-6), 0.0, 1.0))
        u = self.waypoint_times / self.manifold.horizon
        s = (1.0 - blend) * u * u * (3.0 - 2.0 * u) + blend * u
        arch = np.sin(np.pi * u)
        wps = p[None, :] + s[:, None] * (horizon_goal - p)[None, :]
        wps += (arch * lateral)[:, None] * side[None, :]
        wps[:, 2] += arch * vertical
        wps[:, 0] = np.clip(wps[:, 0], arena_min[0] + 0.5, arena_max[0] - 0.5)
        wps[:, 1] = np.clip(wps[:, 1], arena_min[1] + 0.5, arena_max[1] - 0.5)
        wps[:, 2] = np.clip(wps[:, 2], max(0.9, arena_min[2] + 0.3),
                            min(5.4, arena_max[2] - 0.3))
        return self.manifold.fit_free_control_points(
            p, v, a0, wps, self.waypoint_times, snap_reg=1e-4)

    def plan(self, obs, state, local_obstacles, goal_pos, t_now,
             arena_bounds=None) -> PlanResult:
        start = time.perf_counter()
        goal = np.asarray(goal_pos, dtype=np.float64)
        prev = self.last_plan.traj_fn if self.last_plan is not None else None
        p0, v0, a0 = stitched_anchor(state, prev, t_now)
        low, high = (arena_bounds if arena_bounds is not None else
                     (np.array([-2.5, -9.0, 0.25]), np.array([30.0, 9.0, 6.5])))
        low, high = np.asarray(low), np.asarray(high)
        obstacles = obstacles_at_horizon(local_obstacles, t_now)
        target, direction, side = self._target(p0, goal)
        primitives = []
        for lateral in self.lateral_offsets:
            for vertical in self.vertical_offsets:
                primitives.append((lateral, vertical, 1.0))
        primitives.extend((lateral, vertical, 0.5)
                          for lateral in (0.0, 1.8, -1.8)
                          for vertical in (0.0, 0.6))
        candidates_world, ranked = [], []
        for lateral, vertical, scale in primitives:
            z = self._primitive(p0, v0, a0, target, side, lateral, vertical,
                                low, high, scale)
            samples = self.manifold.evaluate(p0, v0, a0, z, self.check_times)[0]
            candidates_world.append(np.asarray(samples).copy())
            cost = evaluate_trajectory_cost(
                self.manifold, p0, v0, a0, z, goal, obstacles,
                arena_min=low, arena_max=high)
            cost += 0.01 * (lateral ** 2 + vertical ** 2)
            ranked.append((cost, z))
        ranked.sort(key=lambda item: item[0])
        accepted = []
        certifications = []
        for _, z in ranked[:max(1, self.n_certify)]:
            projected, info = self.projector.project(
                p0, v0, a0, z, obstacles, use_snap_metric=self.use_snap_metric,
                use_dynamic_hocbf=self.use_dynamic_hocbf,
                use_inter_sample_margin=self.use_inter_sample_margin,
                max_outer=self.max_outer, arena_bounds=(low, high))
            certifications.append(info)
            if info["feasible"]:
                samples = self.manifold.evaluate(p0, v0, a0, projected, self.check_times)[0]
                cost = evaluate_trajectory_cost(
                    self.manifold, p0, v0, a0, projected, goal, obstacles,
                    z_ref=z, arena_min=low, arena_max=high)
                accepted.append((cost, z, projected, samples, info))
        failures = [failure for cert in certifications
                    for failure in cert.get("certificate_failures", [])]
        def _snap_e(val):
            qz, qzz, q0 = self.manifold.snap_energy_components(p0, v0, a0, val)
            zf = np.asarray(val, dtype=np.float64).reshape(15)
            return float(zf @ qzz @ zf + 2.0 * qz @ zf + q0)

        if accepted:
            _, raw_sel, z, samples, info = min(accepted, key=lambda item: item[0])
            feasible = True
            fallback_flag = False
            fallback_kind = "none"
            self._last_certified_bernstein = (float(t_now), p0.copy(), v0.copy(), a0.copy(), z.copy())
            raw_energy = _snap_e(raw_sel)
            extra = {
                "fallback": False, "fallback_kind": fallback_kind, "info": info,
                "n_candidates": len(ranked), "n_generated": len(ranked), "n_nfe": 0,
                "n_feasible": len(accepted), "n_certified_attempted": len(certifications),
                "certificate_failures": failures,
                "solver_feasible": bool(info["solver_feasible"]),
                "continuous_envelope": bool(info["continuous_envelope"]),
                "continuous_clearance": bool(info["continuous_clearance"]),
                "continuous_hocbf": bool(info["continuous_hocbf"]),
                "exec_geom_certified": bool(info["exec_geom_certified"]),
                "exec_hocbf_certified": bool(info["exec_hocbf_certified"]),
                "full_geom_certified": bool(info["full_geom_certified"]),
                "full_hocbf_certified": bool(info["full_hocbf_certified"]),
                "exec_horizon_certified": bool(info["exec_horizon_certified"]),
                "full_horizon_certified": bool(info["full_horizon_certified"]),
                "delta_z_l2": float(info["delta_z_l2"]),
                "delta_z_W": float(info["delta_z_W"]),
                "proj_delta_l2": float(info["delta_z_l2"]),
                "proj_delta_W": float(info["delta_z_W"]),
                "raw_snap_energy": raw_energy,
                "proj_snap_energy": float(info["proj_snap_energy"]),
                "braking_snap_energy": None,
            }
        else:
            z, fb_feasible, fallback_kind, fb_det = certified_fallback_plan(
                self.manifold, self.projector, p0, v0, a0, obstacles,
                (low, high), t_now,
                prev_bernstein_state=self._last_certified_bernstein,
                include_envelope=True,
                use_dynamic_hocbf=self.use_dynamic_hocbf,
                use_inter_sample_margin=self.use_inter_sample_margin)
            samples = self.manifold.evaluate(p0, v0, a0, z, self.check_times)[0]
            feasible = bool(fb_feasible)
            fallback_flag = True
            info = {"fallback": fallback_kind, "certifications": certifications, "fallback_cert": fb_det}
            raw_energy = _snap_e(ranked[0][1])
            brake_energy = _snap_e(z)
            extra = {
                "fallback": True, "fallback_kind": fallback_kind, "info": info,
                "n_candidates": len(ranked), "n_generated": len(ranked), "n_nfe": 0,
                "n_feasible": 0, "n_certified_attempted": len(certifications),
                "certificate_failures": failures,
                "solver_feasible": False,
                "continuous_envelope": bool(fb_det["continuous_envelope"]),
                "continuous_clearance": bool(fb_det["continuous_clearance"]),
                "continuous_hocbf": bool(fb_det["continuous_hocbf"]),
                "exec_geom_certified": bool(fb_det["exec_geom_certified"]),
                "exec_hocbf_certified": bool(fb_det["exec_hocbf_certified"]),
                "full_geom_certified": bool(fb_det["full_geom_certified"]),
                "full_hocbf_certified": bool(fb_det["full_hocbf_certified"]),
                "exec_horizon_certified": bool(fb_det["exec_horizon_certified"]),
                "full_horizon_certified": bool(fb_det["full_horizon_certified"]),
                "delta_z_l2": None, "delta_z_W": None,
                "proj_delta_l2": None, "proj_delta_W": None,
                "raw_snap_energy": raw_energy,
                "proj_snap_energy": None,
                "braking_snap_energy": brake_energy,
            }
        traj_fn = make_bernstein_traj_fn(self.manifold, p0, v0, a0, z, t_now)
        elapsed = (time.perf_counter() - start) * 1000.0
        result = PlanResult(traj_fn, candidates_world, np.asarray(samples).copy(),
                            elapsed, feasible, extra)
        self.last_plan = result
        self.last_z_world = z
        return result
