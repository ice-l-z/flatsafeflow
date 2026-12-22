"""Flow-policy baselines and certified FlatSafeFlow on the C2 Bernstein manifold."""
from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np
import torch
from scipy.interpolate import CubicSpline
from scipy.optimize import LinearConstraint, minimize

from flatsafeflow.math.bernstein import BernsteinManifold
from flatsafeflow.math.certificate import verify_detailed
from flatsafeflow.math.dynamic_hocbf import (
    EuclideanWaypointCBF, SnapHOCBFProjector, dynamic_hocbf_gradients,
)
from flatsafeflow.models.flow_policy import ConditionalFlowPolicy
from flatsafeflow.physics.quadrotor_6dof import yaw_from_quat

from .base import (
    BasePlanner, PlanResult, certified_fallback_plan, evaluate_trajectory_cost,
    make_bernstein_traj_fn, make_braking_bernstein, obstacles_at_horizon, stitched_anchor,
)


def _obs_to_tensors(obs, device, dtype):
    """Convert a tuple/dict observation into (1, 16) and (1, M, 9) tensors."""
    if isinstance(obs, dict):
        ego_state, obs_tokens = obs["ego_state"], obs["obs_tokens"]
    elif isinstance(obs, (tuple, list)) and len(obs) == 2:
        ego_state, obs_tokens = obs
    else:
        raise ValueError("obs must be (ego_state, obs_tokens) or a dict")
    device = torch.device(device)
    if not isinstance(ego_state, torch.Tensor):
        ego_state = torch.as_tensor(np.asarray(ego_state), dtype=dtype, device=device)
    else:
        ego_state = ego_state.to(device=device, dtype=dtype)
    if not isinstance(obs_tokens, torch.Tensor):
        obs_tokens = torch.as_tensor(np.asarray(obs_tokens), dtype=dtype, device=device)
    else:
        obs_tokens = obs_tokens.to(device=device, dtype=dtype)
    if ego_state.ndim == 1:
        ego_state = ego_state.unsqueeze(0)
    if obs_tokens.ndim == 2:
        obs_tokens = obs_tokens.unsqueeze(0)
    if ego_state.ndim != 2 or ego_state.shape[-1] != 16:
        raise ValueError("ego_state must have shape (16,) or (B, 16)")
    if obs_tokens.ndim != 3 or obs_tokens.shape[-1] != 9:
        raise ValueError("obs_tokens must have shape (M, 9) or (B, M, 9)")
    if ego_state.shape[0] != obs_tokens.shape[0]:
        raise ValueError("ego_state and obs_tokens batch sizes must match")
    return ego_state, obs_tokens


def _make_waypoint_traj_fn(p0, v0, waypoints_world, wp_times, t_start, yaw_target=0.0):
    """C2 cubic interpolation through the initial state and five waypoints."""
    p0 = np.asarray(p0, dtype=np.float64)
    v0 = np.asarray(v0, dtype=np.float64)
    wp_times = np.asarray(wp_times, dtype=np.float64)
    waypoints = np.asarray(waypoints_world, dtype=np.float64)
    if waypoints.shape != (len(wp_times), 3):
        raise ValueError("waypoints_world must have shape (len(wp_times), 3)")
    if len(wp_times) < 2 or np.any(np.diff(wp_times) <= 0.0) or wp_times[0] <= 0.0:
        raise ValueError("wp_times must be positive and strictly increasing")
    times = np.concatenate([[0.0], wp_times])
    points = np.vstack([p0, waypoints])
    spline = CubicSpline(times, points, bc_type=((1, v0), (2, np.zeros(3))))

    def traj_fn(t_world):
        local_t = float(np.clip(float(t_world) - float(t_start), 0.0, times[-1]))
        return (np.asarray(spline(local_t), dtype=np.float64),
                np.asarray(spline(local_t, 1), dtype=np.float64),
                np.asarray(spline(local_t, 2), dtype=np.float64),
                np.asarray(spline(local_t, 3), dtype=np.float64),
                float(yaw_target), 0.0)

    return traj_fn


class _FlowBasePlanner(BasePlanner):
    """Shared policy, stitching, coordinate frame, and deterministic sampling setup."""

    def __init__(self, policy, *, device="cpu", noise_scale=0.0, num_ode_steps=4,
                 num_samples=1, seed=0, structured_noise=True):
        self.policy = policy
        self.device = torch.device(device)
        self.policy.to(self.device)
        self.policy.eval()
        self.noise_scale = float(noise_scale)
        self.num_ode_steps = int(num_ode_steps)
        self.num_samples = int(num_samples)
        self.seed = int(seed)
        self.structured_noise = bool(structured_noise)
        self.waypoint_times = np.linspace(0.32, 1.60, 5)
        self.reset()

    def reset(self):
        super().reset()
        self._generator = torch.Generator(device=self.device)
        self._generator.manual_seed(self.seed)

    def _condition(self, obs):
        ego, tokens = _obs_to_tensors(obs, self.device, self.policy.action_mean.dtype)
        with torch.no_grad():
            return self.policy.encode_condition(ego, tokens)

    @staticmethod
    def _world_candidates(z_ego, yaw, origin):
        """Map relative ego-yaw points (5,3) or (K,5,3) to ENU world coordinates."""
        from flatsafeflow.physics.quadrotor_6dof import ego_yaw_to_world
        return ego_yaw_to_world(np.asarray(z_ego, dtype=np.float64), float(yaw)) + np.asarray(origin, dtype=np.float64)

    @staticmethod
    def _ego_to_world(z_ego, state_p, yaw):
        """Alias mapping relative ego-yaw points to ENU world coordinates."""
        return _FlowBasePlanner._world_candidates(z_ego, yaw, state_p)

    def _sample(self, cond):
        with torch.no_grad():
            return self.policy.flow.sample(
                cond, self.num_samples, self.num_ode_steps, self.noise_scale,
                generator=self._generator, structured_noise=self.structured_noise)


class FlowPilotPlanner(_FlowBasePlanner):
    """Unprojected conditional flow baseline executed on the flat manifold."""

    name = "flow_pilot"
    display_name = "FlowPilot-Style"

    def __init__(self, policy: ConditionalFlowPolicy, *, noise_scale=0.0,
                 num_ode_steps=4, device="cpu", seed=0, **kwargs):
        if policy.action_mode != "bernstein":
            raise ValueError("FlowPilotPlanner requires action_mode='bernstein'")
        super().__init__(policy, device=device, noise_scale=noise_scale,
                         num_ode_steps=num_ode_steps, num_samples=1, seed=seed)
        self.manifold = BernsteinManifold(horizon=self.policy.horizon, n_eval=41)

    def plan(self, obs, state, local_obstacles, goal_pos, t_now,
             arena_bounds=None) -> PlanResult:
        start = time.perf_counter()
        prev = self.last_plan.traj_fn if self.last_plan is not None else None
        p0, v0, a0 = stitched_anchor(state, prev, t_now)
        yaw = float(yaw_from_quat(state.q))
        cond = self._condition(obs)
        u = self._sample(cond)
        z_ego = self.policy.decode_action(u).reshape(5, 3).detach().cpu().numpy()
        z_world = self._ego_to_world(z_ego, state.p, yaw)
        samples = self.manifold.evaluate(p0, v0, a0, z_world, self.manifold.t_grid)[0]
        traj_fn = make_bernstein_traj_fn(self.manifold, p0, v0, a0, z_world, t_now, 0.0)
        elapsed = (time.perf_counter() - start) * 1000.0
        result = PlanResult(traj_fn, [np.asarray(samples).copy()], np.asarray(samples).copy(),
                            elapsed, True, {"fallback": False, "certified": False,
                                            "n_nfe": 2 * self.num_ode_steps,
                                            "n_generated": 1, "n_certified_attempted": 0})
        self.last_plan = result
        return result


class SafeFlowMatcherPlanner(_FlowBasePlanner):
    """SafeFlowMatcher-PC adaptation (arXiv:2509.24243 Algorithm 1, Eq. 9-17).

    Prediction phase: integrates the learned FM vector field freely.
    Correction phase (mode='pc_cbf_qp'): re-evaluates the learned neural vector
    field v_theta(u_t, t | c) scaled by vanishing factor alpha * (1 - t) (Eq. 10),
    and solves the finite-time CBF-QP (Eq. 15, 17) with strictly vanishing slack
    weight w_t = 0 for t >= t_w. Also independently checks continuous spline clearance.
    """

    name = "safe_flow_matcher"
    display_name = "SafeFlowMatcher-PC"

    def __init__(self, policy: ConditionalFlowPolicy, *, noise_scale=0.0,
                 num_ode_steps=4, device="cpu", seed=0, drone_radius=0.20,
                 buffer=0.06, mode: str = "pc_cbf_qp", pc_steps: int = 6,
                 pc_dt: float | None = None, cbf_gamma: float = 1.5,
                 pc_alpha: float = 1.0, pc_rho: float = 0.5,
                 pc_delta: float = 0.02, pc_tw: float = 0.6,
                 slack_weight_base: float = 50.0, **kwargs):
        if policy.action_mode != "waypoints":
            raise ValueError("SafeFlowMatcherPlanner requires action_mode='waypoints'")
        if mode not in ("pc_cbf_qp", "legacy_heuristic", "legacy_static"):
            raise ValueError("mode must be 'pc_cbf_qp', 'legacy_heuristic', or 'legacy_static'")
        super().__init__(policy, device=device, noise_scale=noise_scale,
                         num_ode_steps=num_ode_steps, num_samples=1, seed=seed)
        self.mode = mode
        self.pc_steps = int(pc_steps)
        self.pc_dt = float(1.0 / max(self.pc_steps, 1)) if pc_dt is None else float(pc_dt)
        self.cbf_gamma = float(cbf_gamma)
        self.pc_alpha = float(pc_alpha)
        self.pc_rho = float(pc_rho)
        self.pc_delta = float(pc_delta)
        self.pc_tw = float(pc_tw)
        self.slack_weight_base = float(slack_weight_base)
        self.drone_radius, self.buffer = float(drone_radius), float(buffer)
        self.projector = EuclideanWaypointCBF(drone_radius=drone_radius, buffer=buffer)

    def _world_to_flow_u(self, w_world, state_p, yaw):
        from flatsafeflow.physics.quadrotor_6dof import world_to_ego_yaw
        w_ego = world_to_ego_yaw(w_world.reshape(5, 3) - np.asarray(state_p, dtype=np.float64)[None, :], yaw)
        t_ego = torch.as_tensor(w_ego.reshape(1, 15), dtype=self.policy.action_mean.dtype, device=self.device)
        return self.policy.encode_action(t_ego)

    def _pc_correct_alg1(self, nominal, cond, state_p, yaw, obstacles, arena_bounds=None):
        """Faithful Algorithm 1 with neural VTFD re-evaluation & vanishing slack w_t."""
        from flatsafeflow.physics.quadrotor_6dof import ego_yaw_to_world
        w = nominal.reshape(15).copy()
        action_std = self.policy.action_std.detach().cpu().numpy().reshape(5, 3)
        final_slack = 0.0
        correction_nfe = 0
        slack_weights_used = []
        low_b = (np.asarray(arena_bounds[0], dtype=np.float64) + self.drone_radius) if arena_bounds is not None else None
        high_b = (np.asarray(arena_bounds[1], dtype=np.float64) - self.drone_radius) if arena_bounds is not None else None

        for k in range(self.pc_steps):
            t_k = float(k) / float(max(self.pc_steps, 1))
            with torch.no_grad():
                u_cur = self._world_to_flow_u(w, state_p, yaw)
                v_u = self.policy.flow.predict_velocity(u_cur, t_k, cond)
                correction_nfe += 1
            v_ego = v_u.detach().cpu().numpy().reshape(5, 3) * action_std
            v_world = ego_yaw_to_world(v_ego, yaw).reshape(15)
            v_tilde = self.pc_alpha * (1.0 - t_k) * v_world

            # Monotonically decreasing relaxation weight w_t; strictly 0 for t >= t_w.
            w_t = float(max(0.0, 1.0 - t_k / max(self.pc_tw, 1e-6))) if t_k < self.pc_tw else 0.0
            slack_weights_used.append(w_t)

            rows, constants = [], []
            points = w.reshape(5, 3)
            for i, t_wp in enumerate(self.waypoint_times):
                for obstacle in obstacles:
                    d = points[i] - obstacle.position(t_wp)
                    radius = float(obstacle.inflated_radius(t_wp, self.drone_radius, self.buffer))
                    b_val = float(d @ d - radius ** 2)
                    shifted = b_val - self.pc_delta
                    finite_term = self.cbf_gamma * math.copysign(abs(shifted) ** self.pc_rho, shifted)
                    row = np.zeros((5, 3), dtype=np.float64)
                    row[i] = 2.0 * d
                    rows.append(row.reshape(15))
                    constants.append(-finite_term)
                if low_b is not None and high_b is not None:
                    for axis in range(3):
                        r_lo = np.zeros((5, 3), dtype=np.float64)
                        r_lo[i, axis] = 1.0
                        rows.append(r_lo.reshape(15))
                        constants.append(-self.cbf_gamma * (points[i, axis] - low_b[axis]))
                        r_hi = np.zeros((5, 3), dtype=np.float64)
                        r_hi[i, axis] = -1.0
                        rows.append(r_hi.reshape(15))
                        constants.append(-self.cbf_gamma * (high_b[axis] - points[i, axis]))

            if rows:
                G = np.asarray(rows, dtype=np.float64)
                c_vec = np.asarray(constants, dtype=np.float64)
                if w_t > 0.0:
                    A = np.column_stack([G, np.full(len(G), w_t)])
                    def obj_r(x):
                        diff = x[:15] - v_tilde
                        return 0.5 * float(diff @ diff) + float(x[15] ** 2), np.r_[diff, 2.0 * x[15]]
                    res = minimize(obj_r, np.r_[v_tilde, 0.0], jac=True, method="SLSQP",
                                   bounds=[(None, None)] * 15 + [(0.0, None)],
                                   constraints=[LinearConstraint(A, c_vec, np.inf)],
                                   options={"ftol": 1e-10, "maxiter": 100})
                    u = res.x[:15] if np.isfinite(res.x).all() else v_tilde
                    final_slack = float(res.x[15]) if np.isfinite(res.x).all() else 0.0
                else:
                    def obj_h(x):
                        diff = x - v_tilde
                        return 0.5 * float(diff @ diff), diff
                    res = minimize(obj_h, v_tilde, jac=True, method="SLSQP",
                                   constraints=[LinearConstraint(G, c_vec, np.inf)],
                                   options={"ftol": 1e-10, "maxiter": 100})
                    u = res.x if (res.success and np.isfinite(res.x).all()) else v_tilde
                    final_slack = 0.0
            else:
                u = v_tilde
                final_slack = 0.0
            w = w + self.pc_dt * u
        return w.reshape(5, 3), final_slack, correction_nfe, slack_weights_used

    def _pc_correct(self, nominal, p0, v0, obstacles):
        """Backward-compatible wrapper for legacy heuristic correction."""
        return self._pc_correct_legacy(nominal, obstacles)

    def _pc_correct_legacy(self, nominal, obstacles):
        w = nominal.reshape(15).copy()
        final_slack = 0.0
        for k in range(self.pc_steps):
            tau = (k + 1.0) / max(self.pc_steps, 1)
            v_nom = (1.0 - tau) * (nominal.reshape(15) - w) * 0.5
            rows, constants = [], []
            points = w.reshape(5, 3)
            for i, t in enumerate(self.waypoint_times):
                for obstacle in obstacles:
                    d = points[i] - obstacle.position(t)
                    radius = obstacle.inflated_radius(t, self.drone_radius, self.buffer)
                    h = float(d @ d - radius ** 2)
                    row = np.zeros((5, 3))
                    row[i] = 2.0 * d
                    rows.append(row.reshape(15))
                    constants.append(-self.cbf_gamma * h)
            A = np.column_stack([np.asarray(rows), np.ones(len(rows))]) if rows else None
            weight = self.slack_weight_base * (1.0 + 4.0 * tau) ** 2
            def objective(x):
                diff = x[:15] - v_nom
                return 0.5 * float(diff @ diff) + weight * float(x[15] ** 2), np.r_[diff, 2.0 * weight * x[15]]
            constraints = [LinearConstraint(A, np.asarray(constants), np.inf)] if rows else []
            result = minimize(objective, np.r_[v_nom, 0.0], jac=True, method="SLSQP",
                              bounds=[(None, None)] * 15 + [(0.0, None)],
                              constraints=constraints,
                              options={"ftol": 1e-10, "maxiter": 100})
            u = result.x[:15] if np.isfinite(result.x).all() else v_nom
            final_slack = float(result.x[15]) if np.isfinite(result.x).all() else 0.0
            w = w + self.pc_dt * u
        return w.reshape(5, 3), final_slack

    def plan(self, obs, state, local_obstacles, goal_pos, t_now,
             arena_bounds=None) -> PlanResult:
        start = time.perf_counter()
        p0, v0, _ = stitched_anchor(state, self.last_plan.traj_fn
                                    if self.last_plan is not None else None, t_now)
        yaw = float(yaw_from_quat(state.q))
        cond = self._condition(obs)
        u_pred = self._sample(cond)
        pred_nfe = 2 * self.num_ode_steps
        correction_nfe = 0
        z_ego = self.policy.decode_action(u_pred).reshape(5, 3)
        wps_world = self._ego_to_world(z_ego.detach().cpu().numpy(), state.p, yaw)
        obstacles = obstacles_at_horizon(local_obstacles, t_now)
        slack_weights = []
        if self.mode == "pc_cbf_qp":
            projected, final_slack, correction_nfe, slack_weights = self._pc_correct_alg1(
                wps_world, cond, state.p, yaw, obstacles, arena_bounds=arena_bounds)
            violations = [float(np.max(obstacle.inflated_radius(
                self.waypoint_times, self.drone_radius, self.buffer)
                - np.linalg.norm(projected - obstacle.position(self.waypoint_times), axis=1)))
                for obstacle in obstacles]
            max_violation = max(violations, default=0.0)
            wp_feasible = max_violation <= 1e-6
            info = {"mode": "pc_cbf_qp", "algorithm": "alg1_vtfd", "feasible": wp_feasible,
                    "waypoint_feasible": wp_feasible, "pc_steps": self.pc_steps,
                    "max_violation": max(0.0, max_violation), "final_slack": final_slack,
                    "slack_weights_last": slack_weights[-1] if slack_weights else None}
        elif self.mode == "legacy_heuristic":
            projected, final_slack = self._pc_correct_legacy(wps_world, obstacles)
            violations = [float(np.max(obstacle.inflated_radius(
                self.waypoint_times, self.drone_radius, self.buffer)
                - np.linalg.norm(projected - obstacle.position(self.waypoint_times), axis=1)))
                for obstacle in obstacles]
            max_violation = max(violations, default=0.0)
            wp_feasible = max_violation <= 1e-6
            info = {"mode": "legacy_heuristic", "feasible": wp_feasible,
                    "waypoint_feasible": wp_feasible, "pc_steps": self.pc_steps,
                    "max_violation": max(0.0, max_violation), "final_slack": final_slack}
        else:
            projected, info = self.projector.project(wps_world, obstacles)
            wp_feasible = bool(info["feasible"])
        traj_fn = _make_waypoint_traj_fn(p0, v0, projected, self.waypoint_times, t_now, 0.0)
        ts_chk = np.linspace(0.0, float(self.waypoint_times[-1]), 41)
        pts_chk = np.array([traj_fn(float(t_now) + float(tt))[0] for tt in ts_chk])
        spline_clear = True
        for obstacle in obstacles:
            dists = np.linalg.norm(pts_chk - obstacle.position(ts_chk), axis=1)
            rads = obstacle.inflated_radius(ts_chk, self.drone_radius, self.buffer)
            if float(np.min(dists - rads)) < -1e-6:
                spline_clear = False
                break
        if arena_bounds is not None and spline_clear:
            low_b = np.asarray(arena_bounds[0], dtype=np.float64) + self.drone_radius
            high_b = np.asarray(arena_bounds[1], dtype=np.float64) - self.drone_radius
            if np.any(pts_chk < low_b[None, :] - 1e-6) or np.any(pts_chk > high_b[None, :] + 1e-6):
                spline_clear = False
        feasible = bool(wp_feasible)
        elapsed = (time.perf_counter() - start) * 1000.0
        result = PlanResult(
            traj_fn, [wps_world.copy()], projected.copy(), elapsed, feasible,
            {
                "fallback": False, "projection": info,
                "n_nfe": pred_nfe + correction_nfe,
                "pred_nfe": pred_nfe,
                "correction_nfe": correction_nfe,
                "n_generated": 1, "n_certified_attempted": 1, "n_feasible": int(wp_feasible),
                "solver_feasible": wp_feasible,
                "continuous_clearance": spline_clear,
                "continuous_hocbf": False,
                "exec_geom_certified": False,
                "exec_hocbf_certified": False,
                "exec_horizon_certified": False,
                "full_horizon_certified": False,
            })
        self.last_plan = result
        return result


class BarrierGuidedFlowPlanner(_FlowBasePlanner):
    """Midpoint rectified flow with exact analytical barrier-violation ascent guidance."""

    name = "barrier_guided_flow"
    display_name = "Barrier-Guided Flow (FM adaptation)"

    def __init__(self, policy: ConditionalFlowPolicy, *, noise_scale=0.0,
                 num_ode_steps=8, guidance_scale=0.25, max_grad_norm=5.0,
                 device="cpu", seed=0, drone_radius=0.20, buffer=0.06, **kwargs):
        if policy.action_mode != "bernstein":
            raise ValueError("BarrierGuidedFlowPlanner requires action_mode='bernstein'")
        super().__init__(policy, device=device, noise_scale=noise_scale,
                         num_ode_steps=num_ode_steps, num_samples=1, seed=seed)
        self.guidance_scale = float(guidance_scale)
        self.max_grad_norm = float(max_grad_norm)
        self.drone_radius, self.buffer = float(drone_radius), float(buffer)
        self.manifold = BernsteinManifold(horizon=policy.horizon, n_eval=17)

    def _barrier_ascent(self, z_world, p0, v0, a0, obstacles, yaw):
        """Return flow-space gradient pushing z_world OUT of h/psi2 violations."""
        grad_world = np.zeros(15, dtype=np.float64)
        for obstacle in obstacles:
            for t in self.manifold.t_grid[1:]:
                p, v, a, _, _ = self.manifold.evaluate(p0, v0, a0, z_world, t)
                d = p - obstacle.position(t)
                radius = float(obstacle.inflated_radius(t, self.drone_radius, self.buffer))
                distance = float(np.linalg.norm(d))
                dv = v - obstacle.vel
                h = distance ** 2 - radius ** 2
                h_dot = 2.0 * float(d @ dv) - 2.0 * radius * obstacle.uncertainty_v
                h_ddot = 2.0 * float(dv @ dv) + 2.0 * float(d @ a) - 2.0 * obstacle.uncertainty_v ** 2
                psi2 = h_ddot + 2.0 * h_dot + h
                need_h = distance < radius + 0.02
                need_psi = psi2 < 0.005
                if not (need_h or need_psi):
                    continue
                gh, _, _, gpsi2 = dynamic_hocbf_gradients(
                    self.manifold, p0, v0, a0, z_world, obstacle, t,
                    drone_radius=self.drone_radius, buffer=self.buffer)
                # Positive ascent on h and psi2 pushes the trajectory AWAY from obstacles.
                if need_h:
                    grad_world += 2.0 * (radius + 0.02 - distance) / max(distance, 1e-6) * gh
                if need_psi:
                    grad_world += 2.0 * (0.005 - psi2) * gpsi2
        if not np.any(grad_world):
            return np.zeros(15, dtype=np.float64)
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        grad_ego = (grad_world.reshape(5, 3) @ rotation).reshape(15)
        std = self.policy.action_std.detach().cpu().numpy()
        winv = self.policy.W_inv_sqrt.detach().cpu().numpy()
        grad_u = std * (grad_ego @ winv.T)
        norm = float(np.linalg.norm(grad_u))
        if norm > self.max_grad_norm:
            grad_u *= self.max_grad_norm / norm
        return grad_u

    def plan(self, obs, state, local_obstacles, goal_pos, t_now,
             arena_bounds=None) -> PlanResult:
        start = time.perf_counter()
        p0, v0, a0 = stitched_anchor(state, self.last_plan.traj_fn
                                    if self.last_plan is not None else None, t_now)
        yaw = float(yaw_from_quat(state.q))
        cond = self._condition(obs)
        obstacles = obstacles_at_horizon(local_obstacles, t_now)
        with torch.no_grad():
            u0 = self.policy.flow.structured_gaussian_noise(
                1, 1, 15, self.device, cond.dtype, self.noise_scale, self._generator)
            u = u0.reshape(1, 15)
            dt = 1.0 / self.num_ode_steps
            for step in range(self.num_ode_steps):
                s = step * dt
                velocity = self.policy.flow.predict_velocity(u, s, cond)
                midpoint = u + 0.5 * dt * velocity
                s_mid = s + 0.5 * dt
                v_mid = self.policy.flow.predict_velocity(midpoint, s_mid, cond)
                # Tweedie/rectified clean-endpoint estimate at s_mid
                u_hat_1 = midpoint + (1.0 - s_mid) * v_mid
                z_hat_ego = self.policy.decode_action(u_hat_1).detach().cpu().numpy().reshape(5, 3)
                z_hat_world = self._ego_to_world(z_hat_ego, state.p, yaw)
                gradient = torch.as_tensor(
                    self._barrier_ascent(z_hat_world, p0, v0, a0, obstacles, yaw),
                    dtype=u.dtype, device=u.device)
                u = u + dt * (v_mid + self.guidance_scale * gradient[None, :])
            z_ego = self.policy.decode_action(u).detach().cpu().numpy().reshape(5, 3)
        z_world = self._ego_to_world(z_ego, state.p, yaw)
        samples = self.manifold.evaluate(p0, v0, a0, z_world, self.manifold.t_grid)[0]
        traj_fn = make_bernstein_traj_fn(self.manifold, p0, v0, a0, z_world, t_now, 0.0)
        elapsed = (time.perf_counter() - start) * 1000.0
        result = PlanResult(traj_fn, [np.asarray(samples).copy()], np.asarray(samples).copy(),
                            elapsed, True, {"fallback": False, "certified": False,
                                            "n_nfe": 2 * self.num_ode_steps,
                                            "n_generated": 1, "n_certified_attempted": 0})
        self.last_plan = result
        return result


@dataclass
class FlatSafeFlowConfig:
    horizon: float = 1.6
    num_samples: int = 8
    num_ode_steps: int = 4
    n_certify: int = 4
    noise_scale: float = 1.0
    structured_noise: bool = True
    use_snap_metric: bool = True
    use_dynamic_hocbf: bool = True
    use_inter_sample_margin: bool = True
    use_flat_manifold: bool = True
    lambda_snap: float = 1.0
    v_max: float = 8.0
    a_max: float = 16.0
    z_min: float = 0.55
    z_max: float = 5.9
    drone_radius: float = 0.20
    buffer: float = 0.06
    gamma1: float = 0.8
    gamma2: float = 1.0
    eps_psi: float = 0.005
    active_distance: float = 3.0
    max_outer: int = 8
    seed: int = 0
    use_projection: bool = True
    cert_horizon: float | None = None
    use_accel_tube_in_qp: bool = False
    lambda_terminal: float = 0.0
    lambda_pos: float = 0.0
    tracking_error_bound: float = 0.0
    hocbf_tube_mode: str = "linear_hocbf_plus_tube_clearance"
    custom_W: np.ndarray | None = None
    terminal_drift_bound: float | None = None


def _candidate_diversity_stats(manifold, p0, v0, a0, z_list, delta_m=0.35):
    z_list = [np.asarray(z, dtype=np.float64).reshape(5, 3) for z in z_list]
    if len(z_list) <= 1:
        return {"pairwise_div_m": 0.0, "eff_candidates": len(z_list),
                "distinct_detour_classes": len(z_list)}
    trajectories = np.stack([manifold.evaluate(p0, v0, a0, z, manifold.t_grid)[0]
                             for z in z_list])
    distances = [float(np.sqrt(np.mean(np.sum((trajectories[i]-trajectories[j])**2, axis=1))))
                 for i in range(len(z_list)) for j in range(i)]
    centers, clusters = [], []
    for trajectory in trajectories:
        rms = [float(np.sqrt(np.mean(np.sum((trajectory-center)**2, axis=1)))) for center in centers]
        if rms and min(rms) <= delta_m:
            clusters[int(np.argmin(rms))] += 1
        else:
            centers.append(trajectory)
            clusters.append(1)
    mean_terminal = trajectories[:, -1].mean(axis=0)
    axis = mean_terminal - p0
    length = float(np.linalg.norm(axis))
    if length < 1e-12:
        axis = np.array([1.0, 0.0, 0.0])
    else:
        axis = axis / length
    reference = np.array([-axis[1], axis[0], 0.0])
    if np.linalg.norm(reference) < 1e-12:
        reference = np.array([0.0, 1.0, 0.0])
    reference /= np.linalg.norm(reference)
    signatures = set()
    for trajectory in trajectories:
        displacement = trajectory - p0
        along = displacement @ axis
        residual = displacement - along[:, None]*axis
        lateral = residual @ reference
        vertical = residual[:, 2]
        lat = float(np.max(np.abs(lateral)))
        vert = float(np.max(np.abs(vertical)))
        lat_sign = int(np.sign(lateral[np.argmax(np.abs(lateral))])) if lat > 0.35 else 0
        vert_sign = int(np.sign(vertical[np.argmax(np.abs(vertical))])) if vert > 0.25 else 0
        signatures.add((lat_sign, vert_sign))
    return {"pairwise_div_m": float(np.mean(distances)), "eff_candidates": len(clusters),
            "distinct_detour_classes": len(signatures)}


def _trajectory_diagnostics(manifold, p0, v0, a0, z):
    qz, qzz, q0 = manifold.snap_energy_components(p0, v0, a0, z)
    zf = np.asarray(z).reshape(15)
    energy = float(zf @ qzz @ zf + 2.0*qz @ zf + q0)
    jerk = manifold.evaluate(p0, v0, a0, z, np.linspace(0.0, manifold.horizon, 41))[3]
    return energy, float(np.max(np.linalg.norm(jerk, axis=1)))


class FlatSafeFlowPlanner(_FlowBasePlanner):
    """Batched flow proposal, Snap-HOCBF certification, and composite selection."""

    name = "flatsafeflow"
    display_name = "FlatSafeFlow"

    def __init__(self, policy: ConditionalFlowPolicy,
                 config: FlatSafeFlowConfig | None = None, device="cpu"):
        self.config = config or FlatSafeFlowConfig()
        super().__init__(policy, device=device, noise_scale=self.config.noise_scale,
                         num_ode_steps=self.config.num_ode_steps,
                         num_samples=self.config.num_samples, seed=self.config.seed,
                         structured_noise=self.config.structured_noise)
        self.manifold = BernsteinManifold(horizon=self.config.horizon, n_eval=41)
        self.projector = SnapHOCBFProjector(
            self.manifold, lambda_snap=self.config.lambda_snap,
            v_max=self.config.v_max, a_max=self.config.a_max,
            z_min=self.config.z_min, z_max=self.config.z_max,
            drone_radius=self.config.drone_radius, buffer=self.config.buffer,
            gamma1=self.config.gamma1, gamma2=self.config.gamma2,
            eps_psi=self.config.eps_psi, active_distance=self.config.active_distance,
            n_colloc=17, cert_horizon=self.config.cert_horizon,
            use_accel_tube_in_qp=self.config.use_accel_tube_in_qp,
            lambda_terminal=self.config.lambda_terminal,
            lambda_pos=self.config.lambda_pos,
            custom_W=self.config.custom_W,
            tracking_error_bound=self.config.tracking_error_bound,
            hocbf_tube_mode=self.config.hocbf_tube_mode,
            terminal_drift_bound=self.config.terminal_drift_bound)
        self.waypoint_projector = EuclideanWaypointCBF(
            drone_radius=self.config.drone_radius, buffer=self.config.buffer)
        self._last_certified_bernstein = None

    def reset(self):
        super().reset()
        self._last_certified_bernstein = None

    def _brake(self, p0, v0, a0, low, high, obstacles, t_now, extra, elapsed):
        z, fb_feasible, fb_kind, fb_det = certified_fallback_plan(
            self.manifold, self.projector, p0, v0, a0, obstacles,
            (low, high), t_now,
            prev_bernstein_state=self._last_certified_bernstein,
            include_envelope=True,
            use_dynamic_hocbf=self.config.use_dynamic_hocbf,
            use_inter_sample_margin=self.config.use_inter_sample_margin)
        samples = self.manifold.evaluate(p0, v0, a0, z, self.manifold.t_grid)[0]
        traj_fn = make_bernstein_traj_fn(self.manifold, p0, v0, a0, z, t_now, 0.0)
        extra.update(
            fallback=True, fallback_kind=fb_kind, n_feasible=0,
            solver_feasible=False,
            continuous_envelope=bool(fb_det["continuous_envelope"]),
            continuous_clearance=bool(fb_det["continuous_clearance"]),
            continuous_hocbf=bool(fb_det["continuous_hocbf"]),
            exec_geom_certified=bool(fb_det["exec_geom_certified"]),
            exec_hocbf_certified=bool(fb_det["exec_hocbf_certified"]),
            full_geom_certified=bool(fb_det["full_geom_certified"]),
            full_hocbf_certified=bool(fb_det["full_hocbf_certified"]),
            exec_horizon_certified=bool(fb_det["exec_horizon_certified"]),
            full_horizon_certified=bool(fb_det["full_horizon_certified"]),
        )
        extra.setdefault("certificate_failures", [])
        brake_energy, brake_jerk = _trajectory_diagnostics(self.manifold, p0, v0, a0, z)
        extra.update(
            braking_snap_energy=brake_energy,
            braking_peak_ref_jerk=brake_jerk,
            proj_snap_energy=None,
            proj_peak_ref_jerk=None,
            proj_delta_l2=None,
            proj_delta_W=None,
            proj_terminal_drift_m=None,
        )
        result = PlanResult(traj_fn, [np.asarray(samples).copy()], np.asarray(samples).copy(),
                            elapsed, bool(fb_feasible), extra)
        self.last_plan = result
        return result

    def _plan_waypoints(self, obs, state, local_obstacles, goal_pos, t_now,
                        arena_bounds, start):
        if self.policy.action_mode != "waypoints":
            raise ValueError("use_flat_manifold=False requires action_mode='waypoints'")
        low, high = _arena_bounds(arena_bounds)
        p0, v0, a0 = stitched_anchor(state, self.last_plan.traj_fn
                                     if self.last_plan is not None else None, t_now)
        yaw = float(yaw_from_quat(state.q))
        cond = self._condition(obs)
        ode_start = time.perf_counter()
        u = self._sample(cond)
        with torch.no_grad():
            z_ego = self.policy.decode_action(u).cpu().numpy().reshape(-1, 5, 3)
        ode_ms = (time.perf_counter() - ode_start) * 1000.0
        obstacles = obstacles_at_horizon(local_obstacles, t_now)
        candidates = self._ego_to_world(z_ego, state.p, yaw)
        goal = np.asarray(goal_pos, dtype=np.float64)
        cert_start = time.perf_counter()

        def cost(z):
            smoothness = float(np.sum(np.diff(z, n=2, axis=0) ** 2))
            clearance = sum(max(float(np.max(obstacle.inflated_radius(
                self.waypoint_times, self.config.drone_radius, self.config.buffer)
                - np.linalg.norm(z - obstacle.position(self.waypoint_times), axis=1))), 0.0) ** 2
                for obstacle in obstacles)
            bounds = float(np.sum(np.maximum(low[None, :] + 0.45 - z, 0.0) ** 2
                                  + np.maximum(z - (high[None, :] - 0.45), 0.0) ** 2))
            return float(np.sum((z[-1] - goal) ** 2)) + 20.0 * clearance + smoothness + 20.0 * bounds

        ranked = sorted(candidates, key=cost)
        accepted = []
        for z in ranked[:max(1, self.config.n_certify)]:
            projected, info = self.waypoint_projector.project(z, obstacles)
            if info["feasible"]:
                accepted.append((cost(projected), projected))
        cert_ms = (time.perf_counter() - cert_start) * 1000.0
        select_start = time.perf_counter()
        if not accepted:
            select_ms = (time.perf_counter() - select_start) * 1000.0
            return self._brake(p0, v0, a0, low, high, obstacles, t_now,
                               {"ode_time_ms": ode_ms, "cert_time_ms": cert_ms,
                                "select_time_ms": select_ms, "n_obstacles": len(obstacles)},
                               (time.perf_counter() - start) * 1000.0)
        _, projected = min(accepted, key=lambda item: item[0])
        select_ms = (time.perf_counter() - select_start) * 1000.0
        traj_fn = _make_waypoint_traj_fn(p0, v0, projected, self.waypoint_times, t_now, 0.0)
        elapsed = (time.perf_counter() - start) * 1000.0
        result = PlanResult(traj_fn, [c.copy() for c in candidates], projected.copy(), elapsed, True,
                            {"fallback": False, "n_feasible": len(accepted),
                             "n_obstacles": len(obstacles), "ode_time_ms": ode_ms,
                             "cert_time_ms": cert_ms, "select_time_ms": select_ms,
                             "n_nfe": 2*self.config.num_ode_steps,
                             "n_generated": len(candidates),
                             "n_certified_attempted": len(ranked[:max(1, self.config.n_certify)])
                             if self.config.use_projection else 0,
                             "solver_feasible": True, "continuous_clearance": False,
                             "continuous_hocbf": False, "exec_horizon_certified": False,
                             "full_horizon_certified": False, "certificate_failures": [],
                             "proj_delta_l2": 0.0, "proj_delta_W": 0.0,
                             "raw_snap_energy": 0.0, "proj_snap_energy": 0.0,
                             "raw_peak_ref_jerk": 0.0, "proj_peak_ref_jerk": 0.0,
                             "pairwise_div_raw_m": 0.0, "eff_candidates_raw": len(candidates),
                             "distinct_detour_classes_raw": 0,
                             "pairwise_div_proj_m": 0.0, "eff_candidates_proj": len(accepted)})
        self.last_plan = result
        return result

    def plan(self, obs, state, local_obstacles, goal_pos, t_now,
             arena_bounds=None) -> PlanResult:
        if not self.config.use_flat_manifold:
            return self._plan_waypoints(obs, state, local_obstacles, goal_pos,
                                        t_now, arena_bounds, time.perf_counter())
        if self.policy.action_mode != "bernstein":
            raise ValueError("use_flat_manifold=True requires action_mode='bernstein'")
        start = time.perf_counter()
        low, high = _arena_bounds(arena_bounds)
        p0, v0, a0 = stitched_anchor(state, self.last_plan.traj_fn
                                     if self.last_plan is not None else None, t_now)
        yaw = float(yaw_from_quat(state.q))
        obstacles = obstacles_at_horizon(local_obstacles, t_now)
        cond = self._condition(obs)
        ode_start = time.perf_counter()
        with torch.no_grad():
            u = self.policy.flow.sample(
                cond, self.config.num_samples, self.config.num_ode_steps,
                self.config.noise_scale, generator=self._generator,
                structured_noise=self.config.structured_noise)
            z_ego = self.policy.decode_action(u).cpu().numpy().reshape(-1, 5, 3)
        ode_ms = (time.perf_counter() - ode_start) * 1000.0
        z_candidates = self._ego_to_world(z_ego, state.p, yaw)
        goal = np.asarray(goal_pos, dtype=np.float64)
        weights = {"goal": 1.0, "snap": self.config.lambda_snap * 0.002,
                   "clearance": 8.0, "reference": 0.01}
        ranked = sorted((evaluate_trajectory_cost(
            self.manifold, p0, v0, a0, z, goal, obstacles, arena_min=low,
            arena_max=high, weights=weights), i, z)
            for i, z in enumerate(z_candidates))
        cert_start = time.perf_counter()
        certified = []
        projected_candidates = []
        to_process = (ranked[:max(1, self.config.n_certify)]
                      if self.config.use_projection else ranked[:1])
        for _, index, z in to_process:
            if self.config.use_projection:
                projected, info = self.projector.project(
                    p0, v0, a0, z, obstacles,
                    use_snap_metric=self.config.use_snap_metric,
                    use_dynamic_hocbf=self.config.use_dynamic_hocbf,
                    use_inter_sample_margin=self.config.use_inter_sample_margin,
                    max_outer=self.config.max_outer,
                    arena_bounds=(low, high),
                    check_full_horizon=False)
            else:
                projected = np.asarray(z, dtype=np.float64).reshape(5, 3).copy()
                det = verify_detailed(self.projector, p0, v0, a0, projected, obstacles,
                                      True, self.config.use_dynamic_hocbf,
                                      self.config.use_inter_sample_margin,
                                      cert_horizon=self.config.cert_horizon,
                                      arena_bounds=(low, high))
                raw_energy, raw_jerk = _trajectory_diagnostics(
                    self.manifold, p0, v0, a0, projected)
                info = {"feasible": det["exec_horizon_certified"],
                        "solver_feasible": False,
                        "certificate_failures": det["errors"],
                        "continuous_envelope": det["continuous_envelope"],
                        "continuous_clearance": det["continuous_clearance"],
                        "continuous_hocbf": det["continuous_hocbf"],
                        "exec_geom_certified": det["exec_geom_certified"],
                        "exec_hocbf_certified": det["exec_hocbf_certified"],
                        "full_geom_certified": det["full_geom_certified"],
                        "full_hocbf_certified": det["full_hocbf_certified"],
                        "exec_horizon_certified": det["exec_horizon_certified"],
                        "full_horizon_certified": det["full_horizon_certified"],
                        "cert_horizon": det["cert_horizon"],
                        "full_linear_clearance": det["full_linear_clearance"],
                        "delta_z_l2": 0.0, "delta_z_W": 0.0, "proj_terminal_drift_m": 0.0,
                        "raw_snap_energy": raw_energy, "proj_snap_energy": raw_energy,
                        "raw_peak_jerk": raw_jerk, "proj_peak_jerk": raw_jerk}
            projected_candidates.append(np.asarray(projected).reshape(5, 3))
            certified.append((index, z, np.asarray(projected, dtype=np.float64).reshape(5, 3), info))
        cert_ms = (time.perf_counter() - cert_start) * 1000.0
        select_start = time.perf_counter()
        feasible = [(evaluate_trajectory_cost(
            self.manifold, p0, v0, a0, projected, goal, obstacles, z_ref=raw,
            arena_min=low, arena_max=high, weights=weights), index, raw, projected, info)
            for index, raw, projected, info in certified if info["feasible"]]
        failures = [failure for _, _, _, info in certified
                    for failure in info.get("certificate_failures", [])]
        raw_stats = _candidate_diversity_stats(self.manifold, p0, v0, a0, z_candidates)
        projected_stats = _candidate_diversity_stats(
            self.manifold, p0, v0, a0, projected_candidates) if self.config.use_projection else {
                "pairwise_div_m": raw_stats["pairwise_div_m"],
                "eff_candidates": raw_stats["eff_candidates"]}
        default_info = {"solver_feasible": False, "continuous_envelope": False,
                        "continuous_clearance": False, "continuous_hocbf": False,
                        "exec_geom_certified": False, "exec_hocbf_certified": False,
                        "full_geom_certified": False, "full_hocbf_certified": False,
                        "exec_horizon_certified": False, "full_horizon_certified": False,
                        "delta_z_l2": None, "delta_z_W": None,
                        "proj_snap_energy": None, "proj_peak_jerk": None,
                        "full_linear_clearance": True}
        extra = {"ode_time_ms": ode_ms, "cert_time_ms": cert_ms,
                 "n_obstacles": len(obstacles), "n_nfe": 2 * self.config.num_ode_steps,
                 "n_generated": len(z_candidates),
                 "n_certified_attempted": len(certified) if self.config.use_projection else 0,
                 "certificate_failures": failures,
                 "pairwise_div_raw_m": raw_stats["pairwise_div_m"],
                 "eff_candidates_raw": raw_stats["eff_candidates"],
                 "distinct_detour_classes_raw": raw_stats["distinct_detour_classes"],
                 "pairwise_div_proj_m": projected_stats["pairwise_div_m"],
                 "eff_candidates_proj": projected_stats["eff_candidates"],
                 "braking_snap_energy": None}
        if not feasible and self.config.use_projection:
            top_raw_energy, top_raw_jerk = _trajectory_diagnostics(
                self.manifold, p0, v0, a0, ranked[0][2])
            extra.update(raw_snap_energy=top_raw_energy, raw_peak_ref_jerk=top_raw_jerk)
            extra["select_time_ms"] = (time.perf_counter() - select_start) * 1000.0
            return self._brake(p0, v0, a0, low, high, obstacles, t_now, extra,
                               (time.perf_counter() - start) * 1000.0)
        if feasible:
            _, index, raw_selected, selected, info = min(feasible, key=lambda item: item[0])
            is_feasible = True
            if self.config.use_projection and info.get("full_horizon_certified") is None:
                full_det = verify_detailed(
                    self.projector, p0, v0, a0, selected, obstacles,
                    True, self.config.use_dynamic_hocbf,
                    self.config.use_inter_sample_margin,
                    cert_horizon=None, arena_bounds=(low, high),
                    require_continuous_hocbf=self.projector.require_continuous_hocbf)
                s_ok = bool(info["solver_feasible"])
                info["full_geom_certified"] = bool(s_ok and full_det["exec_geom_certified"])
                info["full_hocbf_certified"] = bool(s_ok and full_det["exec_hocbf_certified"])
                info["full_horizon_certified"] = bool(s_ok and full_det["full_horizon_certified"])
            self._last_certified_bernstein = (float(t_now), p0.copy(), v0.copy(), a0.copy(), selected.copy())
        else:
            # use_projection=False: execute top-ranked raw candidate even if uncertified.
            index, raw_selected, selected, info = certified[0]
            is_feasible = False
        sel_raw_energy, sel_raw_jerk = _trajectory_diagnostics(
            self.manifold, p0, v0, a0, raw_selected)
        extra.update({key: info[key] for key in default_info})
        extra.update(raw_snap_energy=sel_raw_energy, raw_peak_ref_jerk=sel_raw_jerk,
                     proj_delta_l2=info["delta_z_l2"], proj_delta_W=info["delta_z_W"],
                     proj_terminal_drift_m=info.get("proj_terminal_drift_m"),
                     proj_snap_energy=info["proj_snap_energy"],
                     proj_peak_ref_jerk=info["proj_peak_jerk"])
        extra["select_time_ms"] = (time.perf_counter() - select_start) * 1000.0
        extra["n_feasible"] = len(feasible)
        extra["fallback"] = False
        extra["fallback_kind"] = "none"
        extra["certificate"] = info
        extra["selected_index"] = index
        samples = self.manifold.evaluate(p0, v0, a0, selected, self.manifold.t_grid)[0]
        candidates_world = [self.manifold.evaluate(p0, v0, a0, z, self.manifold.t_grid)[0]
                            for z in z_candidates]
        traj_fn = make_bernstein_traj_fn(self.manifold, p0, v0, a0, selected, t_now, 0.0)
        elapsed = (time.perf_counter() - start) * 1000.0
        result = PlanResult(traj_fn, [np.asarray(x).copy() for x in candidates_world],
                            np.asarray(samples).copy(), elapsed, is_feasible, extra)
        self.last_plan = result
        return result


def _arena_bounds(arena_bounds):
    if arena_bounds is None:
        return np.array([-2.5, -9.0, 0.25], dtype=np.float64), np.array([30.0, 9.0, 6.5], dtype=np.float64)
    low, high = arena_bounds
    return np.asarray(low, dtype=np.float64), np.asarray(high, dtype=np.float64)
