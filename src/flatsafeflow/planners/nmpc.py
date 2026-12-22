"""Receding-horizon Bernstein MPC with CasADi/IPOPT and analytical SciPy backends."""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import minimize

from flatsafeflow.math.bernstein import BernsteinManifold

from .base import (BasePlanner, PlanResult, make_bernstein_traj_fn,
                   make_braking_bernstein, obstacles_at_horizon, stitched_anchor)


class NMPCPlanner(BasePlanner):
    name = "nmpc"

    @property
    def display_name(self) -> str:
        return "NMPC (CasADi/IPOPT)" if self.backend == "casadi" else "NMPC (SciPy/L-BFGS-B)"

    def __init__(self, backend="casadi", horizon=1.6, max_obs=6, n_colloc=17,
                 v_max=6.0, a_max=12.0, **kwargs):
        if backend not in ("casadi", "scipy"):
            raise ValueError("backend must be 'casadi' or 'scipy'")
        if max_obs != 6:
            raise ValueError("the reusable CasADi graph requires max_obs=6")
        self.requested_backend = backend
        self.backend = backend
        self.manifold = BernsteinManifold(horizon=horizon, n_eval=n_colloc)
        self.max_obs = max_obs
        self.n_colloc = n_colloc
        self.v_max, self.a_max = float(v_max), float(a_max)
        self.times = self.manifold.t_grid
        self.Pa = [x.reshape(n_colloc * 3, 9) for x in self.manifold.Phi_anchor]
        self.Pf = [x.reshape(n_colloc * 3, 15) for x in self.manifold.Phi_free]
        # Exact integrated snap quadratic form: E_snap = z^T Q_zz z + 2 (Q_za a)^T z + const
        self.qzz = self.manifold._Q_zz_exact.copy()
        w_sqrt = np.sqrt(0.5 * self.manifold.horizon * self.manifold._quad_weights)[:, None, None]
        quad_A = np.stack([np.kron(row[:3][None, :], np.eye(3))
                           for row in self.manifold._quad_B])  # (8, 3, 9)
        S_w = (w_sqrt * self.manifold._quad_S).reshape(-1, 15)
        A_w = (w_sqrt * quad_A).reshape(-1, 9)
        self.Q_za = S_w.T @ A_w  # (15, 9)
        self._check_times = np.linspace(0.0, self.manifold.horizon, 41)
        self._solver = None
        self.reset()
        if backend == "casadi":
            try:
                self._compile_casadi()
            except Exception as exc:
                self.backend = "scipy"
                self.compile_fallback = f"{type(exc).__name__}: {exc}"

    def reset(self):
        super().reset()
        self.previous_z = None
        self.previous_v_end = np.zeros(3)
        self.last_solve_info = {}

    def _compile_casadi(self):
        import casadi as ca
        self.ca = ca
        n = self.n_colloc
        z = ca.MX.sym("z", 15)
        # 9 params per obstacle slot: [pos(3), vel(3), r_base(1), uncertainty_v(1), active(1)]
        parameters = ca.MX.sym("parameters", 9 + 3 + self.max_obs * 9)
        anchors = parameters[:9]
        goal = parameters[9:12]
        obstacle_params = ca.transpose(ca.reshape(parameters[12:], 9, self.max_obs))
        p = ca.transpose(ca.reshape(ca.DM(self.Pa[0]) @ anchors + ca.DM(self.Pf[0]) @ z, 3, n))
        v = ca.transpose(ca.reshape(ca.DM(self.Pa[1]) @ anchors + ca.DM(self.Pf[1]) @ z, 3, n))
        a = ca.transpose(ca.reshape(ca.DM(self.Pa[2]) @ anchors + ca.DM(self.Pf[2]) @ z, 3, n))
        qz = ca.DM(self.Q_za) @ anchors
        snap = ca.mtimes([z.T, ca.DM(self.qzz), z]) + 2.0 * ca.dot(qz, z)
        goal_row = ca.transpose(goal)
        objective = (10.0 * ca.sumsqr(p[n - 1, :] - goal_row)
                     + 0.08 * ca.sumsqr(p - ca.repmat(goal_row, n, 1))
                     + 0.002 * snap + 0.002 * ca.sumsqr(v) + 0.001 * ca.sumsqr(a))
        for i in range(self.max_obs):
            op = ca.transpose(obstacle_params[i, :])
            active = op[8]
            for k in range(1, n):
                delta = p[k, :] - ca.transpose(op[0:3]) - self.times[k] * ca.transpose(op[3:6])
                radius = op[6] + 0.26 + op[7] * self.times[k]
                violation = ca.fmax(radius + 0.04 - ca.sqrt(ca.sumsqr(delta) + 1e-10), 0.0)
                objective += 40.0 * active * violation ** 2
        # Constrain only free future knots k = 1..n-1 so fixed anchor k=0 never triggers infeasibility.
        m = n - 1
        constraints = [ca.vec(v[1:, :]), ca.vec(a[1:, :]), p[1:, 2]]
        lower = [-self.v_max * np.ones(3 * m), -self.a_max * np.ones(3 * m),
                 np.full(m, 0.55)]
        upper = [self.v_max * np.ones(3 * m), self.a_max * np.ones(3 * m),
                 np.full(m, 5.9)]
        self._casadi_lb = np.concatenate(lower)
        self._casadi_ub = np.concatenate(upper)
        self._casadi_params = parameters
        self._casadi_x = z
        self._casadi_solver = ca.nlpsol(
            "fsf_nmpc", "ipopt",
            {"x": z, "f": objective, "g": ca.vertcat(*constraints), "p": self._casadi_params},
            {"ipopt.sb": "yes", "ipopt.print_level": 0, "print_time": 0,
             "ipopt.max_iter": 40, "ipopt.tol": 1e-3})

    def _warm_start(self, p0, v0, a0, goal, low, high):
        if self.previous_z is not None:
            shifted = self.previous_z + 0.05 * np.tile(self.previous_v_end, 5)
            if np.all(np.isfinite(shifted)):
                return shifted
        delta = goal - p0
        distance = float(np.linalg.norm(delta))
        step = min(distance, 0.6 * self.v_max * self.manifold.horizon)
        target = p0 + delta * (step / max(distance, 1e-12))
        times = np.linspace(0.0, self.manifold.horizon, 5)
        u = times / self.manifold.horizon
        s = u * u * (3.0 - 2.0 * u)
        wps = p0[None, :] + s[:, None] * (target - p0)[None, :]
        wps = np.clip(wps, low + 0.45, high - 0.45)
        wps[:, 2] = np.clip(wps[:, 2], 0.8, 5.4)
        return self.manifold.fit_free_control_points(p0, v0, a0, wps, times, snap_reg=1e-4).reshape(15)

    def _scipy_solve(self, p0, v0, a0, goal, obstacles, z_init, low, high):
        anchor = self.manifold.anchors(p0, v0, a0).reshape(9)
        pa0, pf0 = self.Pa[0], self.Pf[0]
        pa1, pf1 = self.Pa[1], self.Pf[1]
        pa2, pf2 = self.Pa[2], self.Pf[2]
        pf0_3 = pf0.reshape(self.n_colloc, 3, 15)
        pf1_3 = pf1.reshape(self.n_colloc, 3, 15)
        pf2_3 = pf2.reshape(self.n_colloc, 3, 15)
        base_p = (pa0 @ anchor).reshape(self.n_colloc, 3)
        base_v = (pa1 @ anchor).reshape(self.n_colloc, 3)
        base_a = (pa2 @ anchor).reshape(self.n_colloc, 3)
        qz = self.Q_za @ anchor
        obs_precomp = [
            (obs.position(self.times), obs.inflated_radius(self.times, 0.20, 0.06))
            for obs in obstacles
        ]

        def objective(z):
            p = base_p + (pf0 @ z).reshape(self.n_colloc, 3)
            v = base_v + (pf1 @ z).reshape(self.n_colloc, 3)
            a = base_a + (pf2 @ z).reshape(self.n_colloc, 3)
            value = (10.0 * float(np.sum((p[-1] - goal) ** 2))
                     + 0.08 * float(np.sum((p - goal) ** 2))
                     + 0.002 * float(z @ self.qzz @ z + 2.0 * qz @ z)
                     + 0.002 * float(np.sum(v ** 2))
                     + 0.001 * float(np.sum(a ** 2)))
            gradient = (20.0 * (pf0[-3:].T @ (p[-1] - goal))
                        + 0.16 * (pf0.T @ (p - goal).reshape(-1))
                        + 0.004 * (self.qzz @ z + qz)
                        + 0.004 * (pf1.T @ v.reshape(-1))
                        + 0.002 * (pf2.T @ a.reshape(-1)))
            # Smooth quadratic-hinge velocity & acceleration norm limits on k=1..n-1
            for vals, pf_3, limit, weight in ((v[1:], pf1_3[1:], self.v_max, 0.25),
                                              (a[1:], pf2_3[1:], self.a_max, 0.10)):
                viol = np.maximum(np.sum(vals ** 2, axis=1) - limit ** 2, 0.0)
                if np.any(viol > 0.0):
                    value += weight * float(np.sum(viol ** 2))
                    gradient += 4.0 * weight * np.einsum("k,ki,kij->j", viol, vals, pf_3)
            # Altitude & arena bounds on k=1..n-1
            p_fut = p[1:]
            pf0_fut = pf0_3[1:]
            pz_fut = pf0_fut[:, 2, :]
            z_low = np.maximum(0.55 - p_fut[:, 2], 0.0)
            z_high = np.maximum(p_fut[:, 2] - 5.9, 0.0)
            if np.any(z_low > 0.0) or np.any(z_high > 0.0):
                value += 40.0 * float(np.sum(z_low ** 2 + z_high ** 2))
                gradient += 80.0 * (pz_fut.T @ (z_high - z_low))
            b_low = np.maximum((low + 0.45)[None, :] - p_fut, 0.0)
            b_high = np.maximum(p_fut - (high - 0.45)[None, :], 0.0)
            if np.any(b_low > 0.0) or np.any(b_high > 0.0):
                value += 25.0 * float(np.sum(b_low ** 2 + b_high ** 2))
                gradient += 50.0 * np.einsum("ki,kij->j", b_high - b_low, pf0_fut)
            # Dynamic obstacle clearance penalties on k=1..n-1
            for obs_pos, obs_rad in obs_precomp:
                delta = p_fut - obs_pos[1:]
                dist = np.sqrt(np.sum(delta ** 2, axis=1) + 1e-10)
                viol = np.maximum(obs_rad[1:] + 0.04 - dist, 0.0)
                if np.any(viol > 0.0):
                    value += 40.0 * float(np.sum(viol ** 2))
                    coeff = -80.0 * viol / dist
                    gradient += np.einsum("k,ki,kij->j", coeff, delta, pf0_fut)
            return float(value), gradient

        result = minimize(objective, np.asarray(z_init, dtype=np.float64).reshape(15),
                          jac=True, method="L-BFGS-B",
                          options={"maxiter": 45, "ftol": 1e-9, "gtol": 1e-5})
        z_opt = result.x
        ok = bool(np.all(np.isfinite(z_opt)) and (result.success or result.nit > 0))
        return z_opt, {"success": ok, "message": str(result.message),
                       "nit": int(result.nit), "fun": float(result.fun)}

    def plan(self, obs, state, local_obstacles, goal_pos, t_now,
             arena_bounds=None) -> PlanResult:
        start = time.perf_counter()
        goal = np.asarray(goal_pos, dtype=np.float64)
        low, high = (arena_bounds if arena_bounds is not None else
                     (np.array([-2.5, -9.0, 0.25]), np.array([30.0, 9.0, 6.5])))
        low, high = np.asarray(low, dtype=np.float64), np.asarray(high, dtype=np.float64)
        prev = self.last_plan.traj_fn if self.last_plan is not None else None
        p0, v0, a0 = stitched_anchor(state, prev, t_now)
        obstacles = sorted(
            obstacles_at_horizon(local_obstacles, t_now),
            key=lambda o: float(np.linalg.norm(o.position(0.0) - p0) - o.radius),
        )
        z_init = self._warm_start(p0, v0, a0, goal, low, high)
        solved = False
        used_backend = "none"
        solver_status = "not_run"
        fallback_reason = None
        iterations = 0
        n_obs_total = len(obstacles)
        n_obs_used = min(n_obs_total, self.max_obs) if self.backend == "casadi" else n_obs_total
        info: dict = {}
        if self.backend == "casadi":
            try:
                slots = np.zeros((self.max_obs, 9), dtype=np.float64)
                for i, obstacle in enumerate(obstacles[:self.max_obs]):
                    slots[i, :3] = obstacle.position(0.0)
                    slots[i, 3:6] = obstacle.vel
                    slots[i, 6] = obstacle.inflated_radius(0.0, 0.0, 0.0)
                    slots[i, 7] = obstacle.uncertainty_v
                    slots[i, 8] = 1.0
                params = np.concatenate([self.manifold.anchors(p0, v0, a0).reshape(9),
                                         goal, slots.reshape(-1)])
                solution = self._casadi_solver(x0=z_init.reshape(15), p=params,
                                               lbg=self._casadi_lb, ubg=self._casadi_ub)
                z = np.asarray(solution["x"], dtype=np.float64).reshape(15)
                stats = self._casadi_solver.stats()
                iterations = int(stats.get("iter_count", 0))
                solver_status = str(stats.get("return_status", "unknown"))
                info = {"success": bool(stats["success"]),
                        "iterations": iterations,
                        "status": solver_status}
                solved = bool(np.all(np.isfinite(z)))
                if solved:
                    used_backend = "casadi_ipopt"
                else:
                    fallback_reason = "casadi_nonfinite_solution"
            except Exception as exc:
                fallback_reason = f"{type(exc).__name__}: {exc}"
                self.last_solve_info = {"casadi_error": fallback_reason}
        if not solved:
            n_obs_used = n_obs_total
            z, info = self._scipy_solve(p0, v0, a0, goal, obstacles, z_init, low, high)
            iterations = int(info.get("nit", 0))
            solver_status = str(info.get("message", "unknown"))
            used_backend = ("scipy_lbfgsb_fallback"
                            if self.requested_backend == "casadi" else "scipy_lbfgsb")
            if self.requested_backend == "casadi" and fallback_reason is None:
                fallback_reason = getattr(self, "compile_fallback", "casadi_compile_failed")
        if not np.all(np.isfinite(z)):
            z = make_braking_bernstein(self.manifold, p0, v0, a0, low, high).reshape(15)
            info = {**info, "finite_fallback": True, "success": False}
            used_backend = "braking_fallback"
            fallback_reason = "nonfinite_solution"
        samples = self.manifold.evaluate(p0, v0, a0, z, self.check_times)[0]
        feasible = bool(info.get("success", False))
        if not feasible:
            z = make_braking_bernstein(self.manifold, p0, v0, a0, low, high).reshape(15)
            samples = self.manifold.evaluate(p0, v0, a0, z, self.check_times)[0]
            used_backend = "braking_fallback"
            if fallback_reason is None:
                fallback_reason = f"solver_unsuccessful: {solver_status}"
        traj_fn = make_bernstein_traj_fn(self.manifold, p0, v0, a0, z, t_now)
        elapsed = (time.perf_counter() - start) * 1000.0
        result = PlanResult(
            traj_fn, [np.asarray(samples).copy()], np.asarray(samples).copy(),
            elapsed, feasible,
            {
                "backend": used_backend,
                "requested_backend": self.requested_backend,
                "used_backend": used_backend,
                "solver_status": solver_status,
                "fallback_reason": fallback_reason,
                "iterations": iterations,
                "n_obstacles_total": n_obs_total,
                "n_obstacles_used": n_obs_used,
                "n_obstacles_dropped": max(0, n_obs_total - n_obs_used),
                "info": info,
                "fallback": not feasible,
                "n_nfe": 0,
                "n_generated": 1,
                "n_certified_attempted": 0,
            })
        self.last_plan = result
        if feasible:
            self.previous_z = np.asarray(z, dtype=np.float64).reshape(15).copy()
            self.previous_v_end = np.asarray(
                self.manifold.evaluate(p0, v0, a0, z, self.manifold.horizon)[1], dtype=np.float64)
        else:
            self.previous_z = None
        self.last_solve_info = info
        return result

    @property
    def check_times(self):
        return self._check_times
