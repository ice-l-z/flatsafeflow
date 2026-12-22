"""Continuous-time dynamic HOCBF, snap-metric projection, and safe baselines."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import LinearConstraint, linprog, minimize, nnls

from .bernstein import BernsteinManifold, SnapWhitener


@dataclass
class ObstacleSphere:
    pos: np.ndarray
    vel: np.ndarray
    radius: float
    max_accel: float = 1.0
    uncertainty_v: float = 0.15
    uncertainty_p: float = 0.0
    latency: float = 0.0
    shape_offsets: tuple[np.ndarray, np.ndarray] | None = None
    is_dynamic: bool | None = None

    def __post_init__(self):
        self.pos = np.asarray(self.pos, dtype=np.float64)
        self.vel = np.asarray(self.vel, dtype=np.float64)
        if self.pos.shape != (3,) or self.vel.shape != (3,):
            raise ValueError("obstacle pos/vel must have shape (3,)")
        if (self.radius < 0.0 or self.max_accel < 0.0 or self.uncertainty_v < 0.0
                or self.uncertainty_p < 0.0 or self.latency < 0.0):
            raise ValueError("obstacle parameters must be nonnegative")

    def position(self, t: float | np.ndarray) -> np.ndarray:
        tt = np.asarray(t, dtype=np.float64) + self.latency
        return self.pos + (tt[..., None] * self.vel if tt.ndim > 0 else self.vel * float(tt))

    def inflated_radius(self, t: float | np.ndarray, drone_radius: float = 0.15,
                        buffer: float = 0.05) -> float | np.ndarray:
        t = np.asarray(t, dtype=np.float64)
        return (self.radius + drone_radius + buffer + self.uncertainty_p
                + self.uncertainty_v * (t + self.latency))


@dataclass
class BarrierEvaluation:
    h: float
    h_dot: float
    h_ddot: float
    psi1: float
    psi2: float


def box_to_closest_sphere(center: np.ndarray, half_extents: np.ndarray,
                          vel: np.ndarray | None = None, **kwargs) -> ObstacleSphere:
    """Exact closest-sphere proxy for an axis-aligned box (touch-conservative)."""
    return ObstacleSphere(np.asarray(center, dtype=np.float64),
                          np.zeros(3) if vel is None else np.asarray(vel, dtype=np.float64),
                          float(np.linalg.norm(half_extents)), **kwargs)


def capsule_to_closest_sphere(start: np.ndarray, end: np.ndarray, radius: float,
                              vel: np.ndarray | None = None, **kwargs) -> list[ObstacleSphere]:
    """Cover a capsule by overlapping closest spheres at spacing <= 2*radius."""
    start, end = np.asarray(start), np.asarray(end)
    length = float(np.linalg.norm(end - start))
    n = max(1, int(math.ceil(length / max(2.0 * radius, 1e-9))))
    v = np.zeros(3) if vel is None else np.asarray(vel, dtype=np.float64)
    return [ObstacleSphere(c, v, radius, **kwargs) for c in np.linspace(start, end, n + 1)]


def evaluate_dynamic_hocbf(p: np.ndarray, v: np.ndarray, a: np.ndarray,
                           obstacle: ObstacleSphere, t: float, gamma1: float = 1.0,
                           gamma2: float = 1.0, drone_radius: float = 0.15,
                           buffer: float = 0.05) -> BarrierEvaluation:
    """Exact squared-distance barrier and its first two derivatives (Theorem 2)."""
    d = p - obstacle.position(t)
    dv = v - obstacle.vel
    R = obstacle.inflated_radius(t, drone_radius, buffer)
    sigma = obstacle.uncertainty_v
    h = float(d @ d - R * R)
    h_dot = float(2.0 * d @ dv - 2.0 * R * sigma)
    h_ddot = float(2.0 * dv @ dv + 2.0 * d @ a - 2.0 * sigma * sigma)
    psi1 = h_dot + gamma1 * h
    psi2 = h_ddot + (gamma1 + gamma2) * h_dot + gamma1 * gamma2 * h
    return BarrierEvaluation(h, h_dot, h_ddot, psi1, psi2)


def h_second_derivative_bound(v_max: float, obstacle: ObstacleSphere,
                              a_max: float, active_distance: float) -> float:
    """L_2,j from Theorem 2, including uncertainty radius growth."""
    return (2.0 * (v_max + np.linalg.norm(obstacle.vel)) ** 2
            + 2.0 * active_distance * (a_max + obstacle.max_accel)
            + 2.0 * obstacle.uncertainty_v ** 2)


def inter_sample_margin(dt: float, v_max: float, obstacle: ObstacleSphere,
                        a_max: float, active_distance: float) -> float:
    return dt * dt / 8.0 * h_second_derivative_bound(v_max, obstacle, a_max, active_distance)


def dynamic_hocbf_gradients(manifold: BernsteinManifold, p0: np.ndarray, v0: np.ndarray,
                            a0: np.ndarray, z: np.ndarray, obstacle: ObstacleSphere,
                            t: float, gamma1: float = 1.0, gamma2: float = 1.0,
                            drone_radius: float = 0.15, buffer: float = 0.05
                            ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Analytic gradients of h, h_dot, h_ddot, psi2, each shape (15,).

    P, V and A are the exact (3, 15) free-control maps at the query time.
    """
    from .bernstein import _basis_derivative
    p, v, a, _, _ = manifold.evaluate(p0, v0, a0, z, t)
    maps = []
    for k in range(3):
        B = _basis_derivative(manifold.degree, t / manifold.horizon, k) / manifold.horizon ** k
        maps.append(np.kron(B[3:][None, :], np.eye(3)))
    P, V, A = maps
    d, dv = p - obstacle.position(t), v - obstacle.vel
    grad_h = 2.0 * (d @ P)
    grad_h_dot = 2.0 * (dv @ P) + 2.0 * (d @ V)
    grad_h_ddot = 4.0 * (dv @ V) + 2.0 * (a @ P) + 2.0 * (d @ A)
    grad_psi2 = grad_h_ddot + (gamma1 + gamma2) * grad_h_dot + gamma1 * gamma2 * grad_h
    return grad_h, grad_h_dot, grad_h_ddot, grad_psi2


def _solve_ldp(A: np.ndarray, c: np.ndarray) -> tuple[np.ndarray | None, bool]:
    """Exact Lawson-Hanson LDP: min 0.5 ||x||^2 s.t. A @ x >= c."""
    if len(c) == 0:
        return np.zeros(A.shape[1], dtype=np.float64), True
    n = A.shape[1]
    E = np.vstack([A.T, c[None, :]])
    f = np.zeros(n + 1, dtype=np.float64)
    f[n] = 1.0
    try:
        u, _ = nnls(E, f)
    except RuntimeError:
        return None, False
    r = E @ u - f
    denom = -float(r[n])
    if denom > 1e-12:
        return r[:n] / denom, True
    return None, False


def _terminal_polytope_normals() -> np.ndarray:
    """14 unit normals in R^3 bounding terminal displacement inside a tight ball proxy."""
    axes = np.array([
        [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0], [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0], [0.0, 0.0, -1.0],
    ], dtype=np.float64)
    s = 1.0 / math.sqrt(3.0)
    diags = np.array([
        [sx * s, sy * s, sz * s]
        for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)
    ], dtype=np.float64)
    return np.vstack([axes, diags])


_TERM_POLYTOPE_NORMALS = _terminal_polytope_normals()


def _project_dual(G: np.ndarray, b: np.ndarray, z_pred: np.ndarray, W: np.ndarray,
                  max_iter: int = 80, W_sqrt: np.ndarray | None = None,
                  W_inv_sqrt: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Solve the metric QP in whitened coordinates via exact NNLS LDP (SLSQP fallback)."""
    if len(b) == 0:
        return z_pred.copy(), {"iterations": 0, "max_violation": 0.0, "n_active": 0,
                               "feasible": True}
    norms = np.linalg.norm(G, axis=1)
    keep = norms > 1e-14
    G, b, norms = G[keep], b[keep], norms[keep]
    if len(b) == 0:
        return z_pred.copy(), {"iterations": 0, "max_violation": 0.0, "n_active": 0,
                               "feasible": True}
    # Fast path: already feasible!
    if float(np.min(G @ z_pred - b)) >= -1e-7:
        return z_pred.copy(), {"iterations": 0, "max_violation": 0.0,
                               "n_active": int(np.sum(np.abs(G @ z_pred - b) < 1e-6)),
                               "feasible": True}
    use_whiten = W_sqrt is not None and W_inv_sqrt is not None
    if use_whiten:
        z_tilde_pred = W_sqrt @ z_pred
        Gt = G @ W_inv_sqrt
    else:
        z_tilde_pred = z_pred
        Gt = G
    tnorms = np.linalg.norm(Gt, axis=1)
    tkeep = tnorms > 1e-14
    Gt, bt = Gt[tkeep] / tnorms[tkeep, None], b[tkeep] / tnorms[tkeep]
    if len(bt) == 0:
        return z_pred.copy(), {"iterations": 0, "max_violation": 0.0, "n_active": 0,
                               "feasible": True}
    rhs = bt - Gt @ z_tilde_pred
    d, ok = _solve_ldp(Gt, rhs)
    if not ok:
        # Infeasible linearized subproblem -> always-feasible 16-D single-slack LDP
        n = len(z_tilde_pred)
        scale = 1.0 / math.sqrt(1000.0)
        A_s = np.vstack([
            np.column_stack([Gt, np.full(len(rhs), scale)]),
            np.r_[np.zeros(n), 1.0][None, :],
        ])
        c_s = np.r_[rhs, 0.0]
        ds, ok_s = _solve_ldp(A_s, c_s)
        if ok_s:
            d = ds[:-1]
            ok = True
    if ok:
        z = (W_inv_sqrt @ (z_tilde_pred + d)) if use_whiten else (z_tilde_pred + d)
        violation = float(max(0.0, -np.min(G @ z - b)))
        return z, {"iterations": 1, "max_violation": violation,
                   "n_active": int(np.sum(np.abs(G @ z - b) < 1e-6)),
                   "feasible": violation <= 1e-6}
    # Final fallback: SLSQP
    if use_whiten:
        result = minimize(lambda d_var: (0.5 * float(d_var @ d_var), d_var),
                          np.zeros_like(z_tilde_pred), jac=True, method="SLSQP",
                          constraints=[{"type": "ineq",
                                        "fun": lambda d_var, A=Gt, c=rhs: A @ d_var - c,
                                        "jac": lambda d_var, A=Gt: A}],
                          options={"ftol": 1e-10, "maxiter": max_iter})
        z = W_inv_sqrt @ (z_tilde_pred + result.x)
    else:
        Gs, bs = G / norms[:, None], b / norms
        W_scaled = W / max(float(np.trace(W)) / len(W), 1e-12)
        result = minimize(lambda z_var: (0.5 * float((z_var - z_pred) @ W_scaled @ (z_var - z_pred)),
                                         W_scaled @ (z_var - z_pred)),
                          z_pred, jac=True, method="SLSQP",
                          constraints=[{"type": "ineq",
                                        "fun": lambda z_var, A=Gs, c=bs: A @ z_var - c,
                                        "jac": lambda z_var, A=Gs: A}],
                          options={"ftol": 1e-10, "maxiter": max_iter})
        z = result.x
    violation = float(max(0.0, -np.min(G @ z - b)))
    feasible = violation <= 1e-6
    return z, {"iterations": int(result.nit), "max_violation": violation,
               "n_active": int(np.sum(np.abs(G @ z - b) < 1e-6)),
               "feasible": feasible}


class SnapHOCBFProjector:
    """Sequential metric projection on a 17-knot continuous-time certificate."""

    def __init__(self, manifold: BernsteinManifold, lambda_snap: float = 1.0,
                 v_max: float = 8.0, a_max: float = 15.0, z_min: float = 0.4,
                 z_max: float = 30.0, dt: float = 0.005, gamma1: float = 1.0,
                 gamma2: float = 1.0, eps_psi: float = 0.01, margin: float = 0.0,
                 drone_radius: float = 0.15, buffer: float = 0.05,
                 active_distance: float = 3.0, n_colloc: int = 17,
                 cert_horizon: float | None = None, use_accel_tube_in_qp: bool = False,
                 lambda_terminal: float = 0.0, lambda_pos: float = 0.0,
                 custom_W: np.ndarray | None = None,
                 tracking_error_bound: float = 0.0,
                 hocbf_tube_mode: str = "linear_hocbf_plus_tube_clearance",
                 require_continuous_hocbf: bool = False,
                 terminal_drift_bound: float | None = None):
        if cert_horizon is not None:
            cert_horizon = float(cert_horizon)
            if not np.isfinite(cert_horizon) or not 0.0 < cert_horizon <= manifold.horizon + 1e-12:
                raise ValueError("cert_horizon must be finite and in (0, T]")
        if hocbf_tube_mode not in ("tube_hocbf", "linear_hocbf_plus_tube_clearance", "geometry_only"):
            raise ValueError(f"unknown hocbf_tube_mode: {hocbf_tube_mode!r}")
        tracking_error_bound = float(tracking_error_bound)
        if not np.isfinite(tracking_error_bound) or tracking_error_bound < 0.0:
            raise ValueError("tracking_error_bound must be finite and nonnegative")
        if terminal_drift_bound is not None:
            terminal_drift_bound = float(terminal_drift_bound)
            if not np.isfinite(terminal_drift_bound) or terminal_drift_bound <= 0.0:
                raise ValueError("terminal_drift_bound must be finite and positive")
        self.cert_horizon = cert_horizon
        self.use_accel_tube_in_qp = bool(use_accel_tube_in_qp)
        self.hocbf_tube_mode = hocbf_tube_mode
        self.require_continuous_hocbf = bool(require_continuous_hocbf)
        self.tracking_error_bound = tracking_error_bound
        self.terminal_drift_bound = terminal_drift_bound
        self.lambda_terminal = float(lambda_terminal)
        self.lambda_pos = float(lambda_pos)
        self.manifold = manifold
        self.lambda_snap = float(lambda_snap)
        self.v_max, self.a_max = float(v_max), float(a_max)
        self.z_min, self.z_max = float(z_min), float(z_max)
        self.dt, self.gamma1, self.gamma2 = float(dt), float(gamma1), float(gamma2)
        self.eps_psi, self.margin = float(eps_psi), float(margin)
        self.drone_radius, self.buffer = float(drone_radius), float(buffer)
        self.active_distance = float(active_distance)
        self.n_colloc = int(n_colloc)
        if self.n_colloc < 2:
            raise ValueError("n_colloc >= 2 required")
        self.times = np.linspace(0.0, manifold.horizon, self.n_colloc)
        self.dt_col = float(self.times[1] - self.times[0])
        self.whitener = SnapWhitener(manifold, lambda_snap,
                                     lambda_terminal=self.lambda_terminal,
                                     lambda_pos=self.lambda_pos,
                                     custom_W=custom_W)
        self.W = self.whitener.W
        self.W_inv = self.whitener.W_inv
        # Exact Cartesian maps at every collocation knot, computed only once.
        from .bernstein import _basis_derivative
        self.Phi_anchor = []
        self.Phi_free = []
        for k in range(3):
            B = np.stack([_basis_derivative(7, t / manifold.horizon, k)
                          for t in self.times]) / manifold.horizon ** k
            self.Phi_anchor.append(np.stack([np.kron(row[:3][None, :], np.eye(3)) for row in B]))
            self.Phi_free.append(np.stack([np.kron(row[3:][None, :], np.eye(3)) for row in B]))

    def _collocation_values(self, p0, v0, a0, z):
        anchors = self.manifold.anchors(p0, v0, a0).reshape(9)
        zf = np.asarray(z).reshape(15)
        return tuple(np.einsum("kij,j->ki", self.Phi_anchor[k], anchors)
                     + np.einsum("kij,j->ki", self.Phi_free[k], zf) for k in range(3))

    def _effective_radius_and_derivs(self, obstacle, t):
        t = np.asarray(t, dtype=np.float64)
        cert_T = self.cert_horizon or self.manifold.horizon
        tube = self.use_accel_tube_in_qp & (t <= cert_T + 1e-12)
        eff_buf = self.buffer + self.tracking_error_bound
        R = obstacle.inflated_radius(t, self.drone_radius, eff_buf)
        R = R + np.where(tube, 0.5 * obstacle.max_accel * (t + obstacle.latency) ** 2, 0.0)
        R_dot = np.full_like(t, obstacle.uncertainty_v)
        R_dot = R_dot + np.where(tube, obstacle.max_accel * (t + obstacle.latency), 0.0)
        R_ddot = np.where(tube, obstacle.max_accel, 0.0)
        return R, R_dot, R_ddot

    def _active_obstacles(self, p, obstacles):
        threshold = self.active_distance + 3.0
        active = []
        for obstacle in obstacles:
            separation = np.linalg.norm(p - obstacle.position(self.times), axis=1)
            if float(np.min(separation)) <= threshold + np.linalg.norm(obstacle.vel) * self.manifold.horizon:
                active.append(obstacle)
        return active

    def _linearized_rows(self, p0, v0, a0, z_cur, obstacles, use_dynamic_hocbf,
                         use_inter_sample_margin, include_envelope,
                         arena_bounds: tuple[np.ndarray, np.ndarray] | None = None,
                         z_pred: np.ndarray | None = None):
        zf = np.asarray(z_cur).reshape(15)
        p, v, a = self._collocation_values(p0, v0, a0, zf)
        G, b = [], []
        if self.terminal_drift_bound is not None and z_pred is not None:
            zp_term = np.asarray(z_pred, dtype=np.float64).reshape(15)[12:15]
            G_term = np.zeros((len(_TERM_POLYTOPE_NORMALS), 15), dtype=np.float64)
            G_term[:, 12:15] = -_TERM_POLYTOPE_NORMALS
            b_term = -self.terminal_drift_bound - (_TERM_POLYTOPE_NORMALS @ zp_term)
            G.append(G_term)
            b.append(b_term)
        cert_T = self.cert_horizon or self.manifold.horizon
        in_window = self.times <= cert_T + 1e-12
        eff_buf = self.buffer + self.tracking_error_bound
        eff_hocbf = bool(use_dynamic_hocbf and self.hocbf_tube_mode != "geometry_only")
        if include_envelope:
            for k, values, limit in ((1, v, self.v_max), (2, a, self.a_max)):
                V = self.Phi_free[k]
                rows = -2.0 * np.einsum("ki,kij->kj", values[1:], V[1:])
                bounds = (np.sum(values[1:] ** 2, axis=1) - limit ** 2
                          + np.einsum("kj,j->k", rows, zf))
                G.append(rows)
                b.append(bounds)
            P = self.Phi_free[0][1:]
            z_lo = self.z_min + self.tracking_error_bound
            z_hi = self.z_max - self.tracking_error_bound
            G.extend([P[:, 2, :], -P[:, 2, :]])
            b.extend([z_lo - p[1:, 2] + P[:, 2, :] @ zf,
                      p[1:, 2] - z_hi - P[:, 2, :] @ zf])
        # P0-2: 3D arena bounds enforced across x, y, z with drone radius + tracking bound.
        if arena_bounds is not None:
            low_b = np.asarray(arena_bounds[0], dtype=np.float64) + self.drone_radius + self.tracking_error_bound
            high_b = np.asarray(arena_bounds[1], dtype=np.float64) - self.drone_radius - self.tracking_error_bound
            P_w = self.Phi_free[0][1:]
            for axis in range(3):
                G.extend([P_w[:, axis, :], -P_w[:, axis, :]])
                b.extend([low_b[axis] - p[1:, axis] + P_w[:, axis, :] @ zf,
                          p[1:, axis] - high_b[axis] - P_w[:, axis, :] @ zf])
        for obstacle in obstacles:
            obs_p = obstacle.position(self.times)
            d, dv = p - obs_p, v - obstacle.vel
            # Deterministic lateral symmetry-breaking normal if a knot sits
            # directly on an obstacle center (||d|| < 1e-6).
            d_norm = np.linalg.norm(d, axis=1)
            if np.any(d_norm < 1e-6):
                ref_v = obstacle.vel
                u = np.array([1.0, 0.0, 0.0]) if abs(ref_v[0]) <= 0.9 * max(float(np.linalg.norm(ref_v)), 1e-6) else np.array([0.0, 1.0, 0.0])
                u = u - (u @ ref_v) / max(float(ref_v @ ref_v), 1e-12) * ref_v if np.linalg.norm(ref_v) > 1e-6 else u
                u = u / max(float(np.linalg.norm(u)), 1e-12)
                d = d.copy()
                d[d_norm < 1e-6] = 1e-3 * u
            R_lin = obstacle.inflated_radius(self.times, self.drone_radius, eff_buf)
            if self.use_accel_tube_in_qp:
                R, R_dot, R_ddot = self._effective_radius_and_derivs(obstacle, self.times)
            else:
                R = R_lin
                R_dot = np.full(self.n_colloc, obstacle.uncertainty_v)
                R_ddot = np.zeros(self.n_colloc)
            h = np.sum(d ** 2, axis=1) - R ** 2
            P, V, A = self.Phi_free
            gh = 2.0 * np.einsum("ki,kij->kj", d, P)
            if use_inter_sample_margin:
                eps_base = inter_sample_margin(self.dt_col, self.v_max, obstacle,
                                               self.a_max, self.active_distance)
                if self.use_accel_tube_in_qp:
                    extra_l2 = (2.0 * R_dot ** 2 + 2.0 * R * R_ddot
                                - 2.0 * obstacle.uncertainty_v ** 2)
                    eps = eps_base + (self.dt_col ** 2 / 8.0) * np.maximum(extra_l2, 0.0) + self.margin
                else:
                    eps = np.full(self.n_colloc, eps_base) + self.margin
            else:
                eps = np.full(self.n_colloc, self.margin)
            G.append(gh[1:])
            b.append(eps[1:] - h[1:] + gh[1:] @ zf)
            if eff_hocbf and obstacle.shape_offsets is None:
                if self.use_accel_tube_in_qp and self.hocbf_tube_mode == "tube_hocbf":
                    R_h, R_dot_h, R_ddot_h = R, R_dot, R_ddot
                    h_psi = h
                else:
                    R_h = R_lin
                    R_dot_h = np.full(self.n_colloc, obstacle.uncertainty_v)
                    R_ddot_h = np.zeros(self.n_colloc)
                    h_psi = np.sum(d ** 2, axis=1) - R_lin ** 2
                h_dot = 2.0 * np.sum(d * dv, axis=1) - 2.0 * R_h * R_dot_h
                h_ddot = (2.0 * np.sum(dv ** 2, axis=1) + 2.0 * np.sum(d * a, axis=1)
                          - 2.0 * R_dot_h ** 2 - 2.0 * R_h * R_ddot_h)
                gh_dot = (2.0 * np.einsum("ki,kij->kj", dv, P)
                          + 2.0 * np.einsum("ki,kij->kj", d, V))
                gh_ddot = (4.0 * np.einsum("ki,kij->kj", dv, V)
                           + 2.0 * np.einsum("ki,kij->kj", a, P)
                           + 2.0 * np.einsum("ki,kij->kj", d, A))
                psi = h_ddot + (self.gamma1 + self.gamma2) * h_dot + self.gamma1 * self.gamma2 * h_psi
                row = gh_ddot + (self.gamma1 + self.gamma2) * gh_dot + self.gamma1 * self.gamma2 * gh
                mask_idx = in_window[1:] if self.cert_horizon is not None else slice(None)
                if np.any(in_window[1:]):
                    G.append(row[1:][mask_idx])
                    b.append(self.eps_psi - psi[1:][mask_idx] + row[1:][mask_idx] @ zf)
        if not G:
            return np.empty((0, 15)), np.empty(0)
        G, b = np.vstack(G), np.concatenate(b)
        keep = np.linalg.norm(G, axis=1) > 1e-14
        return G[keep], b[keep]

    def project(self, p0, v0, a0, z_pred, obstacles: Sequence[ObstacleSphere], *,
                use_snap_metric: bool = True, use_dynamic_hocbf: bool = True,
                use_inter_sample_margin: bool = True, max_outer: int = 40,
                include_envelope: bool = True,
                arena_bounds: tuple[np.ndarray, np.ndarray] | None = None,
                check_full_horizon: bool = True) -> tuple[np.ndarray, dict]:
        """Damped sequential projection; all QPs are relative to ``z_pred``."""
        obstacles = tuple(obstacles)
        z_pred = np.asarray(z_pred, dtype=np.float64).reshape(15).copy()
        z = z_pred.copy()
        W = self.W if use_snap_metric else np.eye(15)
        total_iterations = outer_iterations = 0
        feasible = True
        max_slack = 0.0
        p_init = self._collocation_values(p0, v0, a0, z_pred)[0]
        active = self._active_obstacles(p_init, obstacles)
        cuts, offsets = [], []
        for outer in range(max_outer):
            G, b = self._linearized_rows(p0, v0, a0, z, active, use_dynamic_hocbf,
                                         use_inter_sample_margin, include_envelope,
                                         arena_bounds=arena_bounds, z_pred=z_pred)
            if include_envelope:
                _, v, a = self._collocation_values(p0, v0, a0, z)
                for k, x, limit in ((1, v, self.v_max), (2, a, self.a_max)):
                    lengths = np.linalg.norm(x, axis=1)
                    mask = lengths > limit + 1e-8
                    if np.any(mask):
                        unit = x[mask] / lengths[mask, None]
                        row = -np.einsum("ki,kij->kj", unit, self.Phi_free[k][mask])
                        cuts.append(row)
                        offsets.append(lengths[mask] - limit + row @ z)
                if cuts:
                    G = np.vstack([G, *cuts])
                    b = np.concatenate([b, *offsets])
            if len(b) and float(np.min(G @ z - b)) >= -1e-8 and outer > 0:
                break
            z_new, info = _project_dual(
                G, b, z_pred, W,
                W_sqrt=self.whitener.W_sqrt if use_snap_metric else None,
                W_inv_sqrt=self.whitener.W_inv_sqrt if use_snap_metric else None,
            )
            total_iterations += info["iterations"]
            outer_iterations = outer + 1
            delta_vec = z_new - z
            delta = float(np.linalg.norm(delta_vec))
            z = z + min(1.0, 1.5 / max(delta, 1e-12)) * delta_vec if delta > 1.5 else z_new
            if delta < 1e-6:
                break
        G, b = self._linearized_rows(p0, v0, a0, z, active, use_dynamic_hocbf,
                                     use_inter_sample_margin, include_envelope,
                                     arena_bounds=arena_bounds, z_pred=z_pred)
        violation = float(max(0.0, -np.min(G @ z - b))) if len(b) else 0.0
        feasible = violation <= 1e-6
        if not feasible:
            norms = np.linalg.norm(G, axis=1)
            keep = norms > 1e-14
            Gs = G[keep] / norms[keep, None]
            bs = b[keep] / norms[keep]
            ldp_ok = False
            if use_snap_metric:
                z_tp = self.whitener.W_sqrt @ z_pred
                Gt = G[keep] @ self.whitener.W_inv_sqrt
            else:
                z_tp = z_pred
                Gt = G[keep]
            tnorms = np.linalg.norm(Gt, axis=1)
            tkeep = tnorms > 1e-14
            if np.any(tkeep):
                Gt_n = Gt[tkeep] / tnorms[tkeep, None]
                bt_n = b[keep][tkeep] / tnorms[tkeep]
                rhs = bt_n - Gt_n @ z_tp
                n = len(z_tp)
                scale = 1.0 / math.sqrt(1000.0)
                A_s = np.vstack([
                    np.column_stack([Gt_n, np.full(len(rhs), scale)]),
                    np.r_[np.zeros(n), 1.0][None, :],
                ])
                c_s = np.r_[rhs, 0.0]
                ds, ldp_ok = _solve_ldp(A_s, c_s)
                if ldp_ok:
                    d_opt = ds[:-1]
                    z = (self.whitener.W_inv_sqrt @ (z_tp + d_opt)) if use_snap_metric else (z_tp + d_opt)
                    max_slack = float(max(0.0, ds[-1] * scale))
            if not ldp_ok:
                W_scaled = W / max(float(np.trace(W)) / len(W), 1e-12)
                n = len(z_pred)
                def objective(x):
                    diff = x[:n] - z_pred
                    s = x[n]
                    return 0.5 * float(diff @ W_scaled @ diff) + 500.0 * s * s
                def gradient(x):
                    return np.concatenate([W_scaled @ (x[:n] - z_pred), [1000.0 * x[n]]])
                A_slack = np.column_stack([Gs, np.ones(len(bs))])
                result = minimize(objective, np.concatenate([z_pred, [0.1]]),
                                  jac=gradient, method="SLSQP",
                                  bounds=[(None, None)] * n + [(0.0, None)],
                                  constraints=[LinearConstraint(A_slack, bs, np.inf)],
                                  options={"ftol": 1e-8, "maxiter": 60})
                z = result.x[:n]
                max_slack = float(max(0.0, result.x[n]))
            G, b = self._linearized_rows(p0, v0, a0, z, active, use_dynamic_hocbf,
                                         use_inter_sample_margin, include_envelope,
                                         arena_bounds=arena_bounds, z_pred=z_pred)
            violation = float(max(0.0, -np.min(G @ z - b))) if len(b) else 0.0
            feasible = max_slack <= 1e-7 and violation <= 1e-6
        from .certificate import verify_detailed
        det = verify_detailed(self, p0, v0, a0, z, obstacles, include_envelope,
                              use_dynamic_hocbf, use_inter_sample_margin,
                              cert_horizon=self.cert_horizon,
                              arena_bounds=arena_bounds,
                              require_continuous_hocbf=self.require_continuous_hocbf,
                              check_full_horizon=check_full_horizon)
        solver_ok = feasible
        exec_geom_ok = bool(solver_ok and det["exec_geom_certified"])
        exec_hocbf_ok = bool(solver_ok and det["exec_hocbf_certified"])
        exec_ok = bool(solver_ok and det["exec_horizon_certified"])
        full_geom_val = (None if det["full_geom_certified"] is None
                         else bool(solver_ok and det["full_geom_certified"]))
        full_hocbf_val = (None if det["full_hocbf_certified"] is None
                          else bool(solver_ok and det["full_hocbf_certified"]))
        full_horizon_val = (None if det["full_horizon_certified"] is None
                            else bool(solver_ok and det["full_horizon_certified"]))

        def snap_energy(value):
            qz, qzz, q0 = self.manifold.snap_energy_components(p0, v0, a0, value)
            zf = np.asarray(value).reshape(15)
            return float(zf @ qzz @ zf + 2.0 * qz @ zf + q0)

        jerk_grid = np.linspace(0.0, self.manifold.horizon, 41)
        raw_peak_jerk = float(np.max(np.linalg.norm(
            self.manifold.evaluate(p0, v0, a0, z_pred, jerk_grid)[3], axis=1)))
        proj_peak_jerk = float(np.max(np.linalg.norm(
            self.manifold.evaluate(p0, v0, a0, z, jerk_grid)[3], axis=1)))
        delta_z = z - z_pred
        return z.reshape(5, 3), {"iterations": total_iterations,
                                 "solver_feasible": bool(solver_ok),
                                 "certificate_failures": det["errors"],
                                 "envelope_errors": det["envelope_errors"],
                                 "bounds_errors": det["bounds_errors"],
                                 "geom_errors": det["geom_errors"],
                                 "hocbf_errors": det["hocbf_errors"],
                                 "continuous_envelope": bool(det["continuous_envelope"]),
                                 "continuous_clearance": bool(det["continuous_clearance"]),
                                 "continuous_hocbf": bool(det["continuous_hocbf"]),
                                 "exec_geom_certified": bool(exec_geom_ok),
                                 "exec_hocbf_certified": bool(exec_hocbf_ok),
                                 "full_geom_certified": full_geom_val,
                                 "full_hocbf_certified": full_hocbf_val,
                                 "checked_obstacles": len(obstacles),
                                 "outer_iterations": outer_iterations,
                                 "max_violation": violation, "n_constraints": len(b),
                                 "n_active": int(np.sum(np.abs(G @ z - b) < 1e-6)),
                                 "feasible": bool(exec_ok), "max_slack": max_slack,
                                 "n_obstacles": len(active), "dt_col": self.dt_col,
                                 "exec_horizon_certified": bool(exec_ok),
                                 "full_horizon_certified": full_horizon_val,
                                 "cert_horizon": float(det["cert_horizon"]),
                                 "full_linear_clearance": bool(det["full_linear_clearance"]),
                                 "hocbf_tube_mode": det["hocbf_tube_mode"],
                                 "delta_z_l2": float(np.linalg.norm(delta_z)),
                                 "delta_z_W": float(self.whitener.metric_norm(delta_z)),
                                 "proj_terminal_drift_m": float(np.linalg.norm(delta_z.reshape(5, 3)[-1])),
                                 "raw_snap_energy": snap_energy(z_pred),
                                 "proj_snap_energy": snap_energy(z),
                                 "raw_peak_jerk": raw_peak_jerk,
                                 "proj_peak_jerk": proj_peak_jerk}


class EuclideanWaypointCBF:
    """Unweighted static first-order projection on discrete waypoints."""

    def __init__(self, drone_radius: float = 0.15, buffer: float = 0.05, margin: float = 0.02,
                 max_iter: int = 100):
        self.drone_radius, self.buffer = drone_radius, buffer
        self.margin, self.max_iter = margin, max_iter

    def project(self, W: np.ndarray, obstacles: Sequence[ObstacleSphere]) -> tuple[np.ndarray, dict]:
        W = np.asarray(W, dtype=np.float64).copy()
        if W.ndim != 2 or W.shape[1] != 3:
            raise ValueError("waypoints must have shape (M,3)")
        for iteration in range(self.max_iter):
            worst = 0.0
            for obstacle in obstacles:
                d = W - obstacle.pos
                dist = np.linalg.norm(d, axis=1)
                R = obstacle.radius + self.drone_radius + self.buffer + self.margin
                violation = np.maximum(R - dist, 0.0)
                worst = max(worst, float(np.max(violation)))
                direction = d / np.maximum(dist[:, None], 1e-12)
                direction[dist <= 1e-12] = [1.0, 0.0, 0.0]
                W += (violation + 1e-10)[:, None] * direction
            if worst < 1e-9:
                return W, {"feasible": True, "iterations": iteration + 1, "max_violation": worst}
        violation = max((float(np.max(np.maximum(obstacle.radius + self.drone_radius
                                                  + self.buffer + self.margin
                                                  - np.linalg.norm(W - obstacle.pos, axis=1), 0.0)))
                         for obstacle in obstacles), default=0.0)
        return W, {"feasible": violation <= 1e-7, "iterations": self.max_iter,
                   "max_violation": violation}

    @staticmethod
    def differentiate(W: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Fourth-order finite differences; zero endpoint jerk is not assumed."""
        p = np.asarray(W, dtype=np.float64)
        v = np.gradient(p, dt, axis=0, edge_order=2 if len(p) >= 3 else 1)
        a = np.gradient(v, dt, axis=0, edge_order=2 if len(p) >= 3 else 1)
        j = np.gradient(a, dt, axis=0, edge_order=2 if len(p) >= 3 else 1)
        return p, v, a, j


class ReactiveHOCBFController:
    """Exact acceleration-space second-order Dynamic HOCBF QP filter."""

    def __init__(self, gamma1: float = 1.0, gamma2: float = 1.0, eps_psi: float = 0.01,
                 a_max: float = 15.0, drone_radius: float = 0.15, buffer: float = 0.05):
        self.gamma1, self.gamma2 = gamma1, gamma2
        self.eps_psi, self.a_max = eps_psi, a_max
        self.drone_radius, self.buffer = drone_radius, buffer

    def filter(self, p: np.ndarray, v: np.ndarray, a_nominal: np.ndarray,
               obstacles: Sequence[ObstacleSphere], t: float) -> tuple[np.ndarray, dict]:
        p, v = np.asarray(p), np.asarray(v)
        a_nominal = np.asarray(a_nominal, dtype=np.float64)

        def violation(a):
            return max((max(-evaluate_dynamic_hocbf(
                p, v, a, o, t, self.gamma1, self.gamma2,
                self.drone_radius, self.buffer).h,
                self.eps_psi - evaluate_dynamic_hocbf(
                p, v, a, o, t, self.gamma1, self.gamma2,
                self.drone_radius, self.buffer).psi2) for o in obstacles), default=0.0)

        if violation(a_nominal) <= 0.0 and np.linalg.norm(a_nominal) <= self.a_max:
            return a_nominal.copy(), {"modified": False, "min_psi2": None, "feasible": True}

        def objective(a):
            return 0.5 * float((a - a_nominal) @ (a - a_nominal))

        constraints = [{"type": "ineq", "fun": lambda a: self.a_max ** 2 - float(a @ a)}]
        for obstacle in obstacles:
            constraints.append({"type": "ineq", "fun": lambda a, o=obstacle:
                                evaluate_dynamic_hocbf(p, v, a, o, t, self.gamma1, self.gamma2,
                                                       self.drone_radius, self.buffer).h})
            constraints.append({"type": "ineq", "fun": lambda a, o=obstacle:
                                evaluate_dynamic_hocbf(p, v, a, o, t, self.gamma1, self.gamma2,
                                                       self.drone_radius, self.buffer).psi2 - self.eps_psi})
        result = minimize(objective, np.clip(a_nominal, -self.a_max, self.a_max), method="SLSQP",
                          constraints=constraints, options={"ftol": 1e-12, "maxiter": 300})
        feasible = bool(result.success and violation(result.x) <= 1e-6
                        and np.linalg.norm(result.x) <= self.a_max + 1e-6)
        if feasible:
            safe_a = result.x
        else:
            # A bounded recovery step on the violated rows. Remains uncertified.
            a = np.clip(a_nominal, -self.a_max, self.a_max)
            row = np.array([2.0 * (p - o.position(t)) for o in obstacles])
            const = np.array([2.0 * np.sum((v - o.vel) ** 2)
                              - 2.0 * o.uncertainty_v ** 2
                              + (self.gamma1 + self.gamma2)
                              * (2.0 * (p - o.position(t)) @ (v - o.vel)
                                 - 2.0 * o.inflated_radius(t, self.drone_radius, self.buffer)
                                 * o.uncertainty_v)
                              + self.gamma1 * self.gamma2
                              * (np.sum((p - o.position(t)) ** 2)
                                 - o.inflated_radius(t, self.drone_radius, self.buffer) ** 2)
                              - self.eps_psi for o in obstacles])
            slack = np.maximum(-const - row @ a, 0.0)
            scale = max(float(np.max(np.sum(row ** 2, axis=1))), 1e-12)
            safe_a = a + np.sum(slack[:, None] * row, axis=0) / (1.0 + scale)
            if np.linalg.norm(safe_a) > self.a_max:
                safe_a *= self.a_max / np.linalg.norm(safe_a)
        min_psi = min((evaluate_dynamic_hocbf(p, v, safe_a, o, t, self.gamma1, self.gamma2,
                                              self.drone_radius, self.buffer).psi2
                       for o in obstacles), default=None)
        return safe_a, {"modified": True, "min_psi2": min_psi, "feasible": feasible}
