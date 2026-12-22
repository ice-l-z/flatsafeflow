"""Exact C2-anchored degree-7 Bernstein flat-output manifold (Theorem 1).

Free control points are point-major: z.reshape(15) =
[c3x,c3y,c3z,c4x,...,c7z]. NumPy and PyTorch share the same exact maps;
PyTorch evaluation preserves device, dtype, and autograd.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def _is_torch(x) -> bool:
    return x.__class__.__module__.startswith("torch")


def _xp(x):
    if _is_torch(x):
        import torch
        return torch
    return np


def _as_tensor(x, like):
    if _is_torch(like):
        import torch
        return torch.as_tensor(x, dtype=like.dtype, device=like.device)
    return np.asarray(x, dtype=np.float64)


def _bernstein_basis(n: int, tau: float | np.ndarray) -> np.ndarray:
    tau = np.asarray(tau, dtype=np.float64)
    if np.any((tau < 0.0) | (tau > 1.0)):
        raise ValueError("Bernstein tau must lie in [0, 1]")
    return np.array([math.comb(n, i) * tau ** i * (1.0 - tau) ** (n - i)
                     for i in range(n + 1)]).T


def _derivative_coefficients(n: int, order: int) -> np.ndarray:
    """Map degree-(n-order) Bernstein coefficients to degree-n derivatives."""
    if order < 0 or order > n:
        raise ValueError("order must lie in [0, n]")
    scale = math.factorial(n) / math.factorial(n - order)
    coefficients = np.zeros((n + 1, n - order + 1), dtype=np.float64)
    for i in range(n + 1):
        for r in range(order + 1):
            j = i - order + r
            if 0 <= j <= n - order:
                coefficients[i, j] = scale * (-1.0) ** r * math.comb(order, r)
    return coefficients


def _basis_derivative(n: int, tau: float | np.ndarray, order: int) -> np.ndarray:
    """d^order/dtau^order b_{i,n}, returned with trailing dimension n+1."""
    coefficients = _derivative_coefficients(n, order)
    tau = np.asarray(tau, dtype=np.float64)
    if np.any((tau < 0.0) | (tau > 1.0)):
        raise ValueError("Bernstein tau must lie in [0, 1]")
    B = _bernstein_basis(n - order, tau)
    return B @ coefficients.T


def _tensor_basis(n: int, tau, order: int):
    """Backend-preserving basis, including differentiable query times in torch."""
    coefficients = _as_tensor(_derivative_coefficients(n, order), tau)
    degree = n - order
    indices = tau.new_tensor(np.arange(degree + 1))
    weights = tau.new_tensor([math.comb(degree, j) for j in range(degree + 1)])
    powers = tau[..., None] ** indices
    complements = (1.0 - tau)[..., None] ** (degree - indices)
    B = weights * powers * complements
    return B @ coefficients.T


class BernsteinManifold:
    """Precomputed affine derivative maps and exact integrated-snap Hessian."""

    def __init__(self, degree: int = 7, horizon: float = 1.6, n_eval: int = 17):
        if degree != 7:
            raise ValueError("Theorem 1 implementation requires degree=7")
        if horizon <= 0.0 or n_eval < 2:
            raise ValueError("horizon > 0 and n_eval >= 2 required")
        self.degree = degree
        self.horizon = float(horizon)
        self.n_eval = int(n_eval)
        self.n_free = degree - 2
        self.t_grid = np.linspace(0.0, self.horizon, self.n_eval)
        self.B = [np.stack([_basis_derivative(degree, t / self.horizon, k)
                            for t in self.t_grid]) / self.horizon ** k
                  for k in range(5)]
        self.Phi_anchor = [np.stack([np.kron(B[e, :3][None, :], np.eye(3))
                                     for e in range(self.n_eval)]) for B in self.B]
        self.Phi_free = [np.stack([np.kron(B[e, 3:][None, :], np.eye(3))
                                   for e in range(self.n_eval)]) for B in self.B]
        self.Phi = [np.concatenate([self.Phi_anchor[k], self.Phi_free[k]], axis=2)
                    for k in range(5)]
        self._quad_nodes, self._quad_weights = np.polynomial.legendre.leggauss(8)
        self._quad_tau = 0.5 * (self._quad_nodes + 1.0)
        self._quad_B = (_basis_derivative(degree, self._quad_tau, 4)
                        / self.horizon ** 4)
        self._quad_S = np.stack([np.kron(row[3:][None, :], np.eye(3))
                                 for row in self._quad_B])  # (8, 3, 15)
        weighted_S = (np.sqrt(0.5 * self.horizon * self._quad_weights)[:, None, None]
                      * self._quad_S)
        Q = weighted_S.reshape(-1, 15).T @ weighted_S.reshape(-1, 15)
        Q = 0.5 * (Q + Q.T)
        # The fourth derivative of a degree-7 polynomial has rank 4 per axis
        # (cubic t^3 mode lies in the kernel), so Q has a 3-D nullspace in R^15.
        # Keep the exact Hessian in _Q_zz_exact and apply a negligible floor on
        # the nullspace only so Q_zz is strictly SPD (W = I + lam*Q is always SPD).
        self._Q_zz_exact = Q
        _, singular_values, vt = np.linalg.svd(weighted_S.reshape(-1, 15), full_matrices=True)
        rank = int(np.sum(singular_values > singular_values[0] * 1e-12))
        nullspace = vt[rank:].T
        self.Q_zz = Q + 1e-9 * (nullspace @ nullspace.T)
        self.min_eig_Q_zz = float(np.linalg.eigvalsh(self.Q_zz)[0])
        if not self.min_eig_Q_zz > 0.0:
            raise ValueError(f"Q_zz must be strictly SPD, got min eigenvalue {self.min_eig_Q_zz}")

    def anchors(self, p0, v0, a0):
        xp = _xp(p0)
        if _is_torch(p0):
            import torch
            p0, v0, a0 = (torch.as_tensor(x, dtype=p0.dtype, device=p0.device)
                          for x in (p0, v0, a0))
        else:
            p0, v0, a0 = (np.asarray(x, dtype=np.float64) for x in (p0, v0, a0))
        T = self.horizon
        return xp.stack([p0, p0 + T / 7.0 * v0,
                         p0 + 2.0 * T / 7.0 * v0 + T * T / 42.0 * a0], axis=-2)

    def _free_controls(self, z):
        xp = _xp(z)
        if _is_torch(z):
            import torch
            if z.shape[-2:] == (self.n_free, 3):
                return z.reshape(*z.shape[:-2], self.n_free * 3)
            if z.shape[-1] != 15:
                raise ValueError("z must have shape (...,5,3) or (...,15)")
            return z
        z = np.asarray(z, dtype=np.float64)
        if z.shape[-2:] == (self.n_free, 3):
            return z.reshape(*z.shape[:-2], self.n_free * 3)
        if z.shape[-1] != 15:
            raise ValueError("z must have shape (...,5,3) or (...,15)")
        return z

    def _full_controls(self, p0, v0, a0, z):
        C0 = self.anchors(p0, v0, a0)
        zf = self._free_controls(z)
        if _is_torch(z):
            import torch
            zf = zf.reshape(*zf.shape[:-1], self.n_free, 3)
            batch_shape = torch.broadcast_shapes(C0.shape[:-2], zf.shape[:-2])
            C0 = C0.expand(*batch_shape, 3, 3)
            zf = zf.expand(*batch_shape, self.n_free, 3)
            return torch.cat([C0, zf], dim=-2)
        zf = zf.reshape(*zf.shape[:-1], self.n_free, 3)
        batch_shape = np.broadcast_shapes(C0.shape[:-2], zf.shape[:-2])
        C0 = np.broadcast_to(C0, (*batch_shape, 3, 3))
        zf = np.broadcast_to(zf, (*batch_shape, self.n_free, 3))
        return np.concatenate([C0, zf], axis=-2)

    def evaluate(self, p0, v0, a0, z, t_query):
        """Return (p,v,a,j,snap), preserving arbitrary time and batch shapes."""
        xp = _xp(z)
        scalar = np.ndim(t_query) == 0 if not _is_torch(t_query) else t_query.ndim == 0
        t = _as_tensor(t_query, z)
        if bool(xp.any((t < 0.0) | (t > self.horizon))):
            raise ValueError("t_query must lie in [0, horizon]")
        tau = t / self.horizon
        C = self._full_controls(p0, v0, a0, z)
        outputs = []
        for k in range(5):
            if _is_torch(tau):
                B = _tensor_basis(self.degree, tau, k) / self.horizon ** k
            else:
                B = _basis_derivative(self.degree, tau, k) / self.horizon ** k
            C_eval = C.reshape(*C.shape[:-2], *([1] * tau.ndim), 8, 3)
            outputs.append(xp.matmul(B[..., None, :], C_eval)[..., 0, :])
        return tuple(outputs)

    def evaluate_grid(self, p0, v0, a0, z):
        xp = _xp(z)
        C = self._full_controls(p0, v0, a0, z)
        return tuple(xp.einsum("ej,...jc->...ec", _as_tensor(self.B[k], z), C)
                     for k in range(5))

    def anchor_values(self, p0, v0, a0, order: int):
        xp = _xp(p0)
        C = self.anchors(p0, v0, a0)
        Phi = _as_tensor(self.Phi_anchor[order], p0)
        return xp.einsum("eij,...j->...ei", Phi, C.reshape(*C.shape[:-2], 9))

    def free_matrix(self, index: int, backend: str = "numpy") -> np.ndarray:
        """Return Phi_free[index] (n_eval,3,15), flattened for 'all'."""
        A = self.Phi_free[index]
        if backend == "torch":
            import torch
            return torch.as_tensor(A, dtype=torch.get_default_dtype())
        if backend == "all":
            return A.reshape(self.n_eval * 3, 15)
        return A

    def snap_energy(self, p0, v0, a0, z, n_quad: int = 200) -> float:
        """Independent Gauss-Legendre integrated snap energy (includes anchors)."""
        xp = _xp(z)
        nodes, weights = np.polynomial.legendre.leggauss(n_quad)
        tau = _as_tensor(0.5 * (nodes + 1.0), z)
        if _is_torch(z):
            B = _tensor_basis(self.degree, tau, 4) / self.horizon ** 4
        else:
            B = _basis_derivative(self.degree, tau, 4) / self.horizon ** 4
        C = self._full_controls(p0, v0, a0, z)
        C_eval = C.reshape(*C.shape[:-2], *([1] * tau.ndim), 8, 3)
        snap = xp.matmul(B[..., None, :], C_eval)[..., 0, :]
        weights = _as_tensor(0.5 * self.horizon * weights, snap)
        return xp.sum(weights * xp.sum(snap * snap, axis=-1))

    def snap_energy_components(self, p0, v0, a0, z):
        """Return q_z, Q_zz, q_0 such that E = z'Qz + 2q_z'z + q_0."""
        C = self.anchors(p0, v0, a0)
        xp = _xp(C)
        anchor_snap = xp.einsum("qj,...jc->...qc", _as_tensor(self._quad_B[:, :3], C), C)
        S = _as_tensor(self._quad_S, C)
        weights = _as_tensor(0.5 * self.horizon * self._quad_weights, C)
        q_z = xp.einsum("q,qdi,bqd->bi", weights, S, anchor_snap.reshape(-1, 8, 3)).reshape(*C.shape[:-2], 15)
        q_0 = (xp.sum(weights * xp.sum(anchor_snap ** 2, dim=-1), dim=-1)
               if _is_torch(C) else np.sum(weights * np.sum(anchor_snap ** 2, axis=-1), axis=-1))
        return q_z, _as_tensor(self._Q_zz_exact, C), q_0

    def terminal_position_matrix(self) -> np.ndarray:
        """Return Phi_p(T)^T Phi_p(T) (15x15) selecting terminal free point c_7."""
        B_T = _basis_derivative(self.degree, 1.0, 0)
        Phi_T = np.kron(B_T[3:][None, :], np.eye(3))
        M = Phi_T.T @ Phi_T
        return 0.5 * (M + M.T)

    def derivative_gram_matrix(self, order: int = 0, t_end: float | None = None,
                               n_quad: int = 12) -> np.ndarray:
        """Exact Gauss-Legendre Gram matrix int_0^{t_end} Phi_free^(order)(t)^T Phi_free^(order)(t) dt."""
        if order < 0 or order > 4:
            raise ValueError("order must lie in [0, 4]")
        end = self.horizon if t_end is None else float(t_end)
        if not (0.0 < end <= self.horizon + 1e-12):
            raise ValueError("t_end must lie in (0, horizon]")
        nodes, weights = np.polynomial.legendre.leggauss(n_quad)
        t_pts = 0.5 * end * (nodes + 1.0)
        w_pts = 0.5 * end * weights
        B = _basis_derivative(self.degree, t_pts / self.horizon, order) / (self.horizon ** order)
        S = np.stack([np.kron(row[3:][None, :], np.eye(3)) for row in B])  # (n_quad, 3, 15)
        Sw = np.sqrt(w_pts)[:, None, None] * S
        Q = Sw.reshape(-1, 15).T @ Sw.reshape(-1, 15)
        return 0.5 * (Q + Q.T)

    def make_whitener(self, lambda_snap: float = 1.0, *, lambda_terminal: float = 0.0,
                      lambda_pos: float = 0.0,
                      custom_W: np.ndarray | None = None) -> "SnapWhitener":
        """Construct the constant snap or drift-bounded whitening transform."""
        return SnapWhitener(self, lambda_snap, lambda_terminal=lambda_terminal,
                            lambda_pos=lambda_pos, custom_W=custom_W)

    def fit_free_control_points(self, p0, v0, a0, waypoints: Sequence[np.ndarray],
                                times: Sequence[float] | None = None, snap_reg: float = 1e-4) -> np.ndarray:
        """Regularized exact least-squares fit of free points to reference positions."""
        W = np.asarray(waypoints, dtype=np.float64)
        if W.ndim != 2 or W.shape[1] != 3 or len(W) == 0:
            raise ValueError("waypoints must have shape (M,3), M > 0")
        times = np.linspace(0.0, self.horizon, len(W)) if times is None else np.asarray(times, dtype=np.float64)
        if times.shape != (len(W),) or np.any(np.diff(times) <= 0.0):
            raise ValueError("times must be strictly increasing and match waypoints")
        if times[0] < 0.0 or times[-1] > self.horizon:
            raise ValueError("fit times must lie inside the horizon")
        A, b = [], []
        C = self.anchors(p0, v0, a0).reshape(-1)
        for wp, t in zip(W, times):
            B = _basis_derivative(7, float(t) / self.horizon, 0)
            M = np.kron(B.reshape(1, -1), np.eye(3))
            A.append(M[:, 9:])
            b.append(wp.reshape(-1) - M[:, :9] @ C)
        A, b = np.vstack(A), np.concatenate(b)
        # Include exact anchor cross-term q_z so stationary/constant trajectories
        # have zero snap gradient instead of being pulled toward the world origin!
        q_z, _, _ = self.snap_energy_components(p0, v0, a0, np.zeros((self.n_free, 3)))
        return np.linalg.solve(A.T @ A + snap_reg * self.Q_zz,
                               A.T @ b - snap_reg * q_z).reshape(self.n_free, 3)


class SnapWhitener:
    """Symmetric square-root isometry for W = I + lambda_snap*Q_zz + drift controls."""

    def __init__(self, manifold: BernsteinManifold, lambda_snap: float = 1.0, *,
                 lambda_terminal: float = 0.0, lambda_pos: float = 0.0,
                 custom_W: np.ndarray | None = None):
        lambda_snap = float(lambda_snap)
        lambda_terminal = float(lambda_terminal)
        lambda_pos = float(lambda_pos)
        if not np.isfinite(lambda_snap) or lambda_snap < 0.0:
            raise ValueError("lambda_snap must be finite and nonnegative")
        if not np.isfinite(lambda_terminal) or lambda_terminal < 0.0:
            raise ValueError("lambda_terminal must be finite and nonnegative")
        if not np.isfinite(lambda_pos) or lambda_pos < 0.0:
            raise ValueError("lambda_pos must be finite and nonnegative")
        self.manifold = manifold
        self.lambda_snap = lambda_snap
        self.lambda_terminal = lambda_terminal
        self.lambda_pos = lambda_pos
        if custom_W is not None:
            W = np.asarray(custom_W, dtype=np.float64)
            if W.shape != (15, 15) or not np.all(np.isfinite(W)):
                raise ValueError("custom_W must be a finite (15, 15) matrix")
            self.W = 0.5 * (W + W.T)
        else:
            W = np.eye(15) + lambda_snap * manifold.Q_zz
            if lambda_terminal > 0.0:
                W = W + lambda_terminal * manifold.terminal_position_matrix()
            if lambda_pos > 0.0:
                W = W + (lambda_pos / manifold.horizon) * manifold.derivative_gram_matrix(0)
            self.W = 0.5 * (W + W.T)
        eigenvalues, eigenvectors = np.linalg.eigh(self.W)
        if np.any(eigenvalues <= 0.0):
            raise ValueError("metric W must be strictly positive definite")
        self.condition_number = float(eigenvalues[-1] / eigenvalues[0])
        self.W_sqrt = (eigenvectors * np.sqrt(eigenvalues)) @ eigenvectors.T
        self.W_inv_sqrt = (eigenvectors / np.sqrt(eigenvalues)) @ eigenvectors.T
        self.W_inv = (eigenvectors / eigenvalues) @ eigenvectors.T

    def _coordinates(self, z):
        if _is_torch(z):
            return self.manifold._free_controls(z)
        z = np.asarray(z)
        if z.shape[-2:] == (5, 3):
            return z.reshape(*z.shape[:-2], 15)
        if z.shape[-1] != 15:
            raise ValueError("z must have shape (...,5,3) or (...,15)")
        return z

    def _restore_shape(self, flat, original):
        if original.shape[-2:] == (5, 3):
            return flat.reshape(*original.shape[:-2], 5, 3)
        return flat

    def whiten(self, z):
        """Apply W^{1/2}, preserving tensor shape, dtype, device and autograd."""
        flat = self._coordinates(z)
        matrix = _as_tensor(self.W_sqrt, flat)
        return self._restore_shape(flat @ matrix.T, z)

    def unwhiten(self, z_tilde):
        """Apply W^{-1/2}, preserving tensor shape, dtype, device and autograd."""
        flat = self._coordinates(z_tilde)
        matrix = _as_tensor(self.W_inv_sqrt, flat)
        return self._restore_shape(flat @ matrix.T, z_tilde)

    def metric_norm(self, z):
        """Euclidean norm of the whitened coordinates."""
        whitened = self._coordinates(self.whiten(z))
        xp = _xp(whitened)
        return xp.sqrt(xp.sum(whitened ** 2, dim=-1) if _is_torch(whitened)
                       else np.sum(whitened ** 2, axis=-1))

    def whiten_constraints(self, G):
        """Map constraint rows to whitened coordinates: G @ W^{-1/2}."""
        G = self._coordinates(G)
        matrix = _as_tensor(self.W_inv_sqrt, G)
        return G @ matrix.T


def evaluate_trajectory(p0, v0, a0, z, t_query, *, degree: int = 7,
                        horizon: float = 1.6, n_eval: int = 17):
    """Convenience evaluation on a freshly constructed anchored manifold."""
    return BernsteinManifold(degree, horizon, n_eval).evaluate(p0, v0, a0, z, t_query)
