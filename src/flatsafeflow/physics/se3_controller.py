"""Geometric SE(3) control on the differentially flat quadrotor outputs."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .quadrotor_6dof import QuadParams, QuadState, quat_to_rotmat


@dataclass
class SE3Gains:
    kp: float = 14.0
    kv: float = 7.5
    k_R: float = 4.5
    k_omega: float = 0.55
    min_collective: float = 0.25
    max_tilt_rad: float = math.radians(55.0)


class SE3Controller:
    """Lee et al. geometric controller with skew-vee attitude feedback."""

    def __init__(self, params: QuadParams | None = None, gains: SE3Gains | None = None):
        self.params = params or QuadParams()
        self.gains = gains or SE3Gains()

    @staticmethod
    def _vee(A: np.ndarray) -> np.ndarray:
        """Extract a vector from a skew-symmetric matrix (no factor of two)."""
        return np.array([A[2, 1], A[0, 2], A[1, 0]])

    def compute(self, state: QuadState, p_d: np.ndarray, v_d: np.ndarray,
                a_d: np.ndarray, j_d: np.ndarray, psi_d: float = 0.0,
                psi_dot: float = 0.0) -> tuple[np.ndarray, dict]:
        """Return (clipped rotor commands, diagnostics) for one flat reference."""
        R = quat_to_rotmat(state.q)
        m, g = self.params.mass, self.params.gravity
        F_d = m * (a_d - g) + self.gains.kp * (p_d - state.p) + self.gains.kv * (v_d - state.v)
        F_d[2] = max(F_d[2], self.gains.min_collective * m * (-g[2]))
        norm_F = float(np.linalg.norm(F_d))
        max_z = norm_F * math.cos(self.gains.max_tilt_rad)
        if F_d[2] < max_z:
            horizontal = math.hypot(F_d[0], F_d[1])
            scale = math.sqrt(max(norm_F * norm_F - max_z * max_z, 0.0)) / max(horizontal, 1e-12)
            F_d[0] *= scale
            F_d[1] *= scale
            F_d[2] = max_z
            norm_F = float(np.linalg.norm(F_d))
        b3 = F_d / norm_F
        c1 = np.array([math.cos(psi_d), math.sin(psi_d), 0.0])
        cross = np.cross(b3, c1)
        if np.linalg.norm(cross) < 1e-8:
            c1 = np.array([-math.sin(psi_d), math.cos(psi_d), 0.0])
            cross = np.cross(b3, c1)
        b2 = cross / np.linalg.norm(cross)
        b1 = np.cross(b2, b3)
        R_d = np.column_stack([b1, b2, b3])
        h_omega = m / norm_F * (j_d - np.dot(b3, j_d) * b3)
        # Differentiate the normalized thrust/heading frame. For tilted
        # thrust the heading rate alone does not give the body z component.
        dc1 = psi_dot * np.array([-c1[1], c1[0], 0.0])
        dcross = np.cross(h_omega, c1) + np.cross(b3, dc1)
        omega_d = np.array([-np.dot(h_omega, b2), np.dot(h_omega, b1),
                            -np.dot(b1, dcross) / np.linalg.norm(cross)])
        attitude_error = R_d.T @ R - R.T @ R_d
        e_R = 0.5 * self._vee(attitude_error)
        e_omega = state.omega - R.T @ R_d @ omega_d
        tau = -self.gains.k_R * e_R - self.gains.k_omega * e_omega + np.cross(state.omega, self.params.inertia @ state.omega)
        T_d = float(F_d @ (R @ np.array([0.0, 0.0, 1.0])))
        raw_rotors = self.params.M_alloc_inv @ np.concatenate([[T_d], tau])
        # Preserve collective and tilt authority before allocating yaw. A
        # saturated yaw correction would otherwise corrupt roll and pitch.
        mix = self.params.M_alloc_inv
        lo, hi = self.params.f_min, self.params.f_max
        collective = float(np.clip(T_d / 4, lo, hi))
        rp = mix[:, 1:3] @ tau[:2]
        fraction = min(1., (hi-collective)/max(1e-12, rp.max()),
                       (collective-lo)/max(1e-12, -rp.min()))
        base = collective + fraction*rp
        yaw = mix[:, 3]*tau[2]
        scale = min(1., float(np.min(np.where(yaw > 0, hi-base, base-lo)
                                     / np.maximum(np.abs(yaw), 1e-12))))
        f_cmd = np.clip(base + max(0., scale)*yaw, lo, hi)
        return f_cmd, {"F_d": F_d, "T_d": T_d, "R_d": R_d, "omega_d": omega_d,
                       "e_R": e_R, "e_omega": e_omega, "tau": tau,
                       "rotor_saturated": bool(np.any((raw_rotors < lo) | (raw_rotors > hi)))}
