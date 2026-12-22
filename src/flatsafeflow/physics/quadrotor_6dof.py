"""Exact ENU world / FLU body quadrotor model from proposal Sections 2.1--2.4.

Quaternions are scalar-first ``[qw, qx, qy, qz]`` and map body vectors to
world vectors.  All public dynamics operations use float64 and no CUDA.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Iterable

import numpy as np


def quat_to_rotmat(q: Iterable[float]) -> np.ndarray:
    """Return the Body->World rotation matrix for a scalar-first quaternion."""
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (4,):
        raise ValueError("quaternion must have shape (4,)")
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert an SO(3) matrix to a canonical (w >= 0) unit quaternion."""
    R = np.asarray(R, dtype=np.float64)
    if R.shape != (3, 3):
        raise ValueError("rotation matrix must have shape (3, 3)")
    trace = np.trace(R)
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s,
                      (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    else:
        i = int(np.argmax(np.diag(R)))
        if i == 0:
            s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s,
                          (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
        elif i == 1:
            s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s,
                          0.25 * s, (R[1, 2] + R[2, 1]) / s])
        else:
            s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s,
                          (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    q /= np.linalg.norm(q)
    return -q if q[0] < 0.0 else q


def quat_multiply(q: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Hamilton product q ⊗ r for scalar-first quaternions."""
    w1, x1, y1, z1 = q
    w2, x2, y2, z2 = r
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def quat_wxyz_to_xyzw(q: Iterable[float]) -> np.ndarray:
    """Convert scalar-first [qw,qx,qy,qz] to PyBullet [qx,qy,qz,qw]."""
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (4,):
        raise ValueError("quaternion must have shape (4,)")
    return q[[1, 2, 3, 0]].copy()


def quat_xyzw_to_wxyz(q: Iterable[float]) -> np.ndarray:
    """Convert PyBullet [qx,qy,qz,qw] to scalar-first [qw,qx,qy,qz]."""
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (4,):
        raise ValueError("quaternion must have shape (4,)")
    return q[[3, 0, 1, 2]].copy()


def quat_to_euler_zyx(q: Iterable[float]) -> np.ndarray:
    """Return intrinsic ZYX Euler angles [roll, pitch, yaw] in radians."""
    R = quat_to_rotmat(q)
    pitch = math.asin(float(np.clip(-R[2, 0], -1.0, 1.0)))
    roll = math.atan2(R[2, 1], R[2, 2])
    yaw = math.atan2(R[1, 0], R[0, 0])
    return np.array([roll, pitch, yaw])


def yaw_from_quat(q: Iterable[float]) -> float:
    """World yaw of the body x axis, in radians (ENU clockwise viewed above)."""
    R = quat_to_rotmat(q)
    return math.atan2(R[1, 0], R[0, 0])


def world_to_ego_yaw(vectors: np.ndarray, yaw: float) -> np.ndarray:
    """Rotate world-frame horizontal vectors into a frame yawed by ``yaw``."""
    vectors = np.asarray(vectors, dtype=np.float64)
    c, s = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    return vectors @ Rz.T


def ego_yaw_to_world(vectors: np.ndarray, yaw: float) -> np.ndarray:
    """Rotate yaw-relative vectors into the ENU world frame."""
    vectors = np.asarray(vectors, dtype=np.float64)
    c, s = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return vectors @ Rz.T


@dataclass
class QuadParams:
    mass: float = 1.0
    arm: float = 0.17
    yaw_drag_to_thrust: float = 0.016
    inertia: np.ndarray = field(default_factory=lambda: np.diag([0.0082, 0.0082, 0.0149]))
    tau_m: float = 0.03
    f_min: float = 0.0
    f_max: float = 7.5
    k_d1: float = 0.12
    k_d2: float = 0.025
    gravity: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, -9.81]))
    dt: float = 0.005

    @property
    def d(self) -> float:
        return self.arm / math.sqrt(2.0)

    @property
    def M_alloc(self) -> np.ndarray:
        d, c = self.d, self.yaw_drag_to_thrust
        return np.array([
            [1, 1, 1, 1],
            [d, -d, -d, d],
            [-d, -d, d, d],
            [-c, c, -c, c],
        ], dtype=np.float64)

    @property
    def M_alloc_inv(self) -> np.ndarray:
        return np.linalg.inv(self.M_alloc)


# Module-level exact allocation matrices for the proposal's default parameters.
M_alloc = QuadParams().M_alloc
M_alloc_inv = QuadParams().M_alloc_inv


@dataclass
class QuadState:
    p: np.ndarray = field(default_factory=lambda: np.zeros(3))
    v: np.ndarray = field(default_factory=lambda: np.zeros(3))
    q: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    omega: np.ndarray = field(default_factory=lambda: np.zeros(3))
    f_rot: np.ndarray = field(default_factory=lambda: np.full(4, 9.81 / 4.0))

    def copy(self) -> "QuadState":
        return QuadState(self.p.copy(), self.v.copy(), self.q.copy(), self.omega.copy(), self.f_rot.copy())

    def as_vector(self) -> np.ndarray:
        return np.concatenate([self.p, self.v, self.q, self.omega, self.f_rot])


@dataclass
class WindField:
    """3-D vector Ornstein-Uhlenbeck process with reproducible exact updates.

    sigma is the stationary standard deviation (m/s); tau is the correlation
    time (s). Calls at nonuniform RK4 substep times use the exact OU transition,
    so identical time queries produce identical results for a fixed seed.
    """
    sigma: float = 0.6
    tau: float = 1.2
    seed: int = 0
    _value: np.ndarray = field(default_factory=lambda: np.zeros(3), init=False, repr=False)
    _last_t: float = field(default=0.0, init=False, repr=False)
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.sigma < 0.0 or self.tau <= 0.0:
            raise ValueError("sigma >= 0 and tau > 0 required")
        self.reset()

    def reset(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self._value = np.zeros(3)
        self._last_t = 0.0

    def sample(self, p: np.ndarray | None = None, t: float = 0.0) -> np.ndarray:
        """Sample wind at time t; p is accepted for a homogeneous wind field."""
        if t < self._last_t:
            raise ValueError("wind sampling times must be nondecreasing")
        dt = t - self._last_t
        if dt > 0.0:
            decay = math.exp(-dt / self.tau)
            stationary_std = self.sigma * math.sqrt(max(0.0, 1.0 - decay * decay))
            self._value = decay * self._value + stationary_std * self._rng.standard_normal(3)
            self._last_t = t
        return self._value.copy()


@dataclass
class StepTelemetry:
    t: float
    rotor_saturated: bool
    tilt_rad: float
    world_accel: np.ndarray
    is_flipped: bool


class QuadrotorDynamics:
    """RK4 rigid-body simulator with clipped commands and first-order motors."""

    def __init__(self, params: QuadParams | None = None, state: QuadState | None = None,
                 wind: WindField | None = None):
        self.params = params or QuadParams()
        self.state = state or QuadState()
        self.wind = wind or WindField()
        self.t = 0.0
        self.last_telemetry: StepTelemetry | None = None

    def set_command(self, wrench: np.ndarray) -> np.ndarray:
        """Convert world [T, tau_x, tau_y, tau_z] to clipped rotor commands."""
        wrench = np.asarray(wrench, dtype=np.float64)
        if wrench.shape != (4,):
            raise ValueError("wrench must be [T, tau_x, tau_y, tau_z]")
        return np.clip(self.params.M_alloc_inv @ wrench, self.params.f_min, self.params.f_max)

    def _derivative(self, y: np.ndarray, t: float, f_cmd: np.ndarray) -> np.ndarray:
        p, v, q, omega = y[0:3], y[3:6], y[6:10], y[10:13]
        q = q / np.linalg.norm(q)
        R = quat_to_rotmat(q)
        v_air = v - self.wind.sample(p, t)
        accel = (R @ np.array([0.0, 0.0, float(y[13:17].sum())]) - self.params.k_d1 * v_air
                 - self.params.k_d2 * np.linalg.norm(v_air) * v_air) / self.params.mass + self.params.gravity
        dq = 0.5 * quat_multiply(q, np.concatenate([[0.0], omega]))
        torque = self.params.M_alloc[1:, :] @ y[13:17]
        J = self.params.inertia
        domega = np.linalg.solve(J, torque - np.cross(omega, J @ omega))
        target = np.clip(f_cmd, self.params.f_min, self.params.f_max)
        df = (target - y[13:17]) / self.params.tau_m
        return np.concatenate([v, accel, dq, domega, df])

    def step(self, f_cmd: np.ndarray) -> StepTelemetry:
        """Advance one dt and return exact post-step telemetry."""
        f_cmd = np.asarray(f_cmd, dtype=np.float64)
        if f_cmd.shape != (4,):
            raise ValueError("f_cmd must contain four rotor thrusts")
        saturated = bool(np.any(f_cmd < self.params.f_min) or
                         np.any(f_cmd > self.params.f_max))
        f_cmd = np.clip(f_cmd, self.params.f_min, self.params.f_max)
        y = self.state.as_vector().copy()
        dt = self.params.dt
        k1 = self._derivative(y, self.t, f_cmd)
        k2 = self._derivative(y + 0.5 * dt * k1, self.t + 0.5 * dt, f_cmd)
        k3 = self._derivative(y + 0.5 * dt * k2, self.t + 0.5 * dt, f_cmd)
        k4 = self._derivative(y + dt * k3, self.t + dt, f_cmd)
        y += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        y[6:10] /= np.linalg.norm(y[6:10])
        self.state = QuadState(y[0:3], y[3:6], y[6:10], y[10:13], y[13:17])
        self.t += dt
        R = quat_to_rotmat(self.state.q)
        v_air = self.state.v - self.wind.sample(self.state.p, self.t)
        accel = (R @ np.array([0.0, 0.0, self.state.f_rot.sum()]) - self.params.k_d1 * v_air
                 - self.params.k_d2 * np.linalg.norm(v_air) * v_air) / self.params.mass + self.params.gravity
        saturated = saturated or bool(np.any(self.state.f_rot < self.params.f_min - 1e-10) or
                                      np.any(self.state.f_rot > self.params.f_max + 1e-10))
        telemetry = StepTelemetry(self.t, saturated, math.acos(float(np.clip(R[2, 2], -1.0, 1.0))),
                                  accel, bool(R[2, 2] < 0.25))
        self.last_telemetry = telemetry
        return telemetry
