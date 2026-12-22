"""Causal finite-range noisy perception with exact delayed snapshots."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
import math

import numpy as np

from flatsafeflow.math.dynamic_hocbf import ObstacleSphere
from flatsafeflow.physics.quadrotor_6dof import (
    QuadState, ego_yaw_to_world, world_to_ego_yaw, yaw_from_quat,
)
from .scenarios import ScenarioSpec, signed_box_clearance


@dataclass
class _Snapshot:
    t: float
    obstacles: list[ObstacleSphere]
    measurements: dict = field(default_factory=dict)


def _pillar_sphere(center: np.ndarray, pillar, radius_inflation: float = 0.0) -> tuple[np.ndarray, float]:
    """Exact cylinder axis point closest in z with true cylinder radius."""
    z = float(np.clip(center[2], pillar.z_min, pillar.z_max))
    return np.array([pillar.x, pillar.y, z], dtype=np.float64), float(pillar.radius + radius_inflation)


def _box_sphere(center: np.ndarray, box, radius_inflation: float = 0.0) -> tuple[np.ndarray, float]:
    """Exact closest point on the AABB surface as a small tangent sphere proxy."""
    closest = np.clip(center, box.min_corner, box.max_corner).astype(np.float64)
    if float(np.linalg.norm(center - closest)) < 1e-12:
        # Inside a box: snap to the nearest face.
        faces = [(center[k] - box.min_corner[k], k, box.min_corner[k])
                 for k in range(3)]
        faces += [(box.max_corner[k] - center[k], k, box.max_corner[k]) for k in range(3)]
        _, k, coord = min(faces)
        closest = np.asarray(center, dtype=np.float64).copy()
        closest[k] = coord
    return closest, float(0.05 + radius_inflation)


# 3D isotropic Gaussian Euclidean-norm 95% confidence factor: sqrt(chi2.ppf(0.95, df=3)).
# Note: k=2.0 gives P(||e||_2 <= 2*sigma) = 73.85% in 3D (NOT 95.4% marginal per-axis!).
CHI2_3D_95_SCALE = math.sqrt(7.814727903251179)


class LocalNoisyDelayedPerception:
    """Causal ring buffer; only delayed in-range states are ever returned.

    Gaussian uncertainty note (P0-5): for 3D independent isotropic Gaussian noise
    N(0, sigma^2 I_3), the radius k*sigma covers P(||e||_2 <= 2*sigma) ~= 73.85%
    at k=2.0 (NOT 95.4%!). Pass ``uncertainty_sigma_scale=CHI2_3D_95_SCALE``
    (~2.7955) for 95.0% single-obstacle, single-time 3D spherical containment.
    Neither value guarantees zero violation across unbounded tails or unions of
    multiple obstacles/time steps.
    """
    def __init__(self, seed: int = 0, latency_ms: float = 30.0, sense_range: float = 9.0,
                 sigma_p: float = 0.04, sigma_v: float = 0.18, add_noise: bool = True,
                 add_uncertainty: bool = True, drone_radius: float = 0.20,
                 max_buffer_seconds: float = 2.0,
                 uncertainty_sigma_scale: float = 2.0):
        if not 0.0 <= latency_ms <= 80.0:
            raise ValueError("latency_ms must be in [0, 80]")
        if not 8.0 <= sense_range <= 10.0:
            raise ValueError("sense_range must be in [8, 10]")
        if not math.isfinite(uncertainty_sigma_scale) or uncertainty_sigma_scale < 0.0:
            raise ValueError("uncertainty_sigma_scale must be finite and nonnegative")
        self.latency = float(latency_ms) / 1000.0
        self.latency_ms = float(latency_ms)
        self.sense_range = float(sense_range)
        self.sigma_p, self.sigma_v = float(sigma_p), float(sigma_v)
        self.uncertainty_sigma_scale = float(uncertainty_sigma_scale)
        self.add_noise = bool(add_noise)
        self.add_uncertainty = bool(add_uncertainty)
        self.drone_radius = float(drone_radius)
        self.rng = np.random.default_rng(seed)
        self.buffer: deque[_Snapshot] = deque()
        self.max_buffer_seconds = max_buffer_seconds
        self.last_snapshot: list[ObstacleSphere] = []

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.buffer.clear()
        self.last_snapshot = []

    def update(self, t: float, scenario: ScenarioSpec, state: QuadState) -> None:
        """Capture the current true local state; retrieval is delayed causally."""
        center = np.asarray(state.p, dtype=float)
        obstacles: list[ObstacleSphere] = []
        for pillar in scenario.static_pillars:
            pos, radius = _pillar_sphere(center, pillar)
            offsets = (np.array([0.,0.,pillar.z_min-pos[2]]), np.array([0.,0.,pillar.z_max-pos[2]]))
            if np.linalg.norm(center - pos) - radius <= self.sense_range:
                obstacles.append(ObstacleSphere(pos, np.zeros(3), radius, 0.0, shape_offsets=offsets, is_dynamic=False))
        for box in scenario.static_boxes:
            pos, radius = _box_sphere(center, box)
            offsets = (box.min_corner-pos, box.max_corner-pos)
            if np.linalg.norm(center - pos) - radius <= self.sense_range:
                obstacles.append(ObstacleSphere(pos, np.zeros(3), radius, 0.0, shape_offsets=offsets, is_dynamic=False))
        for obs in scenario.dynamic_obstacles:
            pos = obs.pos(t)
            if np.linalg.norm(center - pos) - obs.radius <= self.sense_range:
                obstacles.append(ObstacleSphere(pos, obs.vel(t), float(obs.radius),
                                                obs.max_accel, is_dynamic=True))
        self.buffer.append(_Snapshot(float(t), obstacles))
        while self.buffer and self.buffer[0].t < t - self.max_buffer_seconds:
            self.buffer.popleft()

    def get_local_obstacles(self, state: QuadState, t: float | None = None) -> list[ObstacleSphere]:
        t = float(self.buffer[-1].t) if t is None and self.buffer else (0.0 if t is None else float(t))
        available = self.buffer[0].t + self.latency if self.buffer else math.inf
        if t < available:
            return []
        # Exact causal snapshot at t-latency (latest sample not newer than it).
        target = t - self.latency
        chosen = None
        for snap in self.buffer:
            if snap.t <= target + 1e-12:
                chosen = snap
            else:
                break
        if chosen is None:
            return []
        result = []
        noisy = self.add_noise
        uncertain = self.add_uncertainty or self.add_noise or self.latency > 0.0
        # Cache sensor noise once per snapshot and mode.
        key = (noisy, uncertain)
        if key in chosen.measurements:
            self.last_snapshot = [replace(item, latency=max(0., t-chosen.t))
                                  for item in chosen.measurements[key]]
            return self.last_snapshot
        for obs in chosen.obstacles:
            p = obs.pos + (self.rng.normal(0.0, self.sigma_p, 3) if noisy else 0.0)
            v = obs.vel + (self.rng.normal(0.0, self.sigma_v, 3) if noisy else 0.0)
            result.append(ObstacleSphere(p, v, obs.radius, obs.max_accel,
                                         uncertainty_v=self.uncertainty_sigma_scale * self.sigma_v if uncertain else 0.0,
                                         uncertainty_p=self.uncertainty_sigma_scale * self.sigma_p if uncertain else 0.0,
                                         latency=max(0., t-chosen.t),
                                         shape_offsets=obs.shape_offsets, is_dynamic=obs.is_dynamic))
        chosen.measurements[key] = result
        self.last_snapshot = result
        return result

    def build_ego_observation(self, state: QuadState, goal_pos: np.ndarray,
                              max_obs: int = 10) -> tuple[np.ndarray, np.ndarray]:
        goal_pos = np.asarray(goal_pos, dtype=float)
        yaw = yaw_from_quat(state.q)
        rel_goal = goal_pos - state.p
        distance = float(np.linalg.norm(rel_goal))
        # Gravity in the body frame is obtained by rotating world -g.
        from flatsafeflow.physics.quadrotor_6dof import quat_to_rotmat
        g_body = quat_to_rotmat(state.q).T @ np.array([0.0, 0.0, 9.81])
        ego = np.concatenate([world_to_ego_yaw(rel_goal, yaw),
                              world_to_ego_yaw(rel_goal / max(distance, 1e-12), yaw),
                              [distance], world_to_ego_yaw(state.v, yaw),
                              world_to_ego_yaw(state.a if hasattr(state, "a") else np.zeros(3), yaw),
                              g_body])
        tokens = np.zeros((max_obs, 9), dtype=np.float64)
        ordered = sorted(self.last_snapshot, key=lambda o: float(np.linalg.norm(o.pos - state.p)))
        for i, obs in enumerate(ordered[:max_obs]):
            # Remove latency compensation so tokens represent the measured state.
            rel_p = obs.pos - state.p
            tokens[i, :3] = world_to_ego_yaw(rel_p, yaw)
            tokens[i, 3:6] = world_to_ego_yaw(obs.vel, yaw)
            tokens[i, 6:9] = [obs.radius, float(obs.is_dynamic if obs.is_dynamic is not None else np.linalg.norm(obs.vel)>1e-8), 1.0]
        return ego.astype(np.float32), tokens.astype(np.float32)
