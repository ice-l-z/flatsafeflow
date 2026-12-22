"""Native Windows/Linux PyBullet 240 Hz FlatSafeFlow benchmark environment."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Callable, Sequence

import gymnasium as gym
import numpy as np
import pybullet as p

from flatsafeflow.math.dynamic_hocbf import ObstacleSphere
from flatsafeflow.physics.quadrotor_6dof import (
    M_alloc, QuadParams, QuadState, WindField, quat_to_rotmat,
    quat_wxyz_to_xyzw, quat_xyzw_to_wxyz,
)
from flatsafeflow.physics.se3_controller import SE3Controller
from .perception import LocalNoisyDelayedPerception
from .scenarios import (
    ScenarioSpec, StaticBox, StaticPillar, generate_scenario,
    signed_box_clearance, signed_cylinder_clearance, static_clearance,
)
from .urdf_builder import ensure_quad_urdf


@dataclass
class _Episode:
    distance: float = 0.0
    path_length: float = 0.0
    min_clearance: float = math.inf
    collision_kind: str | None = None
    success: bool = False
    timed_out: bool = False
    saturated_steps: int = 0
    total_steps: int = 0
    peak_jerk: float = 0.0
    peak_reference_jerk: float = 0.0
    tracking_sum: float = 0.0
    tracking_count: int = 0
    speed_sum: float = 0.0
    speed_count: int = 0


class PyBulletQuadEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array", "gui"], "render_fps": 20}

    def __init__(self, scenario: ScenarioSpec, gui: bool = False, *,
                 sense_range: float = 9.0, latency_ms: float = 30.0,
                 sigma_p: float = 0.04, sigma_v: float = 0.18, add_noise: bool = True,
                 rotor_loss_pct: float = 0.0, mass_scale: float = 1.0,
                 pyb_freq: int = 240, ctrl_freq: int = 20, max_duration: float = 30.0,
                 drone_radius: float = 0.20, render_width: int = 640,
                 render_height: int = 480):
        super().__init__()
        if pyb_freq != 240 or ctrl_freq != 20 or pyb_freq % ctrl_freq:
            raise ValueError("this benchmark requires pyb_freq=240 and ctrl_freq=20")
        if not 0.0 <= rotor_loss_pct <= 25.0:
            raise ValueError("rotor_loss_pct must be in [0, 25]")
        if not 0.8 <= mass_scale <= 1.2:
            raise ValueError("mass_scale must be in [0.8, 1.2]")
        self.scenario = scenario
        self.gui = bool(gui)
        self.pyb_freq, self.ctrl_freq = pyb_freq, ctrl_freq
        self.n_substeps = pyb_freq // ctrl_freq
        self.physics_dt = 1.0 / pyb_freq
        self.control_dt = 1.0 / ctrl_freq
        self.params = QuadParams(dt=self.physics_dt)
        self.controller = SE3Controller(self.params)
        self.sense_range, self.latency_ms = sense_range, latency_ms
        self.sigma_p, self.sigma_v, self.add_noise = sigma_p, sigma_v, add_noise
        self.rotor_loss_pct, self.mass_scale = rotor_loss_pct, mass_scale
        self.max_duration, self.drone_radius = max_duration, drone_radius
        self.render_width, self.render_height = render_width, render_height
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        self.observation_space = gym.spaces.Dict({
            "ego_state": gym.spaces.Box(-np.inf, np.inf, (16,), dtype=np.float32),
            "obs_tokens": gym.spaces.Box(-np.inf, np.inf, (10, 9), dtype=np.float32),
        })
        self.client = p.connect(p.GUI if gui else p.DIRECT)
        if self.client < 0:
            raise RuntimeError("could not connect to PyBullet")
        self._closed = False
        p.setAdditionalSearchPath(str(ensure_quad_urdf().parent), physicsClientId=self.client)
        p.setGravity(0.0, 0.0, -9.81, physicsClientId=self.client)
        p.setTimeStep(self.physics_dt, physicsClientId=self.client)
        p.setPhysicsEngineParameter(numSolverIterations=20, fixedTimeStep=self.physics_dt,
                                    physicsClientId=self.client)
        self.drone_id = p.loadURDF(str(ensure_quad_urdf()), basePosition=scenario.start_pos.tolist(),
                                   useFixedBase=False, physicsClientId=self.client)
        p.changeDynamics(self.drone_id, -1, mass=self.params.mass * self.mass_scale,
                         localInertiaDiagonal=self.params.inertia.diagonal().tolist(),
                         linearDamping=0.0, angularDamping=0.0, physicsClientId=self.client)
        self._create_scene()
        self.wind = WindField(sigma=scenario.wind_sigma, tau=scenario.wind_tau, seed=scenario.seed)
        self.perception = LocalNoisyDelayedPerception(
            scenario.seed, latency_ms, sense_range, sigma_p, sigma_v, add_noise,
            drone_radius=drone_radius)
        self.state = QuadState(p=scenario.start_pos.copy())
        self.time = 0.0
        self.f_rot = np.full(4, self.params.mass * 9.81 / 4.0)
        self._episode = _Episode()
        for attr in ("_prev_pos", "_expert_prev_v", "_expert_prev_t", "_expert_last_plan", "_accel_t"):
            if hasattr(self, attr):
                delattr(self, attr)
        self._last_ref = None
        self._last_jerk = np.zeros(3)
        self._last_goal_dist = float(np.linalg.norm(scenario.start_pos - scenario.goal_pos))
        self.telemetry: dict = {}
        self._update_telemetry()

    def _create_scene(self):
        self.static_ids: list[tuple[str, int]] = []
        self.dynamic_ids: list[int] = []
        for pillar in self.scenario.static_pillars:
            shape = p.createCollisionShape(p.GEOM_CYLINDER, radius=pillar.radius,
                                           height=pillar.z_max - pillar.z_min,
                                           physicsClientId=self.client)
            visual = p.createVisualShape(p.GEOM_CYLINDER, radius=pillar.radius,
                                         length=pillar.z_max - pillar.z_min,
                                         rgbaColor=(0.42, 0.45, 0.48, 1.0), physicsClientId=self.client)
            body = p.createMultiBody(baseMass=0.0, baseCollisionShapeIndex=shape,
                                     baseVisualShapeIndex=visual,
                                     basePosition=[pillar.x, pillar.y, (pillar.z_min + pillar.z_max) / 2],
                                     physicsClientId=self.client)
            self.static_ids.append(("static", body))
        for box in self.scenario.static_boxes:
            half = (box.max_corner - box.min_corner) / 2
            center = (box.max_corner + box.min_corner) / 2
            shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=half.tolist(), physicsClientId=self.client)
            visual = p.createVisualShape(p.GEOM_BOX, halfExtents=half.tolist(), rgbaColor=box.color,
                                         physicsClientId=self.client)
            body = p.createMultiBody(baseMass=0.0, baseCollisionShapeIndex=shape,
                                     baseVisualShapeIndex=visual, basePosition=center.tolist(),
                                     physicsClientId=self.client)
            self.static_ids.append(("static", body))
        for obs in self.scenario.dynamic_obstacles:
            shape = p.createCollisionShape(p.GEOM_SPHERE, radius=obs.radius, physicsClientId=self.client)
            visual = p.createVisualShape(p.GEOM_SPHERE, radius=obs.radius,
                                         rgbaColor=(1.0, 0.48, 0.04, 1.0), physicsClientId=self.client)
            body = p.createMultiBody(baseMass=0.0, baseCollisionShapeIndex=shape,
                                     baseVisualShapeIndex=visual, basePosition=obs.pos(0.0).tolist(),
                                     physicsClientId=self.client)
            self.dynamic_ids.append(body)
        # Visual-only ground slab (no collision so bounds check handles z_min cleanly).
        p.createMultiBody(baseMass=0.0, baseCollisionShapeIndex=-1,
                          baseVisualShapeIndex=p.createVisualShape(
                              p.GEOM_BOX, halfExtents=[20, 12, 0.02],
                              rgbaColor=(0.82, 0.84, 0.86, 1.0), physicsClientId=self.client),
                          basePosition=[13.5, 0.0, 0.23], physicsClientId=self.client)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        episode_seed = self.scenario.seed if seed is None else seed
        self.wind.reset()
        self.wind.seed = episode_seed
        self.wind._rng = np.random.default_rng(episode_seed)
        self.perception.reset(episode_seed)
        self.time = 0.0
        self.f_rot = np.full(4, self.params.mass * 9.81 / 4.0)
        self._episode = _Episode()
        for attr in ("_prev_pos", "_expert_prev_v", "_expert_prev_t", "_expert_last_plan", "_accel_t"):
            if hasattr(self, attr):
                delattr(self, attr)
        self._last_ref = None
        self._last_jerk = np.zeros(3)
        self._last_goal_dist = float(np.linalg.norm(self.scenario.start_pos - self.scenario.goal_pos))
        p.resetBasePositionAndOrientation(self.drone_id, self.scenario.start_pos.tolist(),
                                          [0.0, 0.0, 0.0, 1.0], physicsClientId=self.client)
        p.resetBaseVelocity(self.drone_id, [0.0] * 3, [0.0] * 3, physicsClientId=self.client)
        p.changeDynamics(self.drone_id, -1, mass=self.params.mass * self.mass_scale,
                         localInertiaDiagonal=self.params.inertia.diagonal().tolist(),
                         linearDamping=0.0, angularDamping=0.0, physicsClientId=self.client)
        self._sync_state()
        self._prev_pos = self.state.p.copy()
        self._measured_acceleration = np.zeros(3)
        self.perception.update(self.time, self.scenario, self.state)
        self.get_local_obstacles()
        self._update_telemetry()
        return self.get_ego_observation(), {"time": self.time}

    @property
    def done(self) -> bool:
        return self.success or self.collided or self.timed_out

    @property
    def collided(self) -> bool:
        return self._episode.collision_kind is not None

    @property
    def collision_kind(self):
        return self._episode.collision_kind

    @property
    def success(self) -> bool:
        return self._episode.success

    @property
    def timed_out(self) -> bool:
        return self._episode.timed_out

    def _sync_state(self):
        pos, quat_xyzw = p.getBasePositionAndOrientation(self.drone_id, physicsClientId=self.client)
        vel, omega_world = p.getBaseVelocity(self.drone_id, physicsClientId=self.client)
        q_wxyz = quat_xyzw_to_wxyz(quat_xyzw)
        R = quat_to_rotmat(q_wxyz)
        # PyBullet returns angular velocity in WORLD frame; QuadState/SE3Controller use BODY frame.
        omega_body = R.T @ np.asarray(omega_world, dtype=np.float64)
        self.state = QuadState(np.asarray(pos, dtype=np.float64),
                               np.asarray(vel, dtype=np.float64),
                               q_wxyz, omega_body, self.f_rot.copy())

    def get_state(self) -> QuadState:
        self._sync_state()
        return self.state.copy()

    def set_rotor_thrust(self, f_cmd: Sequence[float], duration: float = 0.05) -> None:
        """Low-level test/control API; advances exactly 240 Hz substeps."""
        steps = max(1, int(round(duration * self.pyb_freq)))
        f_cmd = np.clip(np.asarray(f_cmd, dtype=float), self.params.f_min, self.params.f_max)
        for _ in range(steps):
            if self.done:
                break
            self._physics_substep(f_cmd)

    def _physics_substep(self, f_cmd: np.ndarray):
        t = self.time
        wind = self.wind.sample(self.state.p, t)
        for body, obs in zip(self.dynamic_ids, self.scenario.dynamic_obstacles):
            p.resetBasePositionAndOrientation(body, obs.pos(t).tolist(), [0.0, 0.0, 0.0, 1.0],
                                              physicsClientId=self.client)
            p.resetBaseVelocity(body, obs.vel(t).tolist(), [0.0, 0.0, 0.0], physicsClientId=self.client)
        target = np.clip(f_cmd, self.params.f_min, self.params.f_max)
        alpha = 1.0 - math.exp(-self.physics_dt / self.params.tau_m)
        f_prev = self.f_rot.copy()
        self.f_rot = np.clip(self.f_rot + alpha * (target - self.f_rot),
                             self.params.f_min, self.params.f_max)
        # Trapezoidal motor thrust average matches RK4 midpoint accuracy.
        effective = 0.5 * (f_prev + self.f_rot)
        if self.rotor_loss_pct:
            effective[0] *= 1.0 - self.rotor_loss_pct / 100.0
        R = quat_to_rotmat(self.state.q)
        v_air = self.state.v - wind
        force = (R @ np.array([0.0, 0.0, effective.sum()])
                 - self.params.k_d1 * v_air - self.params.k_d2 * np.linalg.norm(v_air) * v_air)
        torque_world = R @ (M_alloc[1:, :] @ effective)
        p.applyExternalForce(self.drone_id, -1, force.tolist(), self.state.p.tolist(),
                             flags=p.WORLD_FRAME, physicsClientId=self.client)
        p.applyExternalTorque(self.drone_id, -1, torque_world.tolist(), flags=p.WORLD_FRAME,
                              physicsClientId=self.client)
        self._episode.saturated_steps += int(np.any(target >= self.params.f_max - 1e-10)
                                             or np.any(target <= self.params.f_min + 1e-10))
        self._episode.total_steps += 1
        prev_v = self.state.v.copy()
        p.stepSimulation(physicsClientId=self.client)
        self.time += self.physics_dt
        self._sync_state()
        current_acceleration = (self.state.v-prev_v)/self.physics_dt
        if self._episode.total_steps > 1:
            jerk = np.linalg.norm(current_acceleration-self._measured_acceleration)/self.physics_dt
            self._episode.peak_jerk = max(self._episode.peak_jerk, float(jerk))
        self._measured_acceleration = current_acceleration
        self.perception.update(self.time, self.scenario, self.state)
        self._check_collision_and_progress()
        R = quat_to_rotmat(self.state.q)
        if R[2, 2] < 0.0 and not self.collided:
            self._episode.collision_kind = "flip"
        if self.time >= self.max_duration and not self.done:
            self._episode.timed_out = True
        self._update_telemetry()

    def _clearances(self, pos: np.ndarray, dynamic: bool = True):
        values = [("static", signed_cylinder_clearance(pos, o, self.drone_radius))
                  for o in self.scenario.static_pillars]
        values += [("static", signed_box_clearance(pos, b, self.drone_radius))
                   for b in self.scenario.static_boxes]
        if dynamic:
            values += [("dynamic", float(np.linalg.norm(pos - o.pos(self.time)) - o.radius - self.drone_radius))
                       for o in self.scenario.dynamic_obstacles]
        bounds = min(float(np.min(pos - self.scenario.arena_min)),
                     float(np.min(self.scenario.arena_max - pos)))
        values.append(("bounds", bounds - self.drone_radius))
        return values

    def _check_collision_and_progress(self):
        pos = self.state.p
        # Arc length uses the previous physics substep position.
        if hasattr(self, "_prev_pos"):
            self._episode.path_length += float(np.linalg.norm(pos - self._prev_pos))
        self._prev_pos = pos.copy()
        self._episode.speed_sum += float(np.linalg.norm(self.state.v))
        self._episode.speed_count += 1
        values = self._clearances(pos)
        clearance = min(v for _, v in values)
        self._episode.min_clearance = min(self._episode.min_clearance, clearance)
        contact_kind = None
        if p.getContactPoints(bodyA=self.drone_id, physicsClientId=self.client):
            contact_kind = min(values, key=lambda item: item[1])[0]
        if clearance <= 0.0 and not self.collided:
            self._episode.collision_kind = min(values, key=lambda item: item[1])[0]
        elif contact_kind and not self.collided:
            self._episode.collision_kind = contact_kind
        if not self.collided and not self.success:
            goal_dist = float(np.linalg.norm(pos - self.scenario.goal_pos))
            if goal_dist <= 1.2:
                self._episode.success = True
            self._last_goal_dist = goal_dist

    def _update_telemetry(self):
        ep = self._episode
        elapsed = max(self.time, 1e-12)
        opt_len = max(float(np.linalg.norm(self.scenario.goal_pos - self.scenario.start_pos)),
                      self.scenario.optimal_path_length, 1e-12)
        spl = (opt_len / max(ep.path_length, opt_len)) if ep.success else 0.0
        self.telemetry = {
            "success": ep.success, "collided": self.collided, "collision_kind": ep.collision_kind,
            "min_clearance": float(ep.min_clearance), "path_length": ep.path_length,
            "spl": float(spl), "mean_speed": ep.speed_sum / max(ep.speed_count, 1),
            "peak_jerk": ep.peak_jerk, "peak_reference_jerk": ep.peak_reference_jerk,
            "rotor_sat_ratio": ep.saturated_steps / max(ep.total_steps, 1),
            "mean_tracking_err": ep.tracking_sum / max(ep.tracking_count, 1),
            "elapsed_time": self.time, "timed_out": ep.timed_out,
        }
        for name, value in self.telemetry.items():
            if name not in {"success", "collided", "collision_kind", "timed_out"}:
                setattr(self, name, value)

    def step_trajectory(self, traj_fn: Callable, duration: float = 0.05) -> tuple[dict, float, bool, bool, dict]:
        steps = max(1, int(round(duration * self.pyb_freq)))
        for _ in range(steps):
            if self.done:
                break
            p_d, v_d, a_d, j_d, psi_d, psi_dot = traj_fn(self.time)
            f_cmd, _ = self.controller.compute(self.state, p_d, v_d, a_d, j_d, psi_d, psi_dot)
            ep = self._episode
            ep.tracking_sum += float(np.linalg.norm(self.state.p - p_d))
            ep.tracking_count += 1
            ep.peak_reference_jerk = max(ep.peak_reference_jerk, float(np.linalg.norm(j_d)))
            self._last_jerk = np.asarray(j_d)
            self._physics_substep(f_cmd)
        obs = self.get_ego_observation()
        terminated, truncated = self.collided or self.success, self.timed_out
        return obs, 0.0, terminated, truncated, dict(self.telemetry)

    def step_accel(self, a_cmd: Sequence[float], psi_d: float = 0.0,
                   duration: float = 0.05) -> tuple[dict, float, bool, bool, dict]:
        a_cmd = np.asarray(a_cmd, dtype=float)
        def reference(t):
            dt = max(t - getattr(self, "_accel_t", t), self.physics_dt)
            v_d = self.state.v + a_cmd * dt
            p_d = self.state.p + self.state.v * dt + 0.5 * a_cmd * dt ** 2
            self._accel_t = t
            return p_d, v_d, a_cmd, np.zeros(3), psi_d, 0.0
        return self.step_trajectory(reference, duration)

    def step(self, action):
        return self.step_accel(np.asarray(action, dtype=float) * 9.81)

    def get_local_obstacles(self, state: QuadState | None = None,
                            sense_range: float | None = None, add_noise: bool | None = None):
        if sense_range is not None and not 8.0 <= sense_range <= 10.0:
            raise ValueError("sense_range must be in [8, 10]")
        if add_noise is not None:
            old = self.perception.add_noise
            self.perception.add_noise = add_noise
            result = self.perception.get_local_obstacles(state or self.get_state(), self.time)
            self.perception.add_noise = old
            return result
        return self.perception.get_local_obstacles(state or self.get_state(), self.time)

    def get_ego_observation(self, max_obs: int = 10):
        state = self.get_state()
        self.get_local_obstacles(state)
        state.a = getattr(self, "_measured_acceleration", np.zeros(3)).copy()
        return self.perception.build_ego_observation(state, self.scenario.goal_pos, max_obs)

    def global_obstacles(self, *, radius_inflation: float = 0.0) -> list[ObstacleSphere]:
        from .perception import _pillar_sphere, _box_sphere
        result = []
        for pillar in self.scenario.static_pillars:
            pos, radius = _pillar_sphere(self.state.p, pillar, radius_inflation)
            result.append(ObstacleSphere(pos, np.zeros(3), radius, 0.0))
        for box in self.scenario.static_boxes:
            pos, radius = _box_sphere(self.state.p, box, radius_inflation)
            result.append(ObstacleSphere(pos, np.zeros(3), max(radius, 0.05), 0.0))
        for obs in self.scenario.dynamic_obstacles:
            result.append(ObstacleSphere(obs.pos(self.time), obs.vel(self.time),
                                         obs.radius + radius_inflation, obs.max_accel,
                                         uncertainty_v=0.0, uncertainty_p=0.0, latency=0.0))
        return result

    def draw_debug_trajectories(self, candidates_world, selected_world=None):
        for body in getattr(self, "_debug_ids", []):
            p.removeUserDebugItem(body, physicsClientId=self.client)
        self._debug_ids = []
        for path in candidates_world:
            path = np.asarray(path)
            if len(path) < 2:
                continue
            pts = path[::max(1, len(path) // 6)]
            if not np.allclose(pts[-1], path[-1]):
                pts = np.vstack([pts, path[-1]])
            for a, b in zip(pts[:-1], pts[1:]):
                line = p.addUserDebugLine(a.tolist(), b.tolist(), [0.3, 0.6, 1.0, 0.45],
                                          lineWidth=1.0, physicsClientId=self.client)
                self._debug_ids.append(line)
        if selected_world is not None and len(selected_world) >= 2:
            for a, b in zip(selected_world[:-1], selected_world[1:]):
                line = p.addUserDebugLine(np.asarray(a).tolist(), np.asarray(b).tolist(),
                                          [1.0, 0.15, 0.05, 1.0], lineWidth=3.0,
                                          physicsClientId=self.client)
                self._debug_ids.append(line)

    def render_camera(self, view: str = "chase", width: int = 640, height: int = 480) -> np.ndarray:
        if view not in ("chase", "top", "iso"):
            raise ValueError("view must be chase, top, or iso")
        if view == "top":
            eye, up = [self.state.p[0], self.state.p[1], self.state.p[2] + 25.0], [0.0, 1.0, 0.0]
        elif view == "iso":
            eye, up = (self.state.p + np.array([8.0, -10.0, 7.0])).tolist(), [0.0, 0.0, 1.0]
        else:
            forward = np.array([math.cos(math.atan2(self.scenario.goal_pos[1] - self.state.p[1],
                                                    self.scenario.goal_pos[0] - self.state.p[0])),
                                math.sin(math.atan2(self.scenario.goal_pos[1] - self.state.p[1],
                                                    self.scenario.goal_pos[0] - self.state.p[0])), 0.0])
            eye, up = (self.state.p - 4.0 * forward + np.array([0.0, 0.0, 2.2])).tolist(), [0.0, 0.0, 1.0]
        view_mat = p.computeViewMatrix(cameraEyePosition=eye,
                                       cameraTargetPosition=self.state.p.tolist(),
                                       cameraUpVector=up, physicsClientId=self.client)
        proj_mat = p.computeProjectionMatrixFOV(fov=60.0, aspect=float(width) / max(height, 1),
                                                nearVal=0.1, farVal=80.0, physicsClientId=self.client)
        image = p.getCameraImage(width, height, viewMatrix=view_mat, projectionMatrix=proj_mat,
                                 physicsClientId=self.client)
        rgb = np.asarray(image[2], dtype=np.uint8).reshape(height, width, 4)[:, :, :3].copy()
        return rgb

    def close(self):
        if not self._closed:
            p.disconnect(physicsClientId=self.client)
            self._closed = True

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def gui_active(gui: bool) -> bool:
    return bool(gui)
