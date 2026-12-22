"""Reactive PD goal seeking filtered by the Part 1 Dynamic-HOCBF QP."""
from __future__ import annotations

import time

import numpy as np

from flatsafeflow.math.dynamic_hocbf import ReactiveHOCBFController

from .base import BasePlanner, PlanResult


class ReactiveHOCBFPlanner(BasePlanner):
    name = "reactive_hocbf"

    def __init__(self, horizon=0.5, kp=2.5, kd=3.5, cruise_speed=2.8, **kwargs):
        self.horizon = float(horizon)
        self.kp, self.kd = float(kp), float(kd)
        self.cruise_speed = float(cruise_speed)
        self.controller = ReactiveHOCBFController(a_max=12.0, drone_radius=0.20,
                                                  buffer=0.06, **kwargs)
        self.reset()

    def reset(self):
        super().reset()

    def plan(self, obs, state, local_obstacles, goal_pos, t_now,
             arena_bounds=None) -> PlanResult:
        start = time.perf_counter()
        p = np.asarray(state.p, dtype=np.float64)
        v = np.asarray(state.v, dtype=np.float64)
        goal = np.asarray(goal_pos, dtype=np.float64)
        delta = goal - p
        distance = float(np.linalg.norm(delta))
        desired_v = delta * min(1.0, self.cruise_speed / max(distance, 1e-12))
        if distance < 0.5:
            desired_v *= distance / 0.5
        a_nom = self.kp * delta + self.kd * (desired_v - v)
        if arena_bounds is not None:
            low, high = (np.asarray(x, dtype=np.float64) for x in arena_bounds)
            margin = 0.8
            a_nom += 3.0 * (np.maximum(low + margin - p, 0.0)
                            - np.maximum(p - (high - margin), 0.0))
            a_nom -= 2.0 * np.maximum(low + margin - p, 0.0) * np.minimum(v, 0.0)
            a_nom -= 2.0 * np.maximum(p - (high - margin), 0.0) * np.maximum(v, 0.0)
        speed = float(np.linalg.norm(v))
        if speed > self.cruise_speed:
            a_nom -= 2.0 * (speed - self.cruise_speed) * v / max(speed, 1e-12)
        norm = float(np.linalg.norm(a_nom))
        if norm > 10.0:
            a_nom *= 10.0 / norm
        # t=0.0 is intentional: ObstacleSphere.position already compensates latency.
        a_safe, info = self.controller.filter(p, v, a_nom, local_obstacles, 0.0)
        a_safe = np.asarray(a_safe, dtype=np.float64)
        p0, v0 = p.copy(), v.copy()

        def traj_fn(t_world):
            dt = float(np.clip(t_world - t_now, 0.0, self.horizon))
            return (p0 + v0 * dt + 0.5 * a_safe * dt ** 2,
                    v0 + a_safe * dt, a_safe.copy(), np.zeros(3), 0.0, 0.0)

        dt = np.linspace(0.0, self.horizon, 11)
        samples = p0[None, :] + dt[:, None] * v0[None, :] + 0.5 * dt[:, None] ** 2 * a_safe
        elapsed = (time.perf_counter() - start) * 1000.0
        result = PlanResult(traj_fn, [samples.copy()], samples, elapsed,
                            bool(info.get("feasible", True)),
                            {"controller": info, "a_safe": a_safe})
        self.last_plan = result
        return result
