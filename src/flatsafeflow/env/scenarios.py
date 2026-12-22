"""PyBullet scenarios and deterministic benchmark generation."""
from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import math
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass
class StaticPillar:
    x: float
    y: float
    z_min: float
    z_max: float
    radius: float

    @property
    def center(self) -> np.ndarray:
        return np.array([self.x, self.y, 0.5 * (self.z_min + self.z_max)])


@dataclass
class StaticBox:
    min_corner: np.ndarray
    max_corner: np.ndarray
    color: tuple[float, float, float, float] = (0.25, 0.25, 0.28, 1.0)

    def __post_init__(self):
        self.min_corner = np.asarray(self.min_corner, dtype=float)
        self.max_corner = np.asarray(self.max_corner, dtype=float)


@dataclass
class DynamicSphereObs:
    obs_id: int
    base_pos: np.ndarray
    amp: np.ndarray
    freq: float
    phase: float
    radius: float
    max_accel: float

    def __post_init__(self):
        self.base_pos = np.asarray(self.base_pos, dtype=float)
        self.amp = np.asarray(self.amp, dtype=float)

    def pos(self, t: float | np.ndarray) -> np.ndarray:
        return self.base_pos + self.amp * np.sin(self.freq * np.asarray(t) + self.phase)[..., None]

    def vel(self, t: float | np.ndarray) -> np.ndarray:
        return self.amp * self.freq * np.cos(self.freq * np.asarray(t) + self.phase)[..., None]

    def acc(self, t: float | np.ndarray) -> np.ndarray:
        return -self.amp * self.freq ** 2 * np.sin(self.freq * np.asarray(t) + self.phase)[..., None]


@dataclass
class ScenarioSpec:
    tier: str
    seed: int
    start_pos: np.ndarray
    goal_pos: np.ndarray
    static_pillars: list[StaticPillar]
    static_boxes: list[StaticBox]
    dynamic_obstacles: list[DynamicSphereObs]
    wind_sigma: float
    wind_tau: float
    arena_min: np.ndarray
    arena_max: np.ndarray
    optimal_path_length: float
    astar_path: np.ndarray

    def __post_init__(self):
        for name in ("start_pos", "goal_pos", "arena_min", "arena_max", "astar_path"):
            setattr(self, name, np.asarray(getattr(self, name), dtype=float))

    @property
    def alias(self) -> str:
        return "T4_NarrowSlalom" if self.tier == "T4_NarrowDynamicSlalom" else self.tier


TIER_ALIASES = {
    "T4_NarrowSlalom": "T4_NarrowDynamicSlalom",
}
TIERS = ("T1_StaticClutter", "T2_DynamicCrossing", "T3_OOD_DenseWind",
         "T4_NarrowDynamicSlalom", "T4_NarrowSlalom")


def assert_seed_split(seed: int, split: str) -> None:
    """Enforce disjoint train/validation/test episode seed ranges."""
    ranges = {"train": (0, 5000), "val": (5000, 9000), "test": (10000, 20000)}
    if split not in ranges:
        raise ValueError(f"unknown split {split!r}; expected train, val, or test")
    lo, hi = ranges[split]
    if not isinstance(seed, (int, np.integer)) or not lo <= int(seed) < hi:
        raise ValueError(f"seed {seed} is outside {split} range [{lo}, {hi})")


def signed_cylinder_clearance(p: np.ndarray, pillar: StaticPillar, drone_radius: float = 0.0) -> float:
    radial = math.hypot(p[0] - pillar.x, p[1] - pillar.y) - pillar.radius
    dz = max(pillar.z_min - p[2], 0.0, p[2] - pillar.z_max)
    if dz > 0.0:
        return math.hypot(max(radial, 0.0), dz) - drone_radius
    return radial - drone_radius


def signed_box_clearance(p: np.ndarray, box: StaticBox, drone_radius: float = 0.0) -> float:
    q = p - np.clip(p, box.min_corner, box.max_corner)
    outside = float(np.linalg.norm(q))
    inside = float(np.min(np.minimum(p - box.min_corner, box.max_corner - p)))
    return outside - drone_radius if outside > 0.0 else -inside - drone_radius


def static_clearance(p: np.ndarray, pillars: Iterable[StaticPillar], boxes: Iterable[StaticBox],
                     drone_radius: float = 0.20) -> float:
    values = [signed_cylinder_clearance(p, o, drone_radius) for o in pillars]
    values += [signed_box_clearance(p, b, drone_radius) for b in boxes]
    return min(values, default=math.inf)


def _line_clear(a: np.ndarray, b: np.ndarray, step: float = 0.08) -> bool:
    n = max(2, int(math.ceil(np.linalg.norm(b - a) / step)) + 1)
    return np.linalg.norm(b - a) > 1e-12


class ScenarioGenerator:
    """Seeded 2.5-D grid A* guidance with analytic dynamic obstacles."""
    def __init__(self, seed: int = 0):
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

    def _safe_static_point(self, point, pillars, boxes, clearance=1.4) -> bool:
        return static_clearance(point, pillars, boxes, clearance) >= 0.0

    def _add_pillar(self, pillars, boxes, *, min_x=3.0, max_x=24.0, corridor_y=0.0,
                    clearance=1.4) -> StaticPillar:
        for _ in range(5000):
            x = float(self.rng.uniform(min_x, max_x))
            y = float(self.rng.uniform(-7.5, 7.5))
            if abs(y - corridor_y) < 2.0:
                continue
            p = StaticPillar(x, y, 0.25, 6.5, float(self.rng.uniform(0.55, 0.85)))
            endpoint_clearance = all(
                math.hypot(x - endpoint[0], y - endpoint[1]) > p.radius + 2.0 + 0.20
                for endpoint in (self._start_pos, self._goal_pos)
            )
            if endpoint_clearance \
                    and all(math.hypot(x - q.x, y - q.y) > p.radius + q.radius + 0.5 for q in pillars) \
                    and self._safe_static_point(p.center, pillars, boxes, p.radius + clearance):
                pillars.append(p)
                return p
        raise RuntimeError("could not place pillar")

    def _add_box(self, boxes, min_corner, max_corner, color=(0.22, 0.24, 0.27, 1.0)):
        box = StaticBox(np.asarray(min_corner), np.asarray(max_corner), color)
        boxes.append(box)
        return box

    def _astar(self, start, goal, pillars, boxes, step=0.4) -> tuple[np.ndarray, float]:
        lo = np.array([-1.5, -8.5])
        hi = np.array([28.5, 8.5])
        shape = np.floor((hi - lo) / step).astype(int) + 1
        z = float(goal[2])
        clearance = 0.20 + 0.28
        def to_world(i):
            return np.array([lo[0] + i[0] * step, lo[1] + i[1] * step, z])
        def valid(i):
            p = to_world(i)
            return self._safe_static_point(p, pillars, boxes, clearance)
        si = tuple(np.rint((start[:2] - lo) / step).astype(int))
        gi = tuple(np.rint((goal[:2] - lo) / step).astype(int))
        if not valid(si) or not valid(gi):
            raise RuntimeError("A* endpoint is occupied")
        def h(i):
            return math.hypot(i[0] - gi[0], i[1] - gi[1])
        open_q = [(h(si), 0.0, si)]
        cost = {si: 0.0}
        parent = {}
        closed = set()
        while open_q:
            _, g, cur = heapq.heappop(open_q)
            if cur in closed:
                continue
            if cur == gi:
                indices = [cur]
                while cur in parent:
                    cur = parent[cur]
                    indices.append(cur)
                path = np.array([start] + [to_world(i) for i in reversed(indices[1:-1])] + [goal])
                # Remove collinear grid knots without changing the shortest path.
                keep = [0]
                for k in range(1, len(path) - 1):
                    u, v = path[k] - path[k - 1], path[k + 1] - path[k]
                    if np.linalg.norm(np.cross(u, v)) > 1e-8:
                        keep.append(k)
                keep.append(len(path) - 1)
                path = path[keep]
                for a, b in zip(path[:-1], path[1:]):
                    n = max(2, int(np.linalg.norm(b - a) / 0.06))
                    if min(static_clearance(p, pillars, boxes) for p in np.linspace(a, b, n)) < 0:
                        raise RuntimeError("A* segment failed exact clearance verification")
                return path, float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
            closed.add(cur)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                ni = (cur[0] + dx, cur[1] + dy)
                if not (0 <= ni[0] < shape[0] and 0 <= ni[1] < shape[1]) or ni in closed or not valid(ni):
                    continue
                if dx and dy and (not valid((cur[0] + dx, cur[1])) or not valid((cur[0], cur[1] + dy))):
                    continue
                ng = g + math.hypot(dx, dy)
                if ng < cost.get(ni, math.inf):
                    cost[ni], parent[ni] = ng, cur
                    heapq.heappush(open_q, (ng + h(ni), ng, ni))
        raise RuntimeError("no collision-free static corridor")

    def generate(self, tier: str, seed: int | None = None) -> ScenarioSpec:
        tier = TIER_ALIASES.get(tier, tier)
        if tier not in TIERS:
            raise ValueError(f"unknown tier {tier!r}")
        if seed is not None:
            self.seed = int(seed)
            self.rng = np.random.default_rng(self.seed)
        pillars: list[StaticPillar] = []
        boxes: list[StaticBox] = []
        dynamic: list[DynamicSphereObs] = []
        start = np.array([0.0, float(self.rng.uniform(-0.6, 0.6)), 2.2])
        goal = np.array([26.0, float(self.rng.uniform(-1.5, 1.5)), 2.2])
        self._start_pos, self._goal_pos = start, goal
        slit_centers: list[float] = []
        if tier == "T1_StaticClutter":
            n = int(self.rng.integers(10, 13))
            for _ in range(n):
                self._add_pillar(pillars, boxes)
            wind_sigma, wind_tau = 0.0, 1.0
        elif tier == "T2_DynamicCrossing":
            for _ in range(5):
                self._add_pillar(pillars, boxes)
            for k in range(7):
                x = 6.5 + 2.8 * k
                amp = float(self.rng.uniform(1.4, 2.5))
                peak = float(self.rng.uniform(2.5, 5.0))
                dynamic.append(DynamicSphereObs(k, np.array([x, 0.0, 2.2]),
                                                np.array([0.0, amp, 0.0]), peak / amp,
                                                float(self.rng.uniform(-math.pi, math.pi)),
                                                float(self.rng.uniform(0.55, 0.75)), peak ** 2 / amp))
            wind_sigma, wind_tau = 0.3, 1.2
        elif tier == "T3_OOD_DenseWind":
            for _ in range(9):
                self._add_pillar(pillars, boxes)
            for k in range(8):
                amp = float(self.rng.uniform(1.4, 2.4))
                peak = float(self.rng.uniform(3.0, 5.0))
                sign = 1.0 if k % 2 else -1.0
                dynamic.append(DynamicSphereObs(k, np.array([5.0 + 2.8 * k, sign * 1.20, 2.2]),
                                                np.array([0.0, -sign * amp, 0.0]), peak / amp,
                                                float(self.rng.uniform(-math.pi, math.pi)),
                                                float(self.rng.uniform(0.55, 0.75)), peak ** 2 / amp))
            wind_sigma, wind_tau = 2.8, 1.0
        else:
            for x in (9.0, 18.0):
                slit = float(self.rng.uniform(-3.5, 3.5))
                slit_centers.append(slit)
                half = 1.6
                # Vertical baffles with exactly 3.2 m clear horizontal slit.
                if slit - half > -9.0:
                    self._add_box(boxes, [x - 0.18, -9.0, 0.25], [x + 0.18, slit - half, 6.5])
                if slit + half < 9.0:
                    self._add_box(boxes, [x - 0.18, slit + half, 0.25], [x + 0.18, 9.0, 6.5])
            for _ in range(4):
                self._add_pillar(pillars, boxes)
            for k in range(6):
                x = (7.0, 11.0, 16.0, 20.0, 15.0, 23.0)[k]
                slit = slit_centers[0] if x < 13.5 else slit_centers[1]
                amp = float(self.rng.uniform(1.1, 1.7))
                peak = float(self.rng.uniform(2.5, 4.5))
                dynamic.append(DynamicSphereObs(k, np.array([x, slit + (2.8 if k % 2 else -2.8), 2.2]),
                                                np.array([0.0, -amp if k % 2 else amp, 0.0]),
                                                peak / amp, float(self.rng.uniform(-math.pi, math.pi)),
                                                float(self.rng.uniform(0.55, 0.70)), peak ** 2 / amp))
            wind_sigma, wind_tau = 0.6, 1.2
        if not self._safe_static_point(start, pillars, boxes, 2.0) \
                or not self._safe_static_point(goal, pillars, boxes, 2.0):
            raise RuntimeError("start/goal clearance guarantee violated")
        path, length = self._astar(start, goal, pillars, boxes)
        return ScenarioSpec(tier, self.seed, start, goal, pillars, boxes, dynamic,
                            wind_sigma, wind_tau, np.array([-2.5, -9.0, 0.25]),
                            np.array([30.0, 9.0, 6.5]), length, path)


def generate_scenario(tier: str, seed: int = 0) -> ScenarioSpec:
    return ScenarioGenerator(seed).generate(tier, seed)
