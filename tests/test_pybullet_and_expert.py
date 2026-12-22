"""PyBullet fidelity, perception, scenario, rendering, and expert smoke tests."""
import math

import numpy as np
import pytest

from flatsafeflow.env import (
    DynamicSphereObs, LocalNoisyDelayedPerception, PyBulletQuadEnv, ScenarioGenerator,
    ScenarioSpec, StaticBox, StaticPillar, assert_seed_split, generate_scenario,
)
from flatsafeflow.expert import MultiHomotopyExpert
from flatsafeflow.physics.quadrotor_6dof import (
    QuadParams, QuadState, QuadrotorDynamics, WindField, quat_xyzw_to_wxyz,
    quat_to_rotmat, world_to_ego_yaw, ego_yaw_to_world,
)


@pytest.mark.parametrize("case", ["hover", "climb", "roll"])
def test_pybullet_rk4_cross_validation(case):
    scenario = ScenarioSpec("T1_StaticClutter", 1, np.array([0.0, 0.0, 2.2]),
                            np.array([26.0, 0.0, 2.2]), [], [], [], 0.0, 1.0,
                            np.array([-2.5, -9.0, 0.25]), np.array([30.0, 9.0, 6.5]),
                            26.0, np.array([[0.0, 0.0, 2.2], [26.0, 0.0, 2.2]]))
    env = PyBulletQuadEnv(scenario)
    try:
        env.reset()
        if case == "hover":
            initial = QuadState(p=np.array([0.0, 0.0, 2.2]))
            cmd = np.full(4, 9.81 / 4)
        elif case == "climb":
            initial = QuadState(p=np.array([0.0, 0.0, 2.2]))
            cmd = np.full(4, 3.0)
        else:
            initial = QuadState(p=np.array([0.0, 0.0, 2.2]))
            cmd = np.array([2.6, 2.3, 2.3, 2.6])
        dynamics = QuadrotorDynamics(QuadParams(dt=0.005), initial, WindField(sigma=0.0))
        # Both engines advance exactly 0.5 s (120 substeps @ 240 Hz vs 100 steps @ 200 Hz).
        env.set_rotor_thrust(cmd, 0.5)
        for _ in range(100):
            dynamics.step(cmd)
        state = env.get_state()
        pos_diff = float(np.linalg.norm(state.p - dynamics.state.p))
        R_error = quat_to_rotmat(state.q) @ quat_to_rotmat(dynamics.state.q).T
        attitude_diff = float(np.linalg.norm(R_error - np.eye(3)))
        assert pos_diff < 0.02, (case, pos_diff)
        assert attitude_diff < 0.02, (case, attitude_diff)
    finally:
        env.close()


def _run_hover_and_forward():
    scenario = ScenarioSpec("T1_StaticClutter", 2, np.array([0.0, 0.0, 2.2]),
                            np.array([26.0, 0.0, 2.2]), [], [], [], 1.5, 1.0,
                            np.array([-2.5, -9.0, 0.25]), np.array([30.0, 9.0, 6.5]),
                            26.0, np.array([[0.0, 0.0, 2.2], [26.0, 0.0, 2.2]]))
    env = PyBulletQuadEnv(scenario)
    errors = []
    try:
        env.reset()
        for _ in range(100):
            env.step_trajectory(lambda t: (np.array([0.0, 0.0, 2.2]), np.zeros(3),
                                           np.zeros(3), np.zeros(3), 0.0, 0.0))
        errors.append(float(np.linalg.norm(env.state.p - [0.0, 0.0, 2.2])))
        assert not env.collided
        def forward(t):
            s = np.clip(t - 5.0, 0.0, 3.0)
            return np.array([s, 0.0, 2.2]), np.array([1.0 if 0.0 < s < 3.0 else 0.0, 0.0, 0.0]), np.zeros(3), np.zeros(3), 0.0, 0.0
        for _ in range(160):
            env.step_trajectory(forward)
        errors.append(float(np.linalg.norm(env.state.p - [3.0, 0.0, 2.2])))
        assert errors[0] < 0.2 and errors[1] < 0.25, errors
        assert not env.collided
    finally:
        env.close()


def test_se3_hover_under_wind_and_forward_tracking():
    _run_hover_and_forward()


def _collision_scenario(dynamic=False):
    pillar = StaticPillar(2.5, 0.0, 0.25, 6.5, 0.55)
    obs = DynamicSphereObs(0, np.array([2.5, 0.0, 2.2]), np.zeros(3), 1.0, 0.0, 0.6, 1.0)
    return ScenarioSpec("T1_StaticClutter", 3, np.array([0.0, 0.0, 2.2]),
                        np.array([26.0, 0.0, 2.2]), [] if dynamic else [pillar], [],
                        [obs] if dynamic else [], 0.0, 1.0,
                        np.array([-2.5, -9.0, 0.25]), np.array([30.0, 9.0, 6.5]),
                        26.0, np.array([[0.0, 0.0, 2.2], [26.0, 0.0, 2.2]]))


@pytest.mark.parametrize("dynamic,kind", [(False, "static"), (True, "dynamic")])
def test_real_collision_detection(dynamic, kind):
    env = PyBulletQuadEnv(_collision_scenario(dynamic))
    try:
        env.reset()
        for _ in range(150):
            env.step_trajectory(lambda t: (np.array([2.5, 0.0, 2.2]), np.zeros(3),
                                           np.zeros(3), np.zeros(3), 0.0, 0.0))
            if env.collided:
                break
        assert env.collided and env.collision_kind == kind
        assert not env.success
    finally:
        env.close()


def test_perception_delay_range_noise_and_uncertainty():
    scenario = generate_scenario("T2_DynamicCrossing", 10)
    scenario.static_pillars.append(StaticPillar(2.0, 0.0, 2.2, 6.5, 0.6))
    scenario.static_pillars[-1] = StaticPillar(2.0, 0.0, 0.25, 6.5, 0.6)
    scenario.static_pillars.append(StaticPillar(100.0, 0.0, 0.25, 6.5, 0.6))
    perception = LocalNoisyDelayedPerception(seed=5, latency_ms=30.0, sense_range=9.0)
    state = QuadState(p=np.array([0.0, 0.0, 2.2]))
    perception.update(0.0, scenario, state)
    assert perception.get_local_obstacles(state, 0.029) == []
    local = perception.get_local_obstacles(state, 0.030)
    assert local and all(np.linalg.norm(o.pos - state.p) < 12.0 for o in local)
    assert all(abs(o.uncertainty_p - 0.08) < 1e-12 for o in local)
    assert all(abs(o.uncertainty_v - 0.36) < 1e-12 for o in local)
    assert all(abs(o.latency - 0.03) < 1e-12 for o in local)
    clean = LocalNoisyDelayedPerception(seed=5, latency_ms=0.0, sense_range=9.0, add_noise=False)
    clean.update(0.0, scenario, state)
    expected = clean.get_local_obstacles(state, 0.0)
    noisy = LocalNoisyDelayedPerception(seed=6, latency_ms=0.0, sense_range=9.0)
    noisy.update(0.0, scenario, state)
    # Independently sample the same states to estimate the configured sigmas.
    values_p, values_v = [], []
    state = QuadState(p=np.array([0.0, 0.0, 2.2]))
    for _ in range(80):
        noisy.update(0.0, scenario, state)
        noisy_values = noisy.get_local_obstacles(state, 0.0)
        for measured, true in zip(noisy_values, expected):
            values_p.extend(measured.pos - true.pos)
            values_v.extend(measured.vel - true.vel)
    assert 0.025 < np.std(values_p) < 0.055
    assert 0.12 < np.std(values_v) < 0.24
    ego, tokens = noisy.build_ego_observation(state, np.array([5.0, 1.0, 2.2]))
    assert ego.shape == (16,) and tokens.shape == (10, 9)
    assert np.all(tokens[:, 8] <= 1.0)
    yaw = 0.7
    assert np.allclose(world_to_ego_yaw(ego_yaw_to_world(np.array([1.0, 2.0, 3.0]), yaw), yaw), [1, 2, 3])


def test_fault_injection_physical_difference():
    normal = PyBulletQuadEnv(generate_scenario("T1_StaticClutter", 4))
    faulty = PyBulletQuadEnv(generate_scenario("T1_StaticClutter", 4), rotor_loss_pct=20.0, mass_scale=1.15)
    try:
        normal.reset()
        faulty.reset()
        for _ in range(40):
            normal.set_rotor_thrust([3.0] * 4, 0.05)
            faulty.set_rotor_thrust([3.0] * 4, 0.05)
        assert np.linalg.norm(normal.state.p - faulty.state.p) > 0.05
        assert np.linalg.norm(normal.state.q - faulty.state.q) > 0.001
    finally:
        normal.close()
        faulty.close()


@pytest.mark.parametrize("tier", ["T1_StaticClutter", "T2_DynamicCrossing", "T3_OOD_DenseWind", "T4_NarrowDynamicSlalom"])
def test_tier_generation_and_offscreen_render(tier):
    spec = generate_scenario(tier, 7)
    duplicate = generate_scenario(tier, 7)
    assert np.allclose(spec.astar_path, duplicate.astar_path)
    assert spec.optimal_path_length >= np.linalg.norm(spec.goal_pos - spec.start_pos)
    assert np.isfinite(spec.astar_path).all()
    if tier.startswith("T1"):
        assert 10 <= len(spec.static_pillars) <= 12 and not spec.dynamic_obstacles
    elif tier.startswith("T2"):
        assert len(spec.static_pillars) == 5 and len(spec.dynamic_obstacles) == 7
    elif tier.startswith("T3"):
        assert len(spec.static_pillars) == 9 and len(spec.dynamic_obstacles) == 8 and spec.wind_sigma == 2.8
    else:
        assert len(spec.static_boxes) == 4 and len(spec.static_pillars) == 4 and len(spec.dynamic_obstacles) == 6
    for obs in spec.dynamic_obstacles:
        t = np.linspace(0.0, 10.0, 1001)
        finite_diff = np.gradient(obs.pos(t), t, axis=0, edge_order=2)
        assert np.max(np.abs(finite_diff - obs.vel(t))) < 5e-3
    env = PyBulletQuadEnv(spec)
    try:
        env.reset()
        for view in ("chase", "top", "iso"):
            image = env.render_camera(view=view, width=640, height=480)
            assert image.shape == (480, 640, 3) and image.dtype == np.uint8
            assert image.std() > 1.0
    finally:
        env.close()


def test_seed_split_and_alias():
    assert_seed_split(0, "train")
    assert_seed_split(5000, "val")
    assert_seed_split(10000, "test")
    for seed, split in [(5000, "train"), (9000, "val"), (9000, "test"), (20000, "test"), (-1, "train")]:
        with pytest.raises(ValueError):
            assert_seed_split(seed, split)
    a = generate_scenario("T4_NarrowSlalom", 8)
    b = generate_scenario("T4_NarrowDynamicSlalom", 8)
    assert np.allclose(a.astar_path, b.astar_path)


def test_expert_episode_batch_success_rate():
    results = []
    for tier in ("T1_StaticClutter", "T2_DynamicCrossing", "T4_NarrowDynamicSlalom"):
        for seed in (0, 1):
            env = PyBulletQuadEnv(generate_scenario(tier, seed), max_duration=24.0, add_noise=False)
            expert = MultiHomotopyExpert()
            try:
                env.reset(seed=seed)
                plan = None
                for step in range(480):
                    if env.done:
                        break
                    if plan is None or step % 5 == 0:
                        plan = expert.plan(None, env, env.time)
                        assert plan.z_expert.shape == (5, 3)
                        assert plan.waypoints_expert.shape == (5, 3)
                    env.step_trajectory(plan.traj_fn)
                results.append((tier, seed, env.success, env.collided, env.collision_kind))
            finally:
                env.close()
    assert np.mean([r[2] for r in results]) >= 0.85, results
    assert np.mean([r[3] for r in results]) == 0.0, results
