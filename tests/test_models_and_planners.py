"""Model, flow-planner, evaluator, and local-only interface regression tests."""
from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path
import time

import numpy as np
import pytest
import torch

from flatsafeflow.env import PyBulletQuadEnv, generate_scenario
from flatsafeflow.math.bernstein import BernsteinManifold, SnapWhitener
from flatsafeflow.math.dynamic_hocbf import ObstacleSphere
from flatsafeflow.models.flow_policy import ConditionalFlowPolicy, ObstacleSetTransformer
from flatsafeflow.planners import (
    BarrierGuidedFlowPlanner, FlatSafeFlowConfig, FlatSafeFlowPlanner,
    FlowPilotPlanner, MotionPrimitivesSnapHOCBFPlanner, NMPCPlanner,
    ReactiveHOCBFPlanner, SafeFlowMatcherPlanner, evaluate_suite,
    paired_significance_test, run_episode, summarize_results,
)
from flatsafeflow.planners.base import obstacles_at_horizon
from flatsafeflow.planners.flow_planners import _make_waypoint_traj_fn, _obs_to_tensors


def _observation(seed=0, n_obs=4):
    rng = np.random.default_rng(seed)
    ego = rng.normal(size=16).astype(np.float32)
    tokens = rng.normal(size=(n_obs, 9)).astype(np.float32)
    tokens[:, 8] = 1.0
    return ego, tokens


def test_obstacle_transformer_batch_padding_and_empty():
    torch.manual_seed(0)
    encoder = ObstacleSetTransformer(d_model=32, nhead=4, num_layers=1)
    ego, tokens = _observation()
    for count in (4, 2, 0):
        padded = np.zeros((6, 9), dtype=np.float32)
        padded[:count] = tokens[:count]
        result = encoder(torch.from_numpy(ego)[None].repeat(2, 1),
                         torch.from_numpy(padded)[None].repeat(2, 1, 1))
        assert result.shape == (2, 32)
        assert torch.isfinite(result).all()
    # Permuting valid obstacle tokens must not change the set representation.
    perm = torch.tensor([2, 0, 3, 1])
    original = encoder(torch.from_numpy(ego)[None], torch.from_numpy(tokens)[None])
    shuffled = encoder(torch.from_numpy(ego)[None], torch.from_numpy(tokens)[None, perm])
    assert torch.allclose(original, shuffled, atol=1e-6)


@pytest.mark.parametrize("mode,whiten", [("bernstein", True), ("bernstein", False),
                                         ("waypoints", False)])
def test_flow_policy_forward_loss_backward_and_roundtrip(mode, whiten):
    torch.manual_seed(1)
    policy = ConditionalFlowPolicy(action_mode=mode, use_snap_whitening=whiten,
                                   d_model=32, nhead=4, num_layers=1,
                                   hidden_dim=64, num_blocks=2)
    ego, tokens = _observation()
    ego_t, tokens_t = torch.from_numpy(ego)[None], torch.from_numpy(tokens)[None]
    raw = torch.randn(8, 5, 3)
    loss, parts = policy.compute_loss(ego_t, tokens_t, raw)
    assert torch.isfinite(loss)
    loss.backward()
    for name, parameter in policy.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
    policy.fit_normalizer(raw)
    encoded = policy.encode_action(raw)
    decoded = policy.decode_action(encoded, as_points=True)
    assert torch.max(torch.abs(decoded - raw)).item() < 1e-5
    samples = policy.sample_actions(ego_t, tokens_t, num_samples=2, num_steps=2)
    assert samples.shape == (1, 2, 5, 3)
    assert torch.isfinite(samples).all()


def test_snap_whitening_conformal_isometry_and_parameter_budget():
    torch.manual_seed(2)
    policy = ConditionalFlowPolicy(action_mode="bernstein", use_snap_whitening=True,
                                   d_model=32, nhead=4, num_layers=1,
                                   hidden_dim=64, num_blocks=2)
    manifold = BernsteinManifold(horizon=policy.horizon)
    whitener = SnapWhitener(manifold)
    actions = torch.randn(10, 5, 3, dtype=torch.float32)
    policy.fit_normalizer(actions)
    encoded = policy.encode_action(actions)
    delta = (actions[0] - actions[1]).reshape(15).double()
    sigma = policy.action_std[0].double()
    lhs = float(torch.sum((encoded[0] - encoded[1]).double() ** 2) * sigma ** 2)
    rhs = float(delta @ torch.as_tensor(whitener.W, dtype=torch.float64) @ delta)
    assert abs(lhs - rhs) < 1e-4 * max(1.0, abs(rhs))
    counts = []
    for mode in ("bernstein", "waypoints"):
        model = ConditionalFlowPolicy(action_mode=mode, d_model=32, nhead=4,
                                      num_layers=1, hidden_dim=64, num_blocks=2)
        counts.append(sum(p.numel() for p in model.parameters()))
    assert counts[0] == counts[1]
    full = ConditionalFlowPolicy()
    assert sum(p.numel() for p in full.parameters()) < 2_500_000


def test_batched_cpu_inference_and_structured_diversity():
    torch.manual_seed(3)
    torch.set_num_threads(1)
    policy = ConditionalFlowPolicy()
    ego, tokens = _observation()
    ego_t, tokens_t = torch.from_numpy(ego)[None], torch.from_numpy(tokens)[None]
    with torch.no_grad():
        policy.sample_actions(ego_t, tokens_t, num_samples=8, num_steps=4)
        start = time.perf_counter()
        actions = policy.sample_actions(ego_t, tokens_t, num_samples=8, num_steps=4)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
    assert elapsed_ms < 50.0, elapsed_ms
    assert actions.shape == (1, 8, 5, 3)
    assert actions.std(dim=1).mean().item() > 0.05


def _planner_factory(backend):
    if backend == "motion":
        return MotionPrimitivesSnapHOCBFPlanner()
    if backend.startswith("nmpc"):
        return NMPCPlanner(backend=backend.split("_")[1])
    if backend == "reactive":
        return ReactiveHOCBFPlanner()
    policy = ConditionalFlowPolicy(action_mode="waypoints" if backend in
                                   ("safe_flow", "flat_discrete") else "bernstein")
    if backend == "flow":
        return FlowPilotPlanner(policy)
    if backend == "safe_flow":
        return SafeFlowMatcherPlanner(policy)
    if backend == "barrier":
        return BarrierGuidedFlowPlanner(policy)
    config = FlatSafeFlowConfig(use_flat_manifold=backend != "flat_discrete")
    return FlatSafeFlowPlanner(policy, config)


@pytest.mark.parametrize("backend", [
    "motion", "nmpc_casadi", "nmpc_scipy", "reactive", "flow", "safe_flow",
    "barrier", "flat",
])
def test_all_planners_smoke_dynamic_crossing(backend):
    scenario = generate_scenario("T2_DynamicCrossing", 3)
    env = PyBulletQuadEnv(scenario)
    try:
        result = run_episode(env, _planner_factory(backend), seed=3,
                             max_steps=12, record_trace=True)
        assert 1 <= result["n_steps"] <= 12
        for key, value in result.items():
            if (key not in {"trace", "collision_kind", "tier", "planner", "outcome",
                            "n_nfe_per_plan", "n_generated_per_plan", "n_certified_per_plan"}
                    and not isinstance(value, dict) and value is not None):
                assert np.isfinite(value), key
        assert result["mean_plan_ms"] > 0.0
        assert len(result["trace"]) == result["n_steps"]
        required = {"t", "pos", "vel", "f_rot", "min_clearance_now", "plan_time_ms",
                    "selected_world", "candidates_world"}
        for row in result["trace"]:
            assert required <= row.keys()
            assert np.isfinite(row["pos"]).all()
            assert np.isfinite(row["selected_world"]).all()
            assert all(np.isfinite(path).all() for path in row["candidates_world"])
    finally:
        env.close()


@pytest.mark.parametrize("overrides", [
    {"num_samples": 1, "noise_scale": 0.0},
    {"use_snap_metric": False},
    {"use_dynamic_hocbf": False},
    {"use_inter_sample_margin": False},
    {"use_flat_manifold": False},
])
def test_flatsafeflow_ablations(overrides):
    scenario = generate_scenario("T2_DynamicCrossing", 3)
    config = replace(FlatSafeFlowConfig(), **overrides)
    policy = ConditionalFlowPolicy(action_mode="waypoints" if not config.use_flat_manifold
                                   else "bernstein")
    planner = FlatSafeFlowPlanner(policy, config)
    env = PyBulletQuadEnv(scenario)
    try:
        result = run_episode(env, planner, max_steps=12, record_trace=True)
        assert result["n_steps"] == 12
        assert np.isfinite(result["mean_plan_ms"])
        assert len(result["trace"]) == 12
    finally:
        env.close()


@pytest.mark.parametrize("backend", ["motion", "nmpc_casadi", "nmpc_scipy", "reactive"])
def test_closed_loop_progress_static_clutter(backend):
    scenario = generate_scenario("T1_StaticClutter", 0)
    env = PyBulletQuadEnv(scenario)
    try:
        env.reset(seed=0)
        initial = float(np.linalg.norm(env.get_state().p - scenario.goal_pos))
        result = run_episode(env, _planner_factory(backend), max_steps=40)
        final = float(np.linalg.norm(env.get_state().p - scenario.goal_pos))
        assert initial - final > 1.5, (backend, initial, final)
        assert not result["collided"], result["collision_kind"]
    finally:
        env.close()


def test_obstacles_at_horizon_uses_relative_queries_only():
    obstacle = ObstacleSphere(np.array([1.0, 0.0, 0.0]), np.array([2.0, 0.0, 0.0]),
                              0.3, uncertainty_p=0.08, uncertainty_v=0.36, latency=0.05)
    rebased, = obstacles_at_horizon([obstacle], 100.0)
    for tau in (0.0, 0.05, 1.6):
        assert np.allclose(rebased.position(tau), [1.0 + 2.0 * (tau + 0.05), 0.0, 0.0])
        assert rebased.inflated_radius(tau) == pytest.approx(obstacle.inflated_radius(tau))


def test_flow_planners_ego_to_world_translation_and_yaw():
    from flatsafeflow.physics.quadrotor_6dof import QuadState, ego_yaw_to_world
    yaw = 0.7
    q = np.array([np.cos(0.5 * yaw), 0.0, 0.0, np.sin(0.5 * yaw)], dtype=np.float64)
    state = QuadState(p=np.array([12.0, -3.5, 2.5]), v=np.zeros(3), q=q)
    ego_pts = np.array([[1.0, 0.2, 0.1], [2.0, 0.4, 0.1], [3.0, 0.5, 0.0],
                        [4.0, 0.3, -0.1], [5.0, 0.0, 0.0]], dtype=np.float64)
    # Build a deterministic constant-output policy (zero output_proj -> u=0 -> decode(0)=action_mean)
    policy = ConditionalFlowPolicy(action_mode="bernstein", use_snap_whitening=False,
                                   d_model=32, nhead=4, num_layers=1, hidden_dim=64, num_blocks=2)
    policy.action_mean.copy_(torch.from_numpy(ego_pts.reshape(15)).float())
    policy.action_std.fill_(1.0)
    planner = FlowPilotPlanner(policy, noise_scale=0.0, num_ode_steps=2)
    obs = _observation()
    res = planner.plan(obs, state, [], np.array([26.0, 0.0, 2.2]), t_now=3.0)
    expected_world = state.p[None, :] + ego_yaw_to_world(ego_pts, yaw)
    # Endpoint of degree-7 Bernstein curve equals final control point c_7!
    assert np.allclose(res.selected_world[-1], expected_world[-1], atol=1e-4)


def test_barrier_guided_ascent_pushes_away_from_obstacle():
    policy = ConditionalFlowPolicy(action_mode="bernstein", use_snap_whitening=True,
                                   d_model=32, nhead=4, num_layers=1, hidden_dim=64, num_blocks=2)
    planner = BarrierGuidedFlowPlanner(policy)
    p0 = np.array([0.0, 0.0, 2.0])
    v0 = np.array([2.0, 0.0, 0.0])
    a0 = np.zeros(3)
    # Trajectory going straight along +x; obstacle sits slightly to +y at x=2.0
    wps = np.array([[0.64, 0.0, 2.0], [1.28, 0.0, 2.0], [1.92, 0.0, 2.0],
                    [2.56, 0.0, 2.0], [3.20, 0.0, 2.0]])
    z_world = planner.manifold.fit_free_control_points(p0, v0, a0, wps, np.linspace(0.32, 1.6, 5))
    obs = [ObstacleSphere(np.array([2.0, 0.2, 2.0]), np.zeros(3), radius=0.8)]
    grad_u = planner._barrier_ascent(z_world, p0, v0, a0, obs, yaw=0.0)
    assert np.linalg.norm(grad_u) > 0.0
    # Stepping along +eps * grad_u must INCREASE minimum distance to obstacle!
    u_base = policy.encode_action(torch.from_numpy(z_world).float()).detach().numpy()
    z_step = policy.decode_action(torch.from_numpy(u_base + 0.05 * grad_u).float()).detach().numpy().reshape(5, 3)
    p_before = planner.manifold.evaluate(p0, v0, a0, z_world, planner.manifold.t_grid)[0]
    p_after = planner.manifold.evaluate(p0, v0, a0, z_step, planner.manifold.t_grid)[0]
    d_before = float(np.min(np.linalg.norm(p_before - obs[0].pos, axis=1)))
    d_after = float(np.min(np.linalg.norm(p_after - obs[0].pos, axis=1)))
    assert d_after > d_before, (d_before, d_after)


def test_nmpc_snap_cross_term_matches_manifold():
    nmpc = NMPCPlanner(backend="scipy")
    p0 = np.array([5.2, -1.7, 2.3])
    v0 = np.array([2.4, 0.6, -0.3])
    a0 = np.array([-0.5, 1.1, 0.4])
    anchors = nmpc.manifold.anchors(p0, v0, a0).reshape(9)
    qz_ref, _, _ = nmpc.manifold.snap_energy_components(p0, v0, a0, np.zeros(15))
    assert np.allclose(nmpc.Q_za @ anchors, qz_ref, atol=1e-10)


def test_waypoint_interpolation_is_c2_and_clamped():
    p0, v0 = np.array([0.0, 0.0, 2.0]), np.array([1.0, 0.0, 0.0])
    times = np.linspace(0.32, 1.6, 5)
    waypoints = p0 + times[:, None] * np.array([1.0, 0.2, 0.0])
    fn = _make_waypoint_traj_fn(p0, v0, waypoints, times, 10.0, 0.4)
    assert np.allclose(fn(10.0)[0], p0)
    assert np.allclose(fn(10.0)[1], v0)
    for t in np.linspace(10.0, 11.6, 20):
        assert all(np.isfinite(x).all() for x in fn(t)[:4])
    assert np.allclose(fn(100.0)[0], waypoints[-1])


def test_evaluator_summary_and_significance():
    episodes = [
        {"success": True, "collided": False, "timed_out": False, "spl": 0.9,
         "min_clearance": 0.5, "path_length": 30.0, "mean_speed": 2.0,
         "peak_jerk": 3.0, "rotor_sat_ratio": 0.0, "mean_tracking_err": 0.1,
         "elapsed_time": 15.0, "mean_plan_ms": 5.0, "p95_plan_ms": 8.0,
         "feasible_ratio": 1.0},
        {"success": False, "collided": True, "timed_out": False, "spl": 0.0,
         "min_clearance": -0.1, "path_length": 10.0, "mean_speed": 1.0,
         "peak_jerk": 4.0, "rotor_sat_ratio": 0.1, "mean_tracking_err": 0.3,
         "elapsed_time": 5.0, "mean_plan_ms": 7.0, "p95_plan_ms": 12.0,
         "feasible_ratio": 0.5},
    ]
    summary = summarize_results(episodes)
    assert summary["n_episodes"] == 2
    assert summary["success_rate"] == 0.5
    assert summary["collision_rate"] == 0.5
    assert summary["timeout_rate"] == 0.0
    assert summary["spl"]["mean"] == pytest.approx(0.45)
    assert summary["mean_plan_ms"]["std"] == pytest.approx(1.0)
    significant = paired_significance_test(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    assert significant["p_value"] < 0.05
    assert significant["ttest_p"] < 0.05
    for ours, baseline in [([1.0, 1.0], [1.0, 1.0]), ([2.0], [1.0])]:
        assert paired_significance_test(ours, baseline)["p_value"] == 1.0


def test_evaluate_suite_closes_and_returns_all_episodes():
    results = evaluate_suite(ReactiveHOCBFPlanner, ["T1_StaticClutter"], [0, 1],
                             max_steps=1)
    assert len(results) == 2
    assert [r["seed"] for r in results] == [0, 1]
    assert all(r["n_steps"] == 1 for r in results)


def test_planner_sources_do_not_reference_global_ground_truth():
    planner_dir = Path(__file__).resolve().parents[1] / "src" / "flatsafeflow" / "planners"
    forbidden = {"global_obstacles", "astar_path"}
    for path in planner_dir.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                assert node.id not in forbidden, path
            elif isinstance(node, ast.Attribute):
                assert node.attr not in forbidden, path
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                assert node.name not in forbidden, path
