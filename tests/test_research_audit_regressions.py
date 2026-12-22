"""Focused Part 3A.5 mathematical and research-diagnostics regressions."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch  # Load Torch DLLs before any simulator/Bullet import on Windows.

from flatsafeflow.math.bernstein import BernsteinManifold, SnapWhitener
from flatsafeflow.math.certificate import subdivide_left, verify_detailed
from flatsafeflow.math.dynamic_hocbf import ObstacleSphere, SnapHOCBFProjector
from flatsafeflow.models.flow_policy import ConditionalFlowPolicy
from flatsafeflow.physics.quadrotor_6dof import QuadState
from flatsafeflow.planners import (
    FlatSafeFlowConfig, FlatSafeFlowPlanner, FlowPilotPlanner, NMPCPlanner,
    SafeFlowMatcherPlanner, summarize_results,
)
from flatsafeflow.planners.flow_planners import _candidate_diversity_stats


ROOT = Path(__file__).resolve().parents[1]


def _small_policy(mode="bernstein", whiten=True, norm_mode="auto"):
    return ConditionalFlowPolicy(
        action_mode=mode, use_snap_whitening=whiten, norm_mode=norm_mode,
        d_model=32, nhead=4, num_layers=1, hidden_dim=64, num_blocks=2)


def _observation():
    tokens = np.zeros((1, 9), dtype=np.float32)
    tokens[..., 8] = 1.0
    return np.zeros(16, dtype=np.float32), tokens


def _inputs():
    p0 = np.array([0.0, 0.0, 2.2])
    return p0, np.zeros(3), np.zeros(3), np.tile(p0, (5, 1))


def test_snap_metric_exactness_and_incremental_projection():
    manifold = BernsteinManifold()
    singular = np.linalg.svd(manifold._Q_zz_exact, compute_uv=False)
    assert np.linalg.matrix_rank(manifold._Q_zz_exact) == 12
    assert 15 - np.linalg.matrix_rank(manifold._Q_zz_exact) == 3
    assert np.sum(singular > singular[0]*1e-12) == 12
    conditions = []
    for lam in (0.01, 0.1, 1.0, 10.0):
        W = SnapWhitener(manifold, lam).W
        assert np.linalg.eigvalsh(W).min() > 0.0
        conditions.append(np.linalg.cond(W))
    assert np.all(np.diff(conditions) > 0.0)
    p0 = np.array([4.0, -3.0, 2.2])
    v0 = np.array([2.0, 0.7, -0.2])
    a0 = np.array([-0.4, 1.0, 0.3])
    qz, _, _ = manifold.snap_energy_components(p0, v0, a0, np.zeros(15))
    assert np.any(qz < -1e-12) and np.any(qz > 1e-12)
    # At the fixed-anchor snap minimizer, incremental snap of z*+dz is exactly
    # quadratic, so W-metric projection minimizes incremental (not absolute) snap.
    qz, Q, _ = manifold.snap_energy_components(p0, v0, a0, np.zeros(15))
    rng = np.random.default_rng(91)
    z_star = -np.linalg.solve(Q, qz)
    W = SnapWhitener(manifold, 0.7).W
    dz = rng.normal(size=15)
    base = manifold.snap_energy(p0, v0, a0, z_star)
    shifted = manifold.snap_energy(p0, v0, a0, z_star+dz)
    assert shifted-base == pytest.approx(float(dz @ Q @ dz), rel=1e-9, abs=1e-6)
    _, Qw, _ = manifold.snap_energy_components(p0, v0, a0, z_star+0.1*dz)
    assert np.linalg.eigvalsh(Qw).min() >= -1e-10
    assert np.trace(W) > 15.0


@pytest.mark.parametrize("whiten", [False, True])
@pytest.mark.parametrize("mode", ["isotropic", "per_dim"])
def test_policy_normalization_exact_isometry(whiten, mode):
    torch.manual_seed(7)
    policy = _small_policy(whiten=whiten, norm_mode=mode)
    rng = np.random.default_rng(8)
    scales = np.array([0.01, 0.1, 1.0, 10.0]*3 + [0.01, 0.1, 10.0])
    actions = torch.from_numpy(rng.normal(size=(128, 5, 3))*scales.reshape(5, 3)).float()
    policy.fit_normalizer(actions)
    encoded = policy.encode_action(actions).double()
    delta = (actions[0]-actions[1]).reshape(15).double()
    lhs = float(torch.sum((encoded[0]-encoded[1])**2)*policy.action_std[0].double()**2)
    W = policy.W_sqrt.double()
    rhs = float(delta @ W.T @ W @ delta)
    if mode == "isotropic":
        assert lhs == pytest.approx(rhs, rel=1e-5, abs=1e-5)
    else:
        assert abs(lhs-rhs) > 1e-4*max(1.0, rhs)


def test_policy_invalid_normalization_mode():
    with pytest.raises(ValueError):
        _small_policy(norm_mode="invalid")


def test_de_casteljau_subdivision_exactness():
    rng = np.random.default_rng(9)
    c = rng.normal(size=(8, 3))
    alpha, horizon = 0.25, 1.6
    left = subdivide_left(c, alpha)
    tau = np.linspace(0.0, 1.0, 31)
    from math import comb
    def evaluate(points):
        n = len(points)-1
        basis = np.array([comb(n, i)*tau**i*(1-tau)**(n-i) for i in range(n+1)]).T
        return basis @ points
    # Left curve at tau corresponds to the original curve at alpha*tau.
    original_tau = alpha*tau
    basis = np.array([comb(7, i)*original_tau**i*(1-original_tau)**(7-i)
                      for i in range(8)]).T
    np.testing.assert_allclose(evaluate(left), basis @ c, atol=1e-13)
    assert subdivide_left(c, 1.0).shape == c.shape
    with pytest.raises(ValueError):
        subdivide_left(c, 0.0)


def test_receding_horizon_rejects_intruder_and_tube_blowup():
    manifold = BernsteinManifold()
    p0, v0, a0, z = _inputs()
    intruder = ObstacleSphere([0.0, -1.0, 2.2], [0.0, 4.0, 0.0], 0.3,
                              max_accel=0.0, uncertainty_v=0.0)
    projector = SnapHOCBFProjector(manifold, cert_horizon=0.40, drone_radius=0.2)
    det = verify_detailed(projector, p0, v0, a0, z, [intruder], True, False, False)
    assert not det["exec_horizon_certified"]
    assert any(e.startswith(("h_nodes", "clearance")) for e in det["errors"])
    # A fast obstacle four metres away: full 1.6 s tube is unphysical, 0.4 s is not.
    fast = ObstacleSphere([4.0, 0.0, 2.2], [0.0, 1.0, 0.0], 0.5,
                          max_accel=8.0, uncertainty_v=0.0)
    full = verify_detailed(projector, p0, v0, a0, z, [fast], True, False, False)
    short = verify_detailed(projector, p0, v0, a0, z, [fast], True, False, False,
                            cert_horizon=0.40)
    assert not full["exec_horizon_certified"]
    assert short["exec_horizon_certified"], short["errors"]
    assert short["full_horizon_certified"] is False


def test_default_certificate_rejects_witness_c():
    from types import SimpleNamespace
    from flatsafeflow.env.perception import LocalNoisyDelayedPerception
    from flatsafeflow.env.scenarios import DynamicSphereObs
    p0 = np.array([6.5, -7.0, 2.2])
    obstacle = DynamicSphereObs(0, [6.5, -6.0, 2.2], [0.0, 2.0, 0.0],
                                2.0, np.pi/2, 0.6, 8.0)
    scene = SimpleNamespace(static_pillars=[], static_boxes=[], dynamic_obstacles=[obstacle])
    state = QuadState(p=p0)
    sense = LocalNoisyDelayedPerception(latency_ms=30.0, add_noise=False,
                                        add_uncertainty=True)
    sense.update(0.0, scene, state)
    sensed = sense.get_local_obstacles(state, 0.03)
    projector = SnapHOCBFProjector(BernsteinManifold(), v_max=8.0, a_max=16.0,
                                   z_min=0.55, z_max=5.9, drone_radius=0.20,
                                   buffer=0.06, gamma1=0.8, gamma2=1.0, eps_psi=0.005)
    _, info = projector.project(p0, np.zeros(3), np.zeros(3), np.tile(p0, (5, 1)), sensed)
    assert not info["feasible"] and not info["exec_horizon_certified"]


def test_pc_cbf_qp_pushes_crossing_waypoints_and_finite_derivatives():
    policy = _small_policy("waypoints", whiten=False)
    # Give prediction a nonzero, crossing nominal reference in ego coordinates.
    ego = np.array([[0.64, 0.0, 0.0], [1.28, 0.0, 0.0], [1.92, 0.0, 0.0],
                    [2.56, 0.0, 0.0], [3.20, 0.0, 0.0]])
    policy.action_mean.copy_(torch.from_numpy(ego.reshape(15)).float())
    planner = SafeFlowMatcherPlanner(policy, mode="pc_cbf_qp", pc_steps=12, pc_dt=0.25)
    state = QuadState(p=np.zeros(3))
    result = planner.plan(_observation(), state,
                          [ObstacleSphere([2.0, 0.0, 2.2], [0.0, -0.5, 0.0], 0.5)],
                          np.array([4.0, 0.0, 2.2]), 0.0)
    info = result.extra["projection"]
    assert info["mode"] == "pc_cbf_qp" and info["pc_steps"] == 12
    assert np.isfinite(info["final_slack"])
    # Use a directly seeded nominal correction to exercise an active constraint.
    nominal = np.array([[0.64, 0.0, 2.2], [1.28, 0.0, 2.2], [1.92, 0.0, 2.2],
                        [2.56, 0.0, 2.2], [3.20, 0.0, 2.2]])
    obstacle = ObstacleSphere([2.0, 0.0, 2.2], np.zeros(3), 0.8)
    corrected, _ = planner._pc_correct(nominal, np.zeros(3), np.zeros(3), [obstacle])
    assert corrected.shape == (5, 3) and np.isfinite(corrected).all()
    assert np.linalg.norm(corrected-nominal) > 1e-6
    traj = planner.last_plan.traj_fn
    for t in np.linspace(0.0, 1.6, 21):
        values = traj(t)
        assert all(np.isfinite(value).all() for value in values[:4])


def test_honest_planner_display_names():
    assert FlowPilotPlanner.display_name == "FlowPilot-Style"
    assert SafeFlowMatcherPlanner.display_name == "SafeFlowMatcher-PC"
    assert "SQP" not in NMPCPlanner(backend="scipy").display_name
    assert NMPCPlanner(backend="scipy").display_name == "NMPC (SciPy/L-BFGS-B)"


def test_flatsafeflow_diagnostics_and_unprojected_candidate():
    policy = _small_policy(whiten=False)
    state = QuadState(p=np.array([0.0, 0.0, 2.2]))
    for projection in (True, False):
        config = FlatSafeFlowConfig(num_samples=3, noise_scale=0.0, n_certify=2,
                                    use_projection=projection)
        planner = FlatSafeFlowPlanner(policy, config)
        before = planner._generator.get_state().clone()
        result = planner.plan(_observation(), state, [], np.array([4.0, 0.0, 2.2]), 0.0)
        assert result.extra["n_nfe"] == 2*config.num_ode_steps
        assert result.extra["n_generated"] == 3
        assert result.extra["n_certified_attempted"] == (2 if projection else 0)
        assert result.feasible
        for key in ("pairwise_div_raw_m", "eff_candidates_raw",
                    "distinct_detour_classes_raw", "pairwise_div_proj_m",
                    "eff_candidates_proj", "continuous_clearance", "continuous_hocbf",
                    "exec_horizon_certified", "full_horizon_certified",
                    "raw_snap_energy", "proj_snap_energy"):
            assert np.isfinite(result.extra[key]), key
        if not projection:
            # Replaying the same seeded sample proves projection never changed z.
            planner._generator.set_state(before)
            with torch.no_grad():
                u = policy.flow.sample(planner._condition(_observation()), 3, 4, 0.0,
                                       generator=planner._generator, structured_noise=True)
            expected = policy.decode_action(u).numpy().reshape(-1, 5, 3)
            expected_world = state.p[None, :] + expected[0]
            np.testing.assert_allclose(result.selected_world, planner.manifold.evaluate(
                state.p, state.v, np.zeros(3), expected_world, planner.manifold.t_grid)[0], atol=1e-12)
            assert result.extra["proj_delta_l2"] == 0.0


def test_candidate_diversity_stats_are_finite_and_meaningful():
    manifold = BernsteinManifold()
    p0, v0, a0, _ = _inputs()
    straight = np.column_stack([p0[0]+1.6*np.arange(3, 8)/7.0,
                                np.full(5, p0[1]), np.full(5, p0[2])])
    stats = _candidate_diversity_stats(manifold, p0, v0, a0, [straight, straight])
    assert stats["pairwise_div_m"] == 0.0 and stats["eff_candidates"] == 1
    detour = straight.copy()
    detour[:, 1] += 1.0
    stats = _candidate_diversity_stats(manifold, p0, v0, a0, [straight, detour])
    assert stats["pairwise_div_m"] > 0.0
    assert stats["distinct_detour_classes"] == 2
    assert all(np.isfinite(value) for value in stats.values())


def test_dataset_hashes_match_pre_3a5_manifest():
    manifest = json.loads((ROOT/"backups/snapshot_pre_3a5/manifest_sha256.json").read_text())
    for relative, expected in manifest["datasets"].items():
        digest = hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()
        assert digest == expected["sha256"], relative
        assert (ROOT/relative).stat().st_size == expected["size_bytes"]


def test_evaluator_new_summary_keys_preserve_old_contract():
    episode = {"success": True, "collided": False, "timed_out": True,
               "spl": 1.0, "min_clearance": 0.0, "path_length": 2.0,
               "mean_speed": 1.0, "peak_jerk": 0.0, "rotor_sat_ratio": 0.0,
               "mean_tracking_err": 0.0, "elapsed_time": 1.0, "mean_plan_ms": 2.0,
               "p95_plan_ms": 3.0, "feasible_ratio": 1.0, "deadlock": True,
               "cert_failure_counts": {"h_nodes": 2}, "n_nfe_per_plan": [8]}
    summary = summarize_results([episode])
    assert summary["deadlock_rate"] == 1.0
    assert summary["cert_failure_counts"] == {"h_nodes": 2}
    assert summary["n_nfe_per_plan"] == [8]
    assert summary["spl"]["mean"] == 1.0
